"""Run the FT-Transformer pilot and predeclared development search."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path
from statistics import median_low

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from evaluation import evaluate_predictions
from models.extended_tree_search import fingerprint, read_json, reference_rows, summarize_predictions, write_json
from models.ft_transformer.classifier import (
    BASE_PARAMETERS, BATCH_SIZE, CPU_THREADS, configure_runtime, fit_classifier, predict_positions,
)
from project_data import Players, load_fold
from scripts.create_splits import DEVELOPMENT_FOLDS, SPLIT_FILE
from scripts.prepare_data import OUTPUT_FILE, PROJECT


MODEL = "ft_transformer"
ROOT = PROJECT / "results" / MODEL
OUTPUT = ROOT / "final_search"
MAX_EPOCHS = 45
PATIENCE = 7
INNER_FRACTION = 0.12
SEED = 481


def input_fingerprints():
    modules = ("models/ft_transformer/classifier.py", "models/ft_transformer/experiments.py",
               "project_data.py", "evaluation.py")
    return {
        "prepared_data_sha256": fingerprint(OUTPUT_FILE),
        "shared_split_sha256": fingerprint(SPLIT_FILE),
        "training_code_sha256": {path: fingerprint(PROJECT / path) for path in modules},
        "versions": {name: version(name) for name in
                     ("tensorflow", "keras", "numpy", "pandas", "scikit-learn")},
    }


def subset(players, indices):
    return Players(players.X.iloc[indices], players.y.iloc[indices])


def fit_fold(fold, train, validation, parameters):
    indices = np.arange(len(train.y))
    fitting, monitoring = train_test_split(
        indices, test_size=INNER_FRACTION, stratify=train.y, random_state=SEED + fold,
    )
    _, _, inner_history, inner_seconds = fit_classifier(
        subset(train, fitting), parameters, MAX_EPOCHS, SEED + fold,
        inner_validation=subset(train, monitoring), patience=PATIENCE,
    )
    best_epoch = int(np.argmin(inner_history["val_loss"])) + 1
    model, preprocessor, refit_history, refit_seconds = fit_classifier(
        train, parameters, best_epoch, SEED + 100 + fold,
    )
    prediction = predict_positions(model, preprocessor, validation.X)
    return prediction, {
        "fold": fold,
        "inner_fitting_players": len(fitting),
        "inner_validation_players": len(monitoring),
        "outer_fitting_players": len(train.y),
        "outer_validation_players": len(validation.y),
        "best_epoch": best_epoch,
        "inner_fit_seconds": inner_seconds,
        "refit_seconds": refit_seconds,
        "inner_history": inner_history,
        "refit_history": refit_history,
    }


def pilot():
    train, validation = load_fold(1)
    prediction, log = fit_fold(1, train, validation, BASE_PARAMETERS)
    scores = evaluate_predictions(validation.y, prediction)
    destination = ROOT / "pilot"
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "fold_01.json", {
        "purpose": "one-fold runtime and pipeline check",
        "parameters": BASE_PARAMETERS,
        **input_fingerprints(),
        "fit": log,
        "macro_f1": scores["macro_f1"],
        "accuracy": scores["accuracy"],
    })
    print(f"Fold 1 pilot: F1 {scores['macro_f1']:.4f}, accuracy {scores['accuracy']:.2%}, "
          f"epoch {log['best_epoch']}/{len(log['inner_history']['val_loss'])}, "
          f"{log['inner_fit_seconds'] + log['refit_seconds']:.1f}s", flush=True)


def proposed_batches():
    """Match broad one-setting checks with combinations and reserve comparisons."""
    return (
        (
            ("baseline", {}),
            ("width_32", {"token_width": 32}),
            ("two_blocks", {"attention_blocks": 2}),
            ("lower_rate", {"learning_rate": 0.0015}),
        ),
        (
            ("balanced", {"class_weight": "balanced"}),
            ("higher_dropout", {"dropout": 0.20}),
            ("width_32_balanced", {"token_width": 32, "class_weight": "balanced"}),
            ("two_blocks_balanced", {"attention_blocks": 2, "class_weight": "balanced"}),
        ),
        (
            ("width_32_dropout", {"token_width": 32, "dropout": 0.20}),
            ("balanced_low_rate", {"class_weight": "balanced", "learning_rate": 0.0015}),
            ("width_24_two_blocks", {"token_width": 24, "attention_blocks": 2, "learning_rate": 0.002}),
            ("width_32_heads_4", {"token_width": 32, "attention_heads": 4}),
        ),
        (
            ("width_24_balanced", {"token_width": 24, "class_weight": "balanced"}),
            ("width_32_low_rate", {"token_width": 32, "learning_rate": 0.0015}),
            ("two_blocks_dropout", {"attention_blocks": 2, "dropout": 0.20}),
            ("width_32_balanced_dropout", {"token_width": 32, "class_weight": "balanced", "dropout": 0.20}),
        ),
        (
            ("width_24_no_dropout", {"token_width": 24, "dropout": 0.0}),
            ("two_blocks_low_rate", {"attention_blocks": 2, "learning_rate": 0.0015}),
            ("balanced_stronger_decay", {"class_weight": "balanced", "weight_decay": 0.001}),
            ("width_32_heads_4_balanced", {"token_width": 32, "attention_heads": 4, "class_weight": "balanced"}),
        ),
    )


def search_plan():
    batches = proposed_batches()
    return {
        "model": MODEL,
        "selection": "highest mean outer-fold macro-F1; earliest configuration breaks an exact tie",
        "minimum_trials": 12,
        "minimum_recent_gain": 0.003,
        "maximum_trials": sum(map(len, batches)),
        "epochs_cap": MAX_EPOCHS,
        "early_stopping_patience": PATIENCE,
        "inner_validation_fraction": INNER_FRACTION,
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "cpu_threads": CPU_THREADS,
        **input_fingerprints(),
        "batches": [
            [{"configuration": name, "parameters": {**BASE_PARAMETERS, **overrides}}
             for name, overrides in batch] for batch in batches
        ],
    }


def freeze_plan():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "search_plan.json"
    plan = search_plan()
    if path.exists() and read_json(path) != plan:
        raise ValueError("An existing frozen plan differs from the code, data, or environment")
    if not path.exists():
        write_json(path, plan)
    print(f"Frozen FT-Transformer plan {fingerprint(path)}", flush=True)


def prediction_frame(fold, validation, prediction):
    return pd.DataFrame({
        "player_id": validation.y.index.to_numpy(),
        "validation_fold": fold,
        "actual_position": validation.y.to_numpy(),
        "predicted_position": prediction,
    })


def cached_fold(cache, candidate, fold, train, validation):
    destination = cache / f"{candidate['configuration']}_{fold}.json"
    if destination.exists():
        record = read_json(destination)
        if record["player_ids"] != validation.y.index.to_list():
            raise ValueError("Cached predictions differ from the canonical fold")
    else:
        prediction, log = fit_fold(fold, train, validation, candidate["parameters"])
        record = {"player_ids": validation.y.index.to_list(), "prediction": prediction.tolist(), "fit": log}
        staging = destination.with_suffix(".tmp")
        write_json(staging, record)
        staging.replace(destination)
    return prediction_frame(fold, validation, record["prediction"]), record["fit"]


def evaluate_candidate(candidate, folds, reference, cache, executor):
    predictions, histories = [], []
    if executor is None:
        results = (cached_fold(cache, candidate, *fold_data) for fold_data in folds)
    else:
        futures = [executor.submit(cached_fold, cache, candidate, *fold_data) for fold_data in folds]
        results = (future.result() for future in futures)
    for rows, log in results:
        fold = log["fold"]
        predictions.append(rows)
        histories.append(log)
        scores = evaluate_predictions(rows["actual_position"], rows["predicted_position"])
        print(f"{candidate['configuration']} fold {fold} | epochs {log['best_epoch']} | "
              f"F1={scores['macro_f1']:.4f} | {log['inner_fit_seconds'] + log['refit_seconds']:.1f}s",
              flush=True)
    pooled = pd.concat(predictions, ignore_index=True)
    seconds = {log["fold"]: log["inner_fit_seconds"] + log["refit_seconds"] for log in histories}
    metrics = summarize_predictions(pooled, reference, seconds)
    for row, log in zip(metrics["folds"], histories, strict=True):
        row["best_epoch"] = log["best_epoch"]
    entry = {
        **candidate, **metrics,
        "final_epochs": median_low(log["best_epoch"] for log in histories),
        "training_sample_weights": ("balanced" if candidate["parameters"]["class_weight"] == "balanced" else None),
    }
    return entry, pooled, histories


def save_selection(plan_path, plan, trials, batches, winner, predictions, histories):
    write_json(OUTPUT / "combined_comparison.json", {
        "model": MODEL, "evaluation": "five_fold_development_cross_validation",
        "search_plan_sha256": fingerprint(plan_path),
        "prepared_data_sha256": plan["prepared_data_sha256"],
        "shared_split_sha256": plan["shared_split_sha256"],
        "selection_rule": plan["selection"],
        "selected_configuration": winner["configuration"],
        "stop_reason": batches[-1]["decision"],
        "batches": batches, "trials": trials,
    })
    fields = ("configuration", "macro_f1_mean", "macro_f1_sample_sd",
              "accuracy_mean", "accuracy_sample_sd", "final_epochs")
    table = pd.DataFrame([{name: trial[name] for name in fields} for trial in trials])
    table["selected"] = table["configuration"].eq(winner["configuration"])
    table.to_csv(OUTPUT / "comparison.csv", index=False, lineterminator="\n")
    pd.DataFrame(batches).to_csv(OUTPUT / "batch_progress.csv", index=False, lineterminator="\n")
    predictions.to_csv(OUTPUT / "selected_validation_predictions.csv", index=False, lineterminator="\n")
    write_json(OUTPUT / "selected_learning_history.json", histories)


def run_search(executor):
    plan_path = OUTPUT / "search_plan.json"
    plan = read_json(plan_path)
    if plan != search_plan():
        raise ValueError("Keep the frozen candidate plan, training code, data and environment")
    folder = OUTPUT_FILE.parent / ".ft_transformer_cache" / fingerprint(plan_path)
    folder.mkdir(parents=True, exist_ok=True)
    folds = [(fold, *load_fold(fold)) for fold in range(1, DEVELOPMENT_FOLDS + 1)]
    reference = reference_rows(folds)
    if len(reference) != 13736 or not reference["player_id"].is_unique:
        raise ValueError("Expected unique canonical development validation rows")
    trials, batches = [], []
    best_so_far = -1.0
    winner, selected_predictions, selected_histories = None, None, None
    for index, batch in enumerate(plan["batches"], start=1):
        scores = []
        for candidate in batch:
            print(f"Starting {candidate['configuration']} across the five shared folds", flush=True)
            result, predictions, histories = evaluate_candidate(candidate, folds, reference, folder, executor)
            trials.append(result)
            score = result["macro_f1_mean"]
            scores.append(score)
            if score > best_so_far:
                best_so_far = score
                winner, selected_predictions, selected_histories = result, predictions, histories
        recent_gain = best_so_far - batches[-2]["best_macro_f1"] if len(batches) >= 2 else None
        decision = "continue"
        if len(trials) == plan["maximum_trials"]:
            decision = "trial_cap"
        elif len(trials) >= plan["minimum_trials"] and recent_gain < plan["minimum_recent_gain"]:
            decision = "below_gain_threshold"
        batches.append({
            "batch": index, "new_trials": len(batch), "cumulative_trials": len(trials),
            "batch_best_macro_f1": max(scores), "best_macro_f1": best_so_far,
            "best_configuration": winner["configuration"], "last_two_batches_gain": recent_gain,
            "decision": decision,
        })
        print(f"Batch {index}: best={best_so_far:.6f}, recent gain={recent_gain}, {decision}", flush=True)
        if decision != "continue":
            break
    save_selection(plan_path, plan, trials, batches, winner, selected_predictions, selected_histories)
    print(f"Selected {winner['configuration']} ({best_so_far:.4f})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "freeze-plan", "search"))
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2,
                        help="Number of independent CPU fold workers during the search")
    args = parser.parse_args()
    if args.stage == "freeze-plan":
        freeze_plan()
    elif args.stage == "pilot":
        configure_runtime()
        pilot()
    else:
        if args.workers == 1:
            configure_runtime()
        pool = (ProcessPoolExecutor(max_workers=2, initializer=configure_runtime)
                if args.workers == 2 else nullcontext())
        with pool as executor:
            run_search(executor)


if __name__ == "__main__":
    main()
