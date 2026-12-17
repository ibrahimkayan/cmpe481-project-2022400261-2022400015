"""Batched development search for the tabular ResNet, with the protocol of models/mlp/search.py.

Run from the project folder after installing requirements-resnet.txt:
    .venv/Scripts/python.exe -m models.resnet.search
        Freezes the candidate list in results/resnet/final_search/search_plan.json before any
        fit, then evaluates the four starting architectures and batches of eight candidates
        on the shared development folds. Progress is saved after every configuration, so an
        interrupted run resumes where it stopped. Saves comparison.json,
        search_progress.png and learning_curves.png in results/resnet/final_search/.
    .venv/Scripts/python.exe -m models.resnet.search --test
        Refits the selected configuration on all development players and scores the
        held-out test set once. Saves metrics.json and predictions.csv in
        results/resnet/held_out/ and refuses to run again once they exist.

Stopping rule: after at least two batches, stop when the best mean validation macro-F1
improved by less than 0.003 over the last two batches combined, or when another batch
would pass 50 configurations. The highest mean macro-F1 wins; the earliest wins a tie.
"""

import argparse
from importlib.metadata import version
from itertools import product
import json
import math
import random
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from evaluation import evaluate_predictions
from models.extended_tree_search import fingerprint
from models.frozen_tree import save_held_out
from models.mlp.classifier import EARLY_STOPPING_FRACTION, class_summary, fold_summary, print_per_class
from models.resnet.classifier import (
    CONFIGS, MODEL_NAME, RESULTS_DIR, SEED, cross_validate, fit_and_predict,
    plot_learning_curves, resolve, save,
)
from project_data import load_development, load_test
from scripts.create_splits import SPLIT_FILE
from scripts.prepare_data import OUTPUT_FILE, PROJECT


BATCH_SIZE = 8
CAP = 50
MIN_GAIN = 0.003
RESERVE_SEED = 481
ANCHOR = "base"
SEARCH_DIR = RESULTS_DIR / "final_search"
PLAN_FILE = SEARCH_DIR / "search_plan.json"
SEARCH_FILE = SEARCH_DIR / "comparison.json"
HELD_OUT_DIR = RESULTS_DIR / "held_out"

# Batch 1 changes one setting of the anchor at a time; batch 2 changes two.
SINGLE_CHANGES = [
    ("Learning rate 0.0003", {"learning_rate": 3e-4}),
    ("Learning rate 0.003", {"learning_rate": 3e-3}),
    ("Batch size 32", {"batch_size": 32}),
    ("Batch size 128", {"batch_size": 128}),
    ("Dropout 0.1", {"dropout": 0.1}),
    ("Dropout 0.3", {"dropout": 0.3}),
    ("Residual dropout 0.1", {"residual_dropout": 0.1}),
    ("Early stopping on holdout loss", {"early_stopping": "val_loss"}),
]
JOINT_CHANGES = [
    ("Learning rate 0.0003, batch size 32", {"learning_rate": 3e-4, "batch_size": 32}),
    ("Learning rate 0.003, batch size 128", {"learning_rate": 3e-3, "batch_size": 128}),
    ("Width 256, dropout 0.3", {"width": 256, "dropout": 0.3}),
    ("Four blocks, residual dropout 0.1", {"blocks": 4, "residual_dropout": 0.1}),
    ("L2 1e-4, dropout 0.1", {"l2": 1e-4, "dropout": 0.1}),
    ("Hidden factor 1, early stopping on holdout loss", {"hidden_factor": 1, "early_stopping": "val_loss"}),
    ("Hidden factor 4, dropout 0.3", {"hidden_factor": 4, "dropout": 0.3}),
    ("Uniform class weights", {"class_weight": None}),
]
# Later batches draw untried combinations from this grid in a fixed shuffled order.
SPACE = {
    "width": (64, 128, 256),
    "blocks": (1, 2, 4),
    "hidden_factor": (1, 2),
    "dropout": (0.1, 0.2, 0.3),
    "residual_dropout": (0.0, 0.1),
    "learning_rate": (3e-4, 1e-3, 3e-3),
    "batch_size": (32, 64, 128),
    "l2": (0.0, 1e-4),
    "early_stopping": ("macro_f1", "val_loss"),
}


def settings_key(settings):
    return json.dumps(settings, sort_keys=True)


def build_plan():
    candidates = [
        {"configuration": name, "stage": "initial", "batch": 0, "description": f"Starting architecture '{name}'",
         "settings": resolve(config)}
        for name, config in CONFIGS.items()
    ]
    anchor = CONFIGS[ANCHOR]
    planned = [(1, d, {**anchor, **c}) for d, c in SINGLE_CHANGES]
    planned += [(2, d, {**anchor, **c}) for d, c in JOINT_CHANGES]

    seen = {settings_key(c["settings"]) for c in candidates}
    reserve = [dict(zip(SPACE, values)) for values in product(*SPACE.values())]
    random.Random(RESERVE_SEED).shuffle(reserve)
    reserve_batches = (CAP - len(CONFIGS) - len(planned)) // BATCH_SIZE
    reserve_iter = iter(reserve)
    for batch in range(3, 3 + reserve_batches):
        added = 0
        while added < BATCH_SIZE:
            config = next(reserve_iter)
            if settings_key(resolve(config)) in seen | {settings_key(resolve(p[2])) for p in planned}:
                continue
            planned.append((batch, "Reserve combination", config))
            added += 1

    for number, (batch, description, config) in enumerate(planned, start=1):
        settings = resolve(config)
        key = settings_key(settings)
        if key in seen:
            raise ValueError(f"Duplicate candidate settings: {description}")
        seen.add(key)
        candidates.append({"configuration": f"search_{number:02d}", "stage": "search", "batch": batch,
                           "description": description, "settings": settings})
    return {
        "model": MODEL_NAME,
        "anchor": ANCHOR,
        "selection_rule": "highest mean validation macro-F1; earliest configuration wins an exact tie",
        "batch_size": BATCH_SIZE,
        "minimum_two_batch_gain": MIN_GAIN,
        "total_configuration_cap": CAP,
        "reserve_seed": RESERVE_SEED,
        "candidates": candidates,
    }


def freeze_plan():
    """Save the plan before any fit; afterwards, refuse to run a plan that differs from it."""
    plan = build_plan()
    if PLAN_FILE.exists():
        if json.loads(PLAN_FILE.read_text(encoding="utf-8")) != json.loads(json.dumps(plan)):
            raise ValueError(f"{PLAN_FILE.name} differs from this script. Keep the frozen plan.")
    else:
        save(SEARCH_DIR.name, PLAN_FILE.name, plan)
    return plan


def load_progress(plan):
    if not SEARCH_FILE.exists():
        return {}
    trials = json.loads(SEARCH_FILE.read_text(encoding="utf-8"))["trials"]
    planned = {c["configuration"]: c["settings"] for c in plan["candidates"]}
    for trial in trials:
        if planned.get(trial["configuration"]) != trial["settings"]:
            raise ValueError(f"Saved trial {trial['configuration']} does not match the frozen plan")
    return {trial["configuration"]: trial for trial in trials}


def run_candidate(candidate):
    start = perf_counter()
    scores, records = cross_validate(candidate["settings"])
    per_class, confusion = class_summary(scores)
    trial = {**candidate, **fold_summary(scores, records), "parameters": records[0]["parameters"],
             "seconds_for_five_folds": perf_counter() - start, "per_class": per_class,
             "confusion_matrix": confusion, "learning_curves": records}
    print(f"  {trial['configuration']:<18} {trial['description']:<48} "
          f"macro-F1 {trial['macro_f1']['mean']:.4f} ± {trial['macro_f1']['std']:.4f}  "
          f"acc {trial['accuracy']['mean']:.4f}  epoch {trial['mean_best_epoch']:.0f}  "
          f"{trial['seconds_for_five_folds']:.0f}s", flush=True)
    return trial


def best(trials):
    return max(trials, key=lambda trial: trial["macro_f1"]["mean"])


def write_progress(plan, done, batches, stop_reason=None):
    trials = [done[c["configuration"]] for c in plan["candidates"] if c["configuration"] in done]
    payload = {
        "model": MODEL_NAME,
        "plan": PLAN_FILE.name,
        "complete": stop_reason is not None,
        "stop_reason": stop_reason,
        "batches": batches,
        "trials": trials,
    }
    if stop_reason is not None:
        winner = best(trials)
        payload["selected_configuration"] = winner["configuration"]
        payload["selected_settings"] = winner["settings"]
    SEARCH_DIR.mkdir(parents=True, exist_ok=True)
    SEARCH_FILE.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")


def plot_progress(trials, batches):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    scores = [t["macro_f1"]["mean"] for t in trials]
    running = [max(scores[: i + 1]) for i in range(len(scores))]
    numbers = range(1, len(trials) + 1)
    ax.scatter(numbers, scores, s=18, label="configuration")
    ax.step(numbers, running, where="post", color="black", label="best so far")
    edge = len(CONFIGS)
    for batch in batches:
        ax.axvline(edge + 0.5, color="grey", linewidth=0.7, linestyle="--")
        edge += batch["new_configurations"]
    ax.set(title="ResNet development search (dashed lines separate batches)",
           xlabel="configuration number", ylabel="mean validation macro-F1")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    SEARCH_DIR.mkdir(parents=True, exist_ok=True)
    path = SEARCH_DIR / "search_progress.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path.relative_to(PROJECT)}")


def run_search():
    plan = freeze_plan()
    done = load_progress(plan)
    by_batch = {}
    for candidate in plan["candidates"]:
        by_batch.setdefault(candidate["batch"], []).append(candidate)

    print(f"Starting architectures ({len(by_batch[0])})", flush=True)
    for candidate in by_batch[0]:
        if candidate["configuration"] not in done:
            done[candidate["configuration"]] = run_candidate(candidate)
            write_progress(plan, done, [])

    batches, history, stop_reason = [], [], None
    best_score = best(list(done[c["configuration"]] for c in by_batch[0]))["macro_f1"]["mean"]
    history.append(best_score)
    total = len(by_batch[0])
    for number in sorted(b for b in by_batch if b > 0):
        if total + len(by_batch[number]) > CAP:
            stop_reason = "configuration cap reached"
            break
        print(f"\nBatch {number}", flush=True)
        for candidate in by_batch[number]:
            if candidate["configuration"] not in done:
                done[candidate["configuration"]] = run_candidate(candidate)
                write_progress(plan, done, batches)
        total += len(by_batch[number])
        batch_trials = [done[c["configuration"]] for c in by_batch[number]]
        batch_best = best(batch_trials)
        new_best = max(best_score, batch_best["macro_f1"]["mean"])
        two_batch_gain = new_best - history[-2] if len(history) >= 2 else None
        decision = "continue"
        if two_batch_gain is not None and two_batch_gain < MIN_GAIN:
            decision = stop_reason = "below gain threshold"
        batches.append({
            "batch": number,
            "new_configurations": len(batch_trials),
            "total_configurations": total,
            "starting_macro_f1": best_score,
            "best_in_batch": batch_best["macro_f1"]["mean"],
            "best_in_batch_configuration": batch_best["configuration"],
            "best_so_far": new_best,
            "batch_gain": new_best - best_score,
            "two_batch_gain": two_batch_gain,
            "decision": decision,
        })
        gain_text = "pending" if two_batch_gain is None else f"{two_batch_gain:+.4f}"
        print(f"  best so far {new_best:.4f}, batch gain {new_best - best_score:+.4f}, "
              f"last two batches {gain_text} -> {decision}", flush=True)
        best_score = new_best
        history.append(best_score)
        if stop_reason:
            break
    else:
        stop_reason = "planned batches exhausted"

    write_progress(plan, done, batches, stop_reason)
    trials = [done[c["configuration"]] for c in plan["candidates"] if c["configuration"] in done]
    winner = best(trials)
    print(f"\nStopped after {len(trials)} configurations ({stop_reason}).")
    print(f"Selected {winner['configuration']} ({winner['description']}): macro-F1 "
          f"{winner['macro_f1']['mean']:.4f} ± {winner['macro_f1']['std']:.4f}, "
          f"accuracy {winner['accuracy']['mean']:.4f}, {winner['parameters']:,} parameters")
    print(f"Settings: {winner['settings']}")
    print_per_class(winner["per_class"])
    print(f"Saved {SEARCH_FILE.relative_to(PROJECT)}")
    plot_progress(trials, batches)
    plot_learning_curves(winner["configuration"], winner["learning_curves"], SEARCH_DIR.name)


def run_test():
    search = json.loads(SEARCH_FILE.read_text(encoding="utf-8"))
    if not search["complete"]:
        raise SystemExit("Finish the development search before the held-out evaluation")
    if HELD_OUT_DIR.exists():
        raise SystemExit(f"Held-out results already exist in {HELD_OUT_DIR.relative_to(PROJECT)}")
    name, settings = search["selected_configuration"], search["selected_settings"]
    development, test = load_development(), load_test()
    if len(development.y) != 13736 or len(test.y) != 2425 or len(development.y.index.intersection(test.y.index)):
        raise ValueError("Expected the shared disjoint development and test sets")

    start = perf_counter()
    predicted, record = fit_and_predict(development, test.X, settings, SEED)
    elapsed = perf_counter() - start
    rows = pd.DataFrame({"player_id": test.y.index.to_numpy(), "actual_position": test.y.to_numpy(),
                         "predicted_position": predicted})
    scores = evaluate_predictions(rows["actual_position"], rows["predicted_position"])
    save_held_out(HELD_OUT_DIR, {
        "model": MODEL_NAME,
        "evaluation": "shared_held_out_test",
        "configuration": name,
        "settings": settings,
        "selection_record_sha256": fingerprint(SEARCH_FILE),
        "prepared_data_sha256": fingerprint(OUTPUT_FILE),
        "shared_split_sha256": fingerprint(SPLIT_FILE),
        "development_players": len(development.y),
        "fitting_players": len(development.y) - math.ceil(len(development.y) * EARLY_STOPPING_FRACTION),
        "test_players": len(test.y),
        "seed": SEED,
        "parameters": record["parameters"],
        "best_epoch": record["best_epoch"],
        "epochs_run": record["epochs_run"],
        "keras_version": version("keras"),
        "tensorflow_version": version("tensorflow"),
        "fit_predict_seconds": elapsed,
        **scores,
    }, rows)
    print(f"Test with {name}: macro-F1 {scores['macro_f1']:.4f}, accuracy {scores['accuracy']:.2%} "
          f"(restored epoch {record['best_epoch']})")
    print(f"Saved metrics.json and predictions.csv in {HELD_OUT_DIR.relative_to(PROJECT)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", action="store_true", help="score the held-out test set once")
    args = parser.parse_args()
    run_test() if args.test else run_search()


if __name__ == "__main__":
    main()
