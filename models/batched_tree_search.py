"""Freeze and run the final development search for either tree model."""

import argparse
import importlib
import json
from itertools import product
import random
from statistics import mean

import pandas as pd

from models.extended_tree_search import (
    METRICS, fingerprint, read_json, reference_rows, summarize_predictions,
    trial_result, write_json,
)
from project_data import load_fold
from scripts.create_splits import DEVELOPMENT_FOLDS, SPLIT_FILE
from scripts.prepare_data import OUTPUT_FILE, PROJECT


MODELS = ("random_forest", "xgboost")
BATCH_SIZE = 8
CAP = 50
MIN_GAIN = 0.003
ARCHIVE_SIZE = 17
XGB_DEFAULTS = {"min_child_weight": 1, "reg_lambda": 1, "subsample": 1, "colsample_bytree": 1}


def archive_inputs(model, folder):
    archived = folder / "extended_search"
    provenance = {
        "shared_split_sha256": fingerprint(SPLIT_FILE),
        "prepared_data_sha256": fingerprint(OUTPUT_FILE),
        "initial_comparison_sha256": fingerprint(folder / "tuning/comparison.json"),
        "initial_predictions_sha256": fingerprint(folder / "tuning/selected_validation_predictions.csv"),
        "search_plan_sha256": fingerprint(archived / "search_plan.json"),
    }
    packages = ["numpy", "pandas", "scikit_learn"] + (["xgboost"] if model == "xgboost" else [])
    for name in packages:
        package = importlib.import_module("sklearn" if name == "scikit_learn" else name)
        provenance[f"{name}_version"] = package.__version__
    archive = read_json(archived / "combined_comparison.json")
    if any(archive[key] != value for key, value in provenance.items()):
        raise ValueError("The data, environment or original trials differ from the 17-trial archive")
    return archive, {
        **provenance,
        "archive_sha256": fingerprint(archived / "combined_comparison.json"),
        "archive_predictions_sha256": fingerprint(archived / "selected_validation_predictions.csv"),
    }


def best(trials):
    return max(trials, key=lambda trial: trial["macro_f1_mean"])


def archives(model, archive):
    trials = archive["trials"]
    if (archive["model"] != model or len(trials) != ARCHIVE_SIZE
            or sum(trial["stage"] == "initial" for trial in trials) != 5
            or best(trials)["configuration"] != archive["selected_configuration"]):
        raise ValueError("Expected an intact selection from five initial and twelve additional trials")
    return trials


def settings_key(model, trial):
    parameters = trial["parameters"]
    if model == "xgboost":
        parameters = {**XGB_DEFAULTS, **parameters}
    return json.dumps([parameters, trial["training_sample_weights"]], sort_keys=True)


def candidate_specs(model):
    if model == "random_forest":
        single = [
            ("300 trees", {"n_estimators": 300}), ("400 trees", {"n_estimators": 400}),
            ("25% features", {"max_features": 0.25}), ("45% features", {"max_features": 0.45}),
            ("Depth 18", {"max_depth": 18}), ("Depth 26", {"max_depth": 26}),
            ("Leaf size 2", {"min_samples_leaf": 2}), ("Leaf size 4", {"min_samples_leaf": 4}),
        ]
        joint = [
            ("300 trees, 25% features", {"n_estimators": 300, "max_features": 0.25}),
            ("300 trees, 45% features", {"n_estimators": 300, "max_features": 0.45}),
            ("400 trees, leaf size 2", {"n_estimators": 400, "min_samples_leaf": 2}),
            ("Depth 22, leaf size 2", {"max_depth": 22, "min_samples_leaf": 2}),
            ("Depth 26, 45% features", {"max_depth": 26, "max_features": 0.45}),
            ("Depth 18, 25% features", {"max_depth": 18, "max_features": 0.25}),
            ("Weights per bootstrap sample", {"class_weight": "balanced_subsample"}),
            ("400 trees, weights per bootstrap sample",
             {"n_estimators": 400, "class_weight": "balanced_subsample"}),
        ]
        space = {
            "n_estimators": (200, 300, 400),
            "max_features": (0.25, 0.35, 0.45),
            "max_depth": (None, 18, 26),
            "min_samples_leaf": (1, 2, 4),
            "class_weight": ("balanced", "balanced_subsample"),
        }
    else:
        single = [
            ("200 boosting rounds", {"n_estimators": 200}),
            ("400 boosting rounds", {"n_estimators": 400}),
            ("Depth 3", {"max_depth": 3}), ("Depth 5", {"max_depth": 5}),
            ("L2 regularization 3", {"reg_lambda": 3}),
            ("Minimum child weight 3", {"min_child_weight": 3}),
            ("95% row sampling", {"subsample": 0.95}),
            ("90% feature sampling", {"colsample_bytree": 0.90}),
        ]
        joint = [
            ("Rate .035, 450 rounds", {"learning_rate": 0.035, "n_estimators": 450}),
            ("Rate .075, 220 rounds", {"learning_rate": 0.075, "n_estimators": 220}),
            ("Depth 3, 400 rounds", {"max_depth": 3, "n_estimators": 400}),
            ("Depth 5, 200 rounds", {"max_depth": 5, "n_estimators": 200}),
            ("L2 3, minimum child weight 2", {"reg_lambda": 3, "min_child_weight": 2}),
            ("95% rows, 90% features", {"subsample": 0.95, "colsample_bytree": 0.90}),
            ("75% rows, 70% features", {"subsample": 0.75, "colsample_bytree": 0.70}),
            ("Uniform sample weights", {"training_sample_weights": None}),
        ]
        space = {
            "n_estimators": (220, 300, 400),
            "learning_rate": (0.035, 0.05, 0.075),
            "max_depth": (3, 4, 5),
            "reg_lambda": (1, 3),
            "min_child_weight": (1, 3),
            "subsample": (0.8, 0.9),
            "colsample_bytree": (0.75, 0.9),
        }
    return single, joint, space


def freeze_plan(model, archive, provenance):
    trials = archives(model, archive)
    anchor = best(trials)
    seen = {settings_key(model, trial) for trial in trials}
    single, joint, space = candidate_specs(model)
    grid = [dict(zip(space, values, strict=True)) for values in product(*space.values())]
    random.Random(481).shuffle(grid)
    reserve = [("Reserved combination", changes) for changes in grid]
    candidates = []
    for label, changes in single + joint + reserve:
        index = len(candidates)
        batch = index // BATCH_SIZE + 1
        parameters = {key: value for key, value in changes.items() if key != "training_sample_weights"}
        candidate = {
            "configuration": f"followup_{index + 1:02d}",
            "stage": "followup",
            "batch": batch,
            "description": label if batch <= 2 else f"Reserve {index + 1:02d}",
            "parameters": {**anchor["parameters"], **parameters},
            "training_sample_weights": changes.get(
                "training_sample_weights", anchor["training_sample_weights"]),
        }
        key = settings_key(model, candidate)
        if key in seen:
            if batch <= 2:
                raise ValueError(f"Preplanned candidate duplicates a previous fit: {label}")
            continue
        seen.add(key)
        candidates.append(candidate)
        if len(candidates) == CAP - ARCHIVE_SIZE:
            break
    if len(candidates) != CAP - ARCHIVE_SIZE:
        raise ValueError("The frozen plan does not fill the trial budget")
    return {
        "model": model,
        "archive_size": ARCHIVE_SIZE,
        "anchor": anchor["configuration"],
        "selection_rule": "highest mean validation macro-F1; earliest trial wins an exact tie",
        "batch_size": BATCH_SIZE,
        "minimum_two_batch_gain": MIN_GAIN,
        "total_trial_cap": CAP,
        "reserve_seed": 481,
        "provenance": provenance,
        "candidates": candidates,
    }


def batch_summary(progress, incumbent, trials, plan):
    previous = incumbent
    current = best([incumbent, *trials])
    total = plan["archive_size"] + sum(record["new_trials"] for record in progress) + len(trials)
    score = current["macro_f1_mean"]
    two_batch_gain = score - progress[-1]["starting_macro_f1"] if progress else None
    decision = "continue"
    if total == plan["total_trial_cap"]:
        decision = "trial_cap"
    elif two_batch_gain is not None and two_batch_gain < plan["minimum_two_batch_gain"]:
        decision = "below_gain_threshold"
    record = {
        "batch": len(progress) + 1,
        "new_trials": len(trials),
        "cumulative_trials": total,
        "starting_macro_f1": previous["macro_f1_mean"],
        "best_batch_macro_f1": best(trials)["macro_f1_mean"],
        "best_configuration": current["configuration"],
        "best_macro_f1": score,
        "best_accuracy": current["accuracy_mean"],
        "batch_gain": score - previous["macro_f1_mean"],
        "two_batch_gain": two_batch_gain,
        "decision": decision,
    }
    return record, current


def check_archive_predictions(folder, selected, reference):
    predictions = pd.read_csv(folder / "extended_search/selected_validation_predictions.csv")
    durations = {fold["validation_fold"]: fold["fit_seconds"] for fold in selected["folds"]}
    checked = summarize_predictions(predictions, reference, durations)
    for key, value in checked.items():
        if selected[key] != value:
            raise ValueError(f"Saved 17-trial winner does not reproduce: {key}")
    for metric in METRICS:
        if mean(fold[metric] for fold in selected["folds"]) != selected[f"{metric}_mean"]:
            raise ValueError("Archive fold means do not match")
    return predictions


def run_search(model, folder, output, plan, plan_path, archive):
    trials = list(archives(model, archive))
    selected = best(trials)
    folds = [(fold, *load_fold(fold)) for fold in range(1, DEVELOPMENT_FOLDS + 1)]
    reference = reference_rows(folds)
    if len(reference) != 13736 or not reference["player_id"].is_unique:
        raise ValueError("Expected one validation row per development player")
    selected_predictions = check_archive_predictions(folder, selected, reference)
    identity = fingerprint(plan_path)
    cache = OUTPUT_FILE.parent / ".batched_search_cache" / model / identity
    cache.mkdir(parents=True, exist_ok=True)
    progress = []
    for start in range(0, len(plan["candidates"]), plan["batch_size"]):
        results, predictions = [], {}
        for candidate in plan["candidates"][start:start + plan["batch_size"]]:
            result, fitted_predictions = trial_result(model, candidate, folds, reference, cache)
            results.append(result)
            predictions[candidate["configuration"]] = fitted_predictions
            print(f"{model} {len(trials) + len(results)}/{CAP} {candidate['description']} "
                  f"F1={result['macro_f1_mean']:.6f} accuracy={result['accuracy_mean']:.6f}",
                  flush=True)
        record, current = batch_summary(progress, selected, results, plan)
        if current["configuration"] != selected["configuration"]:
            selected_predictions = predictions[current["configuration"]]
        selected = current
        trials.extend(results)
        progress.append(record)
        print(f"{model} batch {record['batch']} | gain={record['batch_gain']:.6f} "
              f"| total={len(trials)} | {record['decision']}", flush=True)
        if record["decision"] != "continue":
            break
    write_json(output / "combined_comparison.json", {
        "model": model,
        "evaluation": "five_fold_development_cross_validation",
        "selection_rule": plan["selection_rule"],
        "final_plan_sha256": identity,
        **plan["provenance"],
        "stop_reason": progress[-1]["decision"],
        "selected_configuration": selected["configuration"],
        "batches": progress,
        "trials": trials,
    })
    fields = ("configuration", "stage", "batch", "description", "macro_f1_mean",
              "macro_f1_sample_sd", "accuracy_mean", "accuracy_sample_sd")
    table = pd.DataFrame([{key: trial.get(key) for key in fields} for trial in trials])
    table["batch"] = table["batch"].astype("Int64")
    table["selected"] = table["configuration"].eq(selected["configuration"])
    table.to_csv(output / "comparison.csv", index=False, lineterminator="\n")
    pd.DataFrame(progress).to_csv(output / "batch_progress.csv", index=False, lineterminator="\n")
    selected_predictions.to_csv(output / "selected_validation_predictions.csv",
                                index=False, lineterminator="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--freeze-plan", action="store_true")
    args = parser.parse_args()
    folder = PROJECT / "results" / args.model
    output = folder / "final_search"
    plan_path = output / "search_plan.json"
    archive, provenance = archive_inputs(args.model, folder)
    plan = freeze_plan(args.model, archive, provenance)
    if args.freeze_plan:
        output.mkdir(parents=True, exist_ok=True)
        if plan_path.exists():
            if plan != read_json(plan_path):
                raise ValueError("A different plan already exists")
        else:
            write_json(plan_path, plan)
        print(f"Frozen {args.model} plan: {fingerprint(plan_path)}")
        return
    if plan != read_json(plan_path):
        raise ValueError("The frozen plan differs from the declared candidate space or inputs")
    run_search(args.model, folder, output, plan, plan_path, archive)


if __name__ == "__main__":
    main()
