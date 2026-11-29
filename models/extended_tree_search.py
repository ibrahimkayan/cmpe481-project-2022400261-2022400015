"""Extend a tree-model search while preserving the five reviewed initial trials."""

import argparse
from hashlib import sha256
import json
from statistics import mean, stdev

import numpy as np
import pandas as pd
import sklearn

from evaluation import evaluate_predictions
from project_data import load_fold
from scripts.create_splits import DEVELOPMENT_FOLDS, SPLIT_FILE
from scripts.prepare_data import OUTPUT_FILE, PROJECT


KEYS = ["player_id", "validation_fold", "actual_position"]
METRICS = ("macro_f1", "accuracy")


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def reference_rows(folds):
    return pd.concat([
        pd.DataFrame({
            "player_id": val.y.index.to_numpy(),
            "validation_fold": fold,
            "actual_position": val.y.to_numpy(),
        }) for fold, _, val in folds
    ], ignore_index=True)


def summarize_predictions(predictions, reference, durations):
    if not predictions[KEYS].equals(reference) or not predictions["player_id"].is_unique:
        raise ValueError("Validation IDs, labels, or fold assignments differ from the shared split")
    folds = []
    for fold, group in predictions.groupby("validation_fold", sort=True):
        scores = evaluate_predictions(group["actual_position"], group["predicted_position"])
        folds.append({
            "validation_fold": int(fold),
            "validation_players": len(group),
            "fit_seconds": durations[int(fold)],
            **{metric: scores[metric] for metric in METRICS},
        })
    result = {"folds": folds}
    for metric in METRICS:
        values = [fold[metric] for fold in folds]
        result[f"{metric}_mean"] = mean(values)
        result[f"{metric}_sample_sd"] = stdev(values)
    result["pooled_validation"] = evaluate_predictions(
        predictions["actual_position"], predictions["predicted_position"]
    )
    return result


def normalize_initial(archive):
    trials = []
    for trial in archive["experiments"]:
        name = trial.get("configuration", trial.get("name"))
        item = {
            "configuration": "initial_" + name,
            "stage": "initial",
            "parameters": trial["parameters"],
            "training_sample_weights": trial.get("training_sample_weights"),
            "folds": trial["folds"],
            "pooled_validation": trial["pooled_validation"],
        }
        for metric in METRICS:
            item[f"{metric}_mean"] = trial[f"{metric}_mean"]
            item[f"{metric}_sample_sd"] = trial.get(
                f"{metric}_sample_sd", trial.get(f"{metric}_sample_std")
            )
        trials.append(item)
    return trials


def verify_initial(archive, plan, folder, reference):
    for key in ("shared_split_sha256", "prepared_data_sha256", "scikit_learn_version"):
        if archive[key] != plan["provenance"][key]:
            raise ValueError(f"Original results differ from current {key}")
    if plan["model"] == "xgboost" and archive["xgboost_version"] != plan["provenance"]["xgboost_version"]:
        raise ValueError("Original results use a different XGBoost version")

    trials = normalize_initial(archive)
    if len(trials) != 5:
        raise ValueError("Expected five original configurations")
    initial_best = max(trials, key=lambda trial: trial["macro_f1_mean"])
    if initial_best["configuration"] != "initial_" + archive["selected_configuration"]:
        raise ValueError("The original selected model does not match its metrics")
    for item in trials:
        if [fold["validation_fold"] for fold in item["folds"]] != list(range(1, DEVELOPMENT_FOLDS + 1)):
            raise ValueError("An original configuration is missing a shared fold")
        for metric in METRICS:
            values = [fold[metric] for fold in item["folds"]]
            if item[f"{metric}_mean"] != mean(values) or item[f"{metric}_sample_sd"] != stdev(values):
                raise ValueError("Original fold metrics do not reproduce the reported statistics")

    saved = pd.read_csv(folder / "tuning/selected_validation_predictions.csv")
    durations = {fold["validation_fold"]: fold["fit_seconds"] for fold in initial_best["folds"]}
    verified = summarize_predictions(saved, reference, durations)
    for key in ("macro_f1_mean", "accuracy_mean", "pooled_validation"):
        if verified[key] != initial_best[key]:
            raise ValueError("Original winner predictions do not reproduce the archived metrics")
    return trials, initial_best, saved


def run_candidate(model, settings, folds):
    chunks, durations = [], {}
    if model == "random_forest":
        from models.random_forest.classifier import fit_forest

        for fold, train, validation in folds:
            model_fit, prediction, elapsed = fit_forest(train, validation, settings["parameters"])
            if model_fit.get_params(deep=False) != settings["parameters"]:
                raise ValueError("Random Forest fit did not use the frozen parameters")
            chunks.append(pd.DataFrame({
                "player_id": validation.y.index.to_numpy(),
                "validation_fold": fold,
                "actual_position": validation.y.to_numpy(),
                "predicted_position": prediction,
            }))
            durations[fold] = elapsed
    else:
        from models.xgboost.classifier import run_fold

        for fold, _, _ in folds:
            info, predictions = run_fold(fold, settings)
            chunks.append(predictions)
            durations[fold] = info["fit_seconds"]
    return pd.concat(chunks, ignore_index=True), durations


def trial_result(model, trial, folds, reference, cache):
    metrics_path = cache / (trial["configuration"] + ".json")
    predictions_path = cache / (trial["configuration"] + ".csv.gz")
    if metrics_path.exists():
        saved = read_json(metrics_path)
        if any(saved[key] != value for key, value in trial.items()):
            raise ValueError("Cached trial settings differ from the frozen plan")
        predictions = pd.read_csv(predictions_path)
        durations = {fold["validation_fold"]: fold["fit_seconds"] for fold in saved["folds"]}
        if summarize_predictions(predictions, reference, durations) != {
            key: value for key, value in saved.items() if key not in trial
        }:
            raise ValueError("Cached predictions do not reproduce their metrics")
        return saved, predictions

    predictions, durations = run_candidate(model, trial, folds)
    result = {**trial, **summarize_predictions(predictions, reference, durations)}
    temporary = predictions_path.with_suffix(".tmp")
    predictions.to_csv(temporary, index=False, lineterminator="\n", compression="gzip")
    temporary.replace(predictions_path)
    write_json(metrics_path, result)
    return result, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("random_forest", "xgboost"))
    args = parser.parse_args()
    folder = PROJECT / "results" / args.model
    output = folder / "extended_search"
    plan_path = output / "search_plan.json"
    plan = read_json(plan_path)
    inputs = {
        "prepared_data_sha256": fingerprint(OUTPUT_FILE),
        "shared_split_sha256": fingerprint(SPLIT_FILE),
        "initial_comparison_sha256": fingerprint(folder / "tuning/comparison.json"),
        "initial_predictions_sha256": fingerprint(folder / "tuning/selected_validation_predictions.csv"),
        "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }
    if args.model == "xgboost":
        import xgboost
        inputs["xgboost_version"] = xgboost.__version__
    if plan["model"] != args.model or plan["provenance"] != inputs:
        raise ValueError("The branch, source artifacts, or environment differ from the frozen plan")
    if len(plan["new_trials"]) != 12 or len({trial["configuration"] for trial in plan["new_trials"]}) != 12:
        raise ValueError("Expected twelve distinct additional configurations")
    folds = [(fold, *load_fold(fold)) for fold in range(1, DEVELOPMENT_FOLDS + 1)]
    reference = reference_rows(folds)
    if len(reference) != 13736 or not reference["player_id"].is_unique:
        raise ValueError("Expected one validation prediction per development player")
    archive = read_json(folder / "tuning/comparison.json")
    trials, selected, selected_predictions = verify_initial(archive, plan, folder, reference)
    cache = OUTPUT_FILE.parent / ".extended_search_cache" / args.model / fingerprint(plan_path)
    cache.mkdir(parents=True, exist_ok=True)
    for index, trial in enumerate(plan["new_trials"], start=1):
        result, predictions = trial_result(args.model, trial, folds, reference, cache)
        trials.append(result)
        if result["macro_f1_mean"] > selected["macro_f1_mean"]:
            selected, selected_predictions = result, predictions
        print(f"{args.model} {index:02d}/12 {trial['configuration']}: "
              f"F1={result['macro_f1_mean']:.6f}, accuracy={result['accuracy_mean']:.6f}", flush=True)
    write_json(output / "combined_comparison.json", {
        "model": args.model,
        "evaluation": "five_fold_development_cross_validation",
        "selection_rule": plan["selection_rule"],
        "search_plan_sha256": fingerprint(plan_path),
        **inputs,
        "selected_configuration": selected["configuration"],
        "trials": trials,
    })
    fields = ("configuration", "stage", "macro_f1_mean", "macro_f1_sample_sd",
              "accuracy_mean", "accuracy_sample_sd")
    table = pd.DataFrame([{key: trial[key] for key in fields} for trial in trials])
    table["selected"] = table["configuration"].eq(selected["configuration"])
    table.to_csv(output / "comparison.csv", index=False, lineterminator="\n")
    selected_predictions.to_csv(output / "selected_validation_predictions.csv",
                                index=False, lineterminator="\n")
    print(f"{args.model} selected: {selected['configuration']} ({selected['macro_f1_mean']:.6f})", flush=True)


if __name__ == "__main__":
    main()
