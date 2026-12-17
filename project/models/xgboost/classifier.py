"""Run XGBoost development experiments on the shared FC 25 folds.

Use --fold 1 for a one-fold baseline check. With no arguments, run the
five-fold baseline. Use --tune after the baseline to compare four candidates.
"""

import argparse
from hashlib import sha256
import json
from statistics import mean, stdev
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_sample_weight
import xgboost
from xgboost import XGBClassifier

from evaluation import evaluate_predictions
from project_data import CATEGORICAL_FEATURES, POSITION_LABELS, load_fold
from scripts.create_splits import DEVELOPMENT_FOLDS, SPLIT_FILE
from scripts.prepare_data import OUTPUT_FILE, PROJECT


OUTPUT = PROJECT / "results" / "xgboost"
BASE_SETTINGS = {
    "n_estimators": 100,
    "max_depth": 6,
    "learning_rate": 0.3,
    "objective": "multi:softprob",
    "tree_method": "hist",
    "device": "cpu",
    "random_state": 42,
    "n_jobs": 4,
}
EXPERIMENTS = {
    "baseline": ({}, None),
    "depth_4": ({"max_depth": 4}, None),
    "depth_8": ({"max_depth": 8}, None),
    "slower_boosting": ({"learning_rate": 0.1, "n_estimators": 200}, None),
    "balanced_weights": ({}, "balanced"),
}
LABEL_TO_ID = {label: index for index, label in enumerate(POSITION_LABELS)}
FOLDS = tuple(range(1, DEVELOPMENT_FOLDS + 1))


def configuration(name):
    changes, weighting = EXPERIMENTS[name]
    return {"parameters": {**BASE_SETTINGS, **changes}, "training_sample_weights": weighting}


def provenance():
    return {
        "prepared_data_sha256": sha256(OUTPUT_FILE.read_bytes()).hexdigest(),
        "shared_split_sha256": sha256(SPLIT_FILE.read_bytes()).hexdigest(),
        "xgboost_version": xgboost.__version__,
        "scikit_learn_version": sklearn.__version__,
    }


def train_xgboost(train, settings):
    transform = ColumnTransformer(
        [("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
          list(CATEGORICAL_FEATURES))],
        remainder="passthrough",
    )
    target = train.y.map(LABEL_TO_ID).to_numpy(dtype=np.int32)
    weight_scheme = settings["training_sample_weights"]
    weights = (compute_sample_weight(weight_scheme, target) if weight_scheme else None)
    model = XGBClassifier(**settings["parameters"])

    start = perf_counter()
    X_train = transform.fit_transform(train.X).astype(np.float32, copy=False)
    model.fit(X_train, target, sample_weight=weights)
    elapsed = perf_counter() - start
    if not np.array_equal(model.classes_, np.arange(len(POSITION_LABELS))):
        raise ValueError("Unexpected XGBoost classes")
    if model.get_booster().num_boosted_rounds() != settings["parameters"]["n_estimators"]:
        raise ValueError("The model did not run the specified number of boosting rounds")
    return transform, model, elapsed


def predict_xgboost(transform, model, features):
    matrix = transform.transform(features).astype(np.float32, copy=False)
    return np.asarray(POSITION_LABELS)[model.predict(matrix)]


def run_fold(fold, settings):
    train, validation = load_fold(fold)
    transform, model, elapsed = train_xgboost(train, settings)
    prediction = predict_xgboost(transform, model, validation.X)
    rounds = model.get_booster().num_boosted_rounds()
    scores = evaluate_predictions(validation.y, prediction)
    report = {
        "validation_fold": fold,
        "training_players": len(train.y),
        "validation_players": len(validation.y),
        "fit_seconds": elapsed,
        "boosting_rounds": rounds,
        "macro_f1": scores["macro_f1"],
        "accuracy": scores["accuracy"],
    }
    rows = pd.DataFrame({
        "player_id": validation.y.index.to_numpy(),
        "validation_fold": fold,
        "actual_position": validation.y.to_numpy(),
        "predicted_position": prediction,
    })
    return report, rows


def run_configuration(name, folds, data_provenance):
    settings = configuration(name)
    scores, predictions = [], []
    for fold in folds:
        result, rows = run_fold(fold, settings)
        scores.append(result)
        predictions.append(rows)
        print(f"{name}, fold {fold}: macro-F1 {result['macro_f1']:.4f}, "
              f"accuracy {result['accuracy']:.2%}, fit {result['fit_seconds']:.2f} s", flush=True)
    validation = pd.concat(predictions, ignore_index=True)
    if not validation["player_id"].is_unique:
        raise ValueError("Validation predictions overlap")
    report = {"configuration": name, **settings, **data_provenance, "folds": scores}
    for metric in ("macro_f1", "accuracy"):
        values = [fold[metric] for fold in scores]
        report[f"{metric}_mean"] = mean(values)
        report[f"{metric}_sample_sd"] = stdev(values) if len(values) > 1 else None
    report["pooled_validation"] = evaluate_predictions(
        validation["actual_position"], validation["predicted_position"]
    )
    report["total_fit_seconds"] = sum(fold["fit_seconds"] for fold in scores)
    return report, validation


def write_json(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def save_baseline(report, predictions, fold):
    output = OUTPUT / ("baseline" if fold is None else f"fold_{fold:02d}_check")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "summary.json", report)
    predictions.to_csv(output / "validation_predictions.csv", index=False, lineterminator="\n")


def tune(data_provenance):
    baseline_dir = OUTPUT / "baseline"
    baseline = json.loads((baseline_dir / "summary.json").read_text(encoding="utf-8"))
    if any(baseline[key] != value for key, value in data_provenance.items()):
        raise ValueError("Saved baseline does not use the current dataset and environment")
    if any(baseline[key] != value for key, value in configuration("baseline").items()):
        raise ValueError("Saved baseline has different settings")
    if tuple(fold["validation_fold"] for fold in baseline["folds"]) != FOLDS:
        raise ValueError("Run the full baseline before tuning")
    reference = pd.read_csv(baseline_dir / "validation_predictions.csv")
    matching_columns = ["player_id", "validation_fold", "actual_position"]
    results = [baseline]
    selected, selected_predictions = baseline, reference
    for name in EXPERIMENTS:
        if name == "baseline":
            continue
        result, predictions = run_configuration(name, FOLDS, data_provenance)
        if not reference[matching_columns].equals(predictions[matching_columns]):
            raise ValueError(f"{name} does not use the same validation players as the baseline")
        results.append(result)
        if result["macro_f1_mean"] > selected["macro_f1_mean"]:
            selected, selected_predictions = result, predictions
    destination = OUTPUT / "tuning"
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "comparison.json", {
        "evaluation": "five_fold_development_cross_validation",
        "selection_rule": "Highest mean validation macro-F1. Keep the earlier configuration on an exact tie.",
        "selected_configuration": selected["configuration"],
        **data_provenance,
        "experiments": results,
    })
    selected_predictions.to_csv(destination / "selected_validation_predictions.csv",
                                index=False, lineterminator="\n")
    table = pd.DataFrame([{
        key: entry[key] for key in (
            "configuration", "macro_f1_mean", "macro_f1_sample_sd",
            "accuracy_mean", "accuracy_sample_sd", "total_fit_seconds",
        )
    } for entry in results])
    table.to_csv(destination / "comparison.csv", index=False, lineterminator="\n")
    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Selected: {selected['configuration']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fold", type=int, choices=FOLDS, help="Check one baseline fold")
    mode.add_argument("--tune", action="store_true", help="Compare the planned configurations")
    args = parser.parse_args()
    data_provenance = provenance()
    if args.tune:
        tune(data_provenance)
    else:
        folds = (args.fold,) if args.fold is not None else FOLDS
        report, predictions = run_configuration("baseline", folds, data_provenance)
        save_baseline(report, predictions, args.fold)


if __name__ == "__main__":
    main()
