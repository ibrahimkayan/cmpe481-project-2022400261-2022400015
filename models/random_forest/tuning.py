"""Compare Random Forest configurations on the canonical five development folds.

Run the baseline first, then run from the project root:
    .venv/Scripts/python.exe -m models.random_forest.tuning
"""

import csv
from hashlib import sha256
import json
from statistics import mean, stdev

import sklearn

from evaluation import evaluate_predictions
from models.random_forest.classifier import BASELINE_PARAMETERS, RESULTS_DIR, fit_forest
from project_data import load_fold
from scripts.create_splits import DEVELOPMENT_FOLDS, SPLIT_FILE
from scripts.prepare_data import OUTPUT_FILE, PROJECT


OVERRIDES = {
    "depth_12": {"max_depth": 12},
    "depth_24": {"max_depth": 24},
    "leaf_3": {"min_samples_leaf": 3},
    "balanced_subsample": {"class_weight": "balanced_subsample"},
}
TUNING_DIR = RESULTS_DIR.parent / "tuning"


def summarize(name, changes, parameters, folds, rows):
    players = {row[0] for row in rows}
    if len(players) != len(rows):
        raise ValueError(f"Validation predictions overlap for {name}")
    pooled = evaluate_predictions([row[2] for row in rows], [row[3] for row in rows])
    return {
        "name": name,
        "changes_from_baseline": changes,
        "parameters": parameters,
        "folds": folds,
        "macro_f1_mean": mean(fold["macro_f1"] for fold in folds),
        "macro_f1_sample_std": stdev(fold["macro_f1"] for fold in folds),
        "accuracy_mean": mean(fold["accuracy"] for fold in folds),
        "accuracy_sample_std": stdev(fold["accuracy"] for fold in folds),
        "fit_seconds_total": sum(fold["fit_seconds"] for fold in folds),
        "pooled_validation": pooled,
    }


def scores_for_fold(fold, fit_seconds, actual, predictions):
    scores = evaluate_predictions(actual, predictions)
    return {
        "validation_fold": fold,
        "validation_players": len(actual),
        "fit_seconds": fit_seconds,
        **{metric: scores[metric] for metric in ("macro_f1", "accuracy")},
    }


def read_baseline(development_folds, provenance, expected_parameters):
    archived = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    for field, value in provenance.items():
        if archived[field] != value:
            raise ValueError(f"Saved baseline has different {field}")
    parameters = archived["random_forest_parameters"]
    if parameters != expected_parameters:
        raise ValueError("Saved baseline has different model parameters")

    fold_scores = []
    rows = []
    for fold, _, validation in development_folds:
        prefix = f"fold_{fold:02d}"
        report = json.loads((RESULTS_DIR / f"{prefix}_metrics.json").read_text(encoding="utf-8"))
        with (RESULTS_DIR / f"{prefix}_predictions.csv").open(encoding="utf-8", newline="") as stream:
            records = list(csv.DictReader(stream))
        ids = [int(record["player_id"]) for record in records]
        actual = [record["actual_position"] for record in records]
        predictions = [record["random_forest"] for record in records]
        if ids != validation.y.index.tolist() or actual != validation.y.tolist():
            raise ValueError(f"Saved baseline predictions differ from fold {fold}")
        scores = scores_for_fold(fold, report["random_forest"]["fit_seconds"], actual, predictions)
        if any(scores[metric] != report["random_forest"][metric] for metric in ("macro_f1", "accuracy")):
            raise ValueError(f"Saved baseline scores differ from fold {fold} predictions")
        fold_scores.append(scores)
        rows.extend((player, fold, label, pred) for player, label, pred in zip(ids, actual, predictions, strict=True))

    result = summarize("baseline", {}, parameters, fold_scores, rows)
    if result["pooled_validation"] != archived["random_forest"]["pooled_validation"]:
        raise ValueError("Saved baseline pooled validation scores differ from its predictions")
    return result, rows


def run_candidate(name, changes, development_folds):
    folds = []
    rows = []
    for fold, train, validation in development_folds:
        model, predictions, fit_seconds = fit_forest(train, validation, changes)
        scores = scores_for_fold(fold, fit_seconds, validation.y, predictions)
        folds.append(scores)
        rows.extend(
            (player, fold, actual, pred)
            for player, actual, pred in zip(
                validation.y.index, validation.y, predictions, strict=True
            )
        )
        print(f"{name}, fold {fold}: macro-F1 {scores['macro_f1']:.4f}, accuracy {scores['accuracy']:.4f}", flush=True)
    parameters = model.get_params(deep=False)
    return summarize(name, changes, parameters, folds, rows), rows


def write_results(report, predictions):
    TUNING_DIR.mkdir(parents=True, exist_ok=True)
    (TUNING_DIR / "comparison.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    with (TUNING_DIR / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow([
            "configuration", "mean_macro_f1", "macro_f1_sample_sd", "mean_accuracy",
            "accuracy_sample_sd", "fit_seconds_total", "selected",
        ])
        for result in report["experiments"]:
            writer.writerow([
                result["name"], result["macro_f1_mean"], result["macro_f1_sample_std"],
                result["accuracy_mean"], result["accuracy_sample_std"], result["fit_seconds_total"],
                result["name"] == report["selected_configuration"],
            ])
    with (TUNING_DIR / "selected_validation_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("player_id", "validation_fold", "actual_position", "predicted_position"))
        writer.writerows(predictions)


def main():
    from sklearn.ensemble import RandomForestClassifier

    development_folds = [
        (fold, *load_fold(fold)) for fold in range(1, DEVELOPMENT_FOLDS + 1)
    ]
    provenance = {
        "prepared_data_sha256": sha256(OUTPUT_FILE.read_bytes()).hexdigest(),
        "shared_split_sha256": sha256(SPLIT_FILE.read_bytes()).hexdigest(),
        "scikit_learn_version": sklearn.__version__,
    }
    baseline, baseline_rows = read_baseline(
        development_folds, provenance, RandomForestClassifier(**BASELINE_PARAMETERS).get_params(deep=False)
    )
    results = [baseline]
    selected, selected_rows = baseline, baseline_rows
    for name, changes in OVERRIDES.items():
        result, rows = run_candidate(name, changes, development_folds)
        if [row[:3] for row in rows] != [row[:3] for row in baseline_rows]:
            raise ValueError(f"Validation players or labels differ for {name}")
        results.append(result)
        if result["macro_f1_mean"] > selected["macro_f1_mean"]:
            selected, selected_rows = result, rows

    write_results({
        "evaluation": "five_fold_development_cross_validation",
        "selection_rule": "Highest mean macro-F1. Keep the earlier configuration on an exact tie.",
        "validation_players": len(baseline_rows),
        "selected_configuration": selected["name"],
        "reference_most_frequent": {
            "macro_f1_mean": json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))["most_frequent"]["macro_f1"]["mean"],
            "accuracy_mean": json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))["most_frequent"]["accuracy"]["mean"],
        },
        **provenance,
        "experiments": results,
    }, selected_rows)
    for result in results:
        recall = result["pooled_validation"]["per_class"]
        print(f"{result['name']}: macro-F1 {result['macro_f1_mean']:.4f} +/- {result['macro_f1_sample_std']:.4f}, "
              f"accuracy {result['accuracy_mean']:.4f}, LW/RW recall {recall['LW']['recall']:.3f}/{recall['RW']['recall']:.3f}, "
              f"fit {result['fit_seconds_total']:.2f}s")
    print(f"Selected: {selected['name']}.")


if __name__ == "__main__":
    main()
