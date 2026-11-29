"""Run the FC 25 Random Forest baseline on the saved development folds.

From the project root:
    .venv/Scripts/python.exe -m models.random_forest.classifier --fold 1
Omit --fold to run all five development folds.
"""

import argparse
import csv
from hashlib import sha256
import json
from statistics import mean, stdev
from time import perf_counter

import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from evaluation import evaluate_predictions
from project_data import CATEGORICAL_FEATURES, load_fold
from scripts.create_splits import DEVELOPMENT_FOLDS, SPLIT_FILE
from scripts.prepare_data import OUTPUT_FILE, PROJECT


BASELINE_PARAMETERS = {"n_estimators": 100, "random_state": 42}
RESULTS_DIR = PROJECT / "results" / "random_forest" / "baseline"


def train_forest(train, overrides=None):
    transform = ColumnTransformer(
        [("category", OneHotEncoder(handle_unknown="ignore"), list(CATEGORICAL_FEATURES))],
        remainder="passthrough",
    )
    parameters = {**BASELINE_PARAMETERS, **(overrides or {})}
    forest = RandomForestClassifier(**parameters)
    pipeline = make_pipeline(transform, forest)

    fit_start = perf_counter()
    pipeline.fit(train.X, train.y)
    fit_seconds = perf_counter() - fit_start
    return pipeline, fit_seconds


def fit_forest(train, validation, overrides=None):
    pipeline, fit_seconds = train_forest(train, overrides)
    return pipeline.steps[-1][1], pipeline.predict(validation.X), fit_seconds


def run_fold(fold):
    train, validation = load_fold(fold)
    forest, forest_predictions, fit_seconds = fit_forest(train, validation)
    reference = DummyClassifier(strategy="most_frequent")
    reference.fit(train.X, train.y)
    reference_predictions = reference.predict(validation.X)

    forest_scores = evaluate_predictions(validation.y, forest_predictions)
    reference_scores = evaluate_predictions(validation.y, reference_predictions)
    report = {
        "run": "baseline",
        "validation_fold": fold,
        "training_players": len(train.y),
        "validation_players": len(validation.y),
        "input_features": train.X.shape[1],
        "preprocessing": {"one_hot": list(CATEGORICAL_FEATURES), "other_features": "passthrough"},
        "scikit_learn_version": sklearn.__version__,
        "prepared_data_sha256": sha256(OUTPUT_FILE.read_bytes()).hexdigest(),
        "shared_split_sha256": sha256(SPLIT_FILE.read_bytes()).hexdigest(),
        "random_forest": {
            "parameters": forest.get_params(deep=False),
            "fit_seconds": fit_seconds,
            **forest_scores,
        },
        "most_frequent": {
            "predicted_label": str(reference_predictions[0]),
            **reference_scores,
        },
    }
    prediction_rows = list(zip(
        validation.y.index, validation.y, forest_predictions, reference_predictions, strict=True
    ))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prefix = RESULTS_DIR / f"fold_{fold:02d}"
    with prefix.with_name(prefix.name + "_predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("player_id", "actual_position", "random_forest", "most_frequent"))
        writer.writerows(prediction_rows)
    prefix.with_name(prefix.name + "_metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )

    print(f"Fold {fold}: {len(train.y):,} train, {len(validation.y):,} validation")
    print(
        f"Random Forest: macro-F1 {forest_scores['macro_f1']:.4f}, "
        f"accuracy {forest_scores['accuracy']:.4f}, fit {fit_seconds:.2f} s"
    )
    print(
        f"Most frequent ({reference_predictions[0]}): macro-F1 {reference_scores['macro_f1']:.4f}, "
        f"accuracy {reference_scores['accuracy']:.4f}"
    )

    return report, prediction_rows


def summarize_runs(runs):
    reports = [report for report, _ in runs]
    rows = [row for _, predictions in runs for row in predictions]
    validation_ids = {row[0] for row in rows}
    if len(validation_ids) != len(rows):
        raise ValueError("A player has more than one validation prediction")
    ordered_folds = [report["validation_fold"] for report in reports]
    first = reports[0]
    summary = {
        "evaluation": "five_fold_development_cross_validation",
        "validation_folds": ordered_folds,
        "validation_players": len(rows),
        "prepared_data_sha256": first["prepared_data_sha256"],
        "shared_split_sha256": first["shared_split_sha256"],
        "scikit_learn_version": first["scikit_learn_version"],
        "random_forest_parameters": first["random_forest"]["parameters"],
    }
    for index, name in ((2, "random_forest"), (3, "most_frequent")):
        scores = {}
        for metric in ("macro_f1", "accuracy"):
            values = [report[name][metric] for report in reports]
            scores[metric] = {
                "by_fold": values,
                "mean": mean(values),
                "sample_std": stdev(values),
            }
        summary[name] = {
            **scores,
            "pooled_validation": evaluate_predictions(
                [row[1] for row in rows], [row[index] for row in rows]
            ),
        }
    summary["random_forest"]["total_fit_seconds"] = sum(
        report["random_forest"]["fit_seconds"] for report in reports
    )
    path = RESULTS_DIR / "summary.json"
    path.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    for name in ("random_forest", "most_frequent"):
        metrics = summary[name]
        f1, accuracy = metrics["macro_f1"], metrics["accuracy"]
        print(
            f"{name} (mean +/- sample SD): macro-F1 {f1['mean']:.4f} +/- {f1['sample_std']:.4f}, "
            f"accuracy {accuracy['mean']:.4f} +/- {accuracy['sample_std']:.4f}"
        )
    print(f"Combined report: {path.relative_to(PROJECT)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fold", type=int, choices=range(1, DEVELOPMENT_FOLDS + 1),
        help="Run a single validation fold. The default is to run all five.",
    )
    args = parser.parse_args()
    folds = [args.fold] if args.fold is not None else range(1, DEVELOPMENT_FOLDS + 1)
    runs = [run_fold(fold) for fold in folds]
    if args.fold is None:
        summarize_runs(runs)


if __name__ == "__main__":
    main()
