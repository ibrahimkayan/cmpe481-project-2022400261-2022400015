"""Save prediction-backed holdout replays of the three aggregate-only evaluations."""

import argparse
from importlib.metadata import version
import math
from pathlib import Path
from time import perf_counter

import pandas as pd

from evaluation import evaluate_predictions
from models.extended_tree_search import fingerprint, read_json
from models.frozen_tree import save_held_out
from models.project_evaluation_report import REPLAY_MODELS, checked_matrix, selection_revision
from project_data import load_development, load_test
from scripts.create_splits import SPLIT_FILE
from scripts.prepare_data import OUTPUT_FILE, PROJECT


def make_predictions(model, original, development, features):
    if model == "logistic_regression":
        from models.logistic_regression.classifier import make_model

        fit = make_model(original["C"], original["class_weight"])
        return fit.fit(development.X, development.y).predict(features), {}
    if model == "svm":
        from models.svm.classifier import make_model

        fit = make_model(original["C"], original["gamma"])
        return fit.fit(development.X, development.y).predict(features), {}

    from models.mlp.classifier import EARLY_STOPPING_FRACTION, SEED, fit_and_predict

    predictions, history = fit_and_predict(development, features, original["settings"], SEED)
    early_stop = math.ceil(len(development.y) * EARLY_STOPPING_FRACTION)
    return predictions, {
        "seed": SEED,
        "best_epoch": history["best_epoch"],
        "epochs_run": history["epochs_run"],
        "inner_early_stopping_players": early_stop,
        "keras_version": version("keras"),
        "tensorflow_version": version("tensorflow"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=tuple(REPLAY_MODELS))
    args = parser.parse_args()
    root = PROJECT / "results" / args.model
    held_out = root / "held_out"
    output = held_out / "replay"
    if output.exists():
        raise FileExistsError(f"Holdout replay already recorded in {output}")
    original_path = held_out / "metrics.json"
    original = read_json(original_path)
    selected, _, _, _, _, validation_path = selection_revision(args.model, root, original)

    development, test = load_development(), load_test()
    if len(development.y) != 13736 or len(test.y) != 2425 or len(development.y.index.intersection(test.y.index)):
        raise ValueError("Expected the shared disjoint development and test sets")
    expected = pd.DataFrame({"player_id": test.y.index.to_numpy(), "actual_position": test.y.to_numpy()})
    checked_matrix(original, expected)
    start = perf_counter()
    predictions, details = make_predictions(args.model, original, development, test.X)
    elapsed = perf_counter() - start
    rows = expected.assign(predicted_position=predictions)
    scores = evaluate_predictions(rows["actual_position"], rows["predicted_position"])
    save_held_out(output, {
        "model": args.model,
        "evaluation": "shared_held_out_replay",
        "configuration": selected,
        "published_metrics_sha256": fingerprint(original_path),
        "validation_record_sha256": fingerprint(PROJECT / Path(validation_path)),
        "prepared_data_sha256": fingerprint(OUTPUT_FILE),
        "shared_split_sha256": fingerprint(SPLIT_FILE),
        "development_players": len(development.y),
        "fitting_players": len(development.y) - details.get("inner_early_stopping_players", 0),
        "test_players": len(test.y),
        "numpy_version": version("numpy"),
        "pandas_version": version("pandas"),
        "scikit_learn_version": version("scikit-learn"),
        "fit_predict_seconds": elapsed,
        **details,
        **scores,
    }, rows)
    print(f"{args.model}: replay macro-F1 {scores['macro_f1']:.4f}, accuracy {scores['accuracy']:.2%}; "
          f"archived macro-F1 {original['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
