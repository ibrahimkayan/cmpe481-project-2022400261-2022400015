"""Multinomial logistic regression for the 12 FC 25 positions.

Run from the project folder:
    .venv/Scripts/python.exe -m models.logistic_regression
        Five-fold cross-validation over C. Saves results/logistic_regression_cv.json.
    .venv/Scripts/python.exe -m models.logistic_regression --test --C <value>
        Fits on all development players and scores the held-out test set once.
        Run only after the settings are fixed. Saves results/logistic_regression_test.json.
"""

import argparse
import json
import statistics

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from evaluation import evaluate_predictions
from models.preprocessing import make_preprocessor
from project_data import POSITION_LABELS, load_development, load_fold, load_test
from scripts.create_splits import DEVELOPMENT_FOLDS
from scripts.prepare_data import PROJECT


C_VALUES = (0.01, 0.1, 1, 10, 100)
RESULTS_DIR = PROJECT / "results"
MODEL_NAME = "multinomial logistic regression"


def make_model(c):
    # With the lbfgs solver, a multiclass target is fitted as one softmax model.
    classifier = LogisticRegression(C=c, class_weight="balanced", max_iter=5000, random_state=42)
    return Pipeline([("preprocess", make_preprocessor()), ("classifier", classifier)])


def summarize(values):
    return {"mean": statistics.mean(values), "std": statistics.stdev(values)}


def cross_validate(c):
    scores = []
    for fold in range(1, DEVELOPMENT_FOLDS + 1):
        train, validation = load_fold(fold)
        model = make_model(c).fit(train.X, train.y)
        scores.append(evaluate_predictions(validation.y, model.predict(validation.X)))
    return scores


def save(name, payload):
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / name
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {path.relative_to(PROJECT)}")


def run_cross_validation():
    results = []
    fold_scores = {}
    print(f"{'C':>8}  {'macro-F1':>15}  {'accuracy':>15}")
    for c in C_VALUES:
        scores = cross_validate(c)
        fold_scores[c] = scores
        macro_f1 = summarize([s["macro_f1"] for s in scores])
        accuracy = summarize([s["accuracy"] for s in scores])
        results.append({
            "C": c,
            "macro_f1": macro_f1,
            "accuracy": accuracy,
            "folds": [
                {"fold": k, "macro_f1": s["macro_f1"], "accuracy": s["accuracy"]}
                for k, s in enumerate(scores, start=1)
            ],
        })
        print(f"{c:>8g}  {macro_f1['mean']:.3f} ± {macro_f1['std']:.3f}  "
              f"{accuracy['mean']:.3f} ± {accuracy['std']:.3f}")

    best = max(results, key=lambda r: r["macro_f1"]["mean"])
    best_scores = fold_scores[best["C"]]
    per_class_f1 = {
        label: statistics.mean(s["per_class"][label]["f1-score"] for s in best_scores)
        for label in POSITION_LABELS
    }
    # Every development player is validated exactly once, so the summed matrix covers all of them.
    confusion = [
        [sum(s["confusion_matrix"][i][j] for s in best_scores) for j in range(len(POSITION_LABELS))]
        for i in range(len(POSITION_LABELS))
    ]
    print(f"\nBest C = {best['C']:g} (mean macro-F1 {best['macro_f1']['mean']:.3f})")
    print("Mean validation F1 per class:")
    for label, f1 in sorted(per_class_f1.items(), key=lambda item: -item[1]):
        print(f"  {label:<4} {f1:.3f}")

    save("logistic_regression_cv.json", {
        "model": MODEL_NAME,
        "selection_metric": "mean macro-F1 over the five development folds",
        "results": results,
        "best_C": best["C"],
        "best_per_class_f1": per_class_f1,
        "best_confusion_matrix": {
            "labels": list(POSITION_LABELS),
            "rows": "actual",
            "columns": "predicted",
            "matrix": confusion,
        },
    })


def run_test(c):
    development = load_development()
    test = load_test()
    model = make_model(c).fit(development.X, development.y)
    scores = evaluate_predictions(test.y, model.predict(test.X))
    print(f"Test with C = {c:g}: macro-F1 {scores['macro_f1']:.3f}, accuracy {scores['accuracy']:.3f}")
    save("logistic_regression_test.json", {"model": MODEL_NAME, "C": c, **scores})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", action="store_true", help="score the held-out test set once")
    parser.add_argument("--C", type=float, help="regularization strength for --test")
    args = parser.parse_args()
    if args.test:
        if args.C is None:
            parser.error("--test requires --C, chosen from the cross-validation results")
        run_test(args.C)
    else:
        run_cross_validation()


if __name__ == "__main__":
    main()
