"""Tune multinomial logistic regression on the five development folds and score the holdout.

Run from the project root:
    .venv/Scripts/python.exe -m models.logistic_regression.tuning
        Five-fold cross-validation over C. Saves results/logistic_regression/tuning/comparison.json.
    .venv/Scripts/python.exe -m models.logistic_regression.tuning --class-weight none
        The same search without class weights. Saves tuning/comparison_unweighted.json.
    .venv/Scripts/python.exe -m models.logistic_regression.tuning --test --C <value>
        Fits on all development players and scores the held-out test set once.
        Run only after the settings are fixed. Saves results/logistic_regression/held_out/metrics.json.
"""

import argparse
import statistics

from evaluation import evaluate_predictions
from models.logistic_regression.classifier import MODEL_NAME, make_model, save
from project_data import POSITION_LABELS, load_development, load_fold, load_test
from scripts.create_splits import DEVELOPMENT_FOLDS


C_VALUES = (0.01, 0.1, 1, 10, 100)
# Command-line choice -> scikit-learn class_weight value and result file suffix.
CLASS_WEIGHTS = {
    "balanced": ("balanced", ""),
    "none": (None, "_unweighted"),
}


def summarize(values):
    return {"mean": statistics.mean(values), "std": statistics.stdev(values)}


def cross_validate(c, class_weight):
    scores = []
    for fold in range(1, DEVELOPMENT_FOLDS + 1):
        train, validation = load_fold(fold)
        model = make_model(c, class_weight).fit(train.X, train.y)
        scores.append(evaluate_predictions(validation.y, model.predict(validation.X)))
    return scores


def run_cross_validation(weight_choice):
    class_weight, suffix = CLASS_WEIGHTS[weight_choice]
    results = []
    fold_scores = {}
    print(f"class_weight = {weight_choice}")
    print(f"{'C':>8}  {'macro-F1':>15}  {'accuracy':>15}")
    for c in C_VALUES:
        scores = cross_validate(c, class_weight)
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
    per_class = {
        label: {
            metric: statistics.mean(s["per_class"][label][metric] for s in best_scores)
            for metric in ("precision", "recall", "f1-score")
        }
        for label in POSITION_LABELS
    }
    # Every development player is validated exactly once, so the summed matrix covers all of them.
    confusion = [
        [sum(s["confusion_matrix"][i][j] for s in best_scores) for j in range(len(POSITION_LABELS))]
        for i in range(len(POSITION_LABELS))
    ]
    print(f"\nBest C = {best['C']:g} (mean macro-F1 {best['macro_f1']['mean']:.3f})")
    print("Mean validation scores per class:   precision  recall     F1")
    for label, s in sorted(per_class.items(), key=lambda item: -item[1]["f1-score"]):
        print(f"  {label:<4}{'':30}{s['precision']:.3f}   {s['recall']:.3f}  {s['f1-score']:.3f}")

    save("tuning", f"comparison{suffix}.json", {
        "model": MODEL_NAME,
        "class_weight": weight_choice,
        "selection_metric": "mean macro-F1 over the five development folds",
        "results": results,
        "best_C": best["C"],
        "best_per_class": per_class,
        "best_confusion_matrix": {
            "labels": list(POSITION_LABELS),
            "rows": "actual",
            "columns": "predicted",
            "matrix": confusion,
        },
    })


def run_test(c, weight_choice):
    class_weight, suffix = CLASS_WEIGHTS[weight_choice]
    development = load_development()
    test = load_test()
    model = make_model(c, class_weight).fit(development.X, development.y)
    scores = evaluate_predictions(test.y, model.predict(test.X))
    print(f"Test with C = {c:g}, class_weight = {weight_choice}: "
          f"macro-F1 {scores['macro_f1']:.3f}, accuracy {scores['accuracy']:.3f}")
    save("held_out", f"metrics{suffix}.json",
         {"model": MODEL_NAME, "class_weight": weight_choice, "C": c, **scores})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--class-weight", choices=CLASS_WEIGHTS, default="balanced",
                        help="weight classes inversely to their frequency (default) or not at all")
    parser.add_argument("--test", action="store_true", help="score the held-out test set once")
    parser.add_argument("--C", type=float, help="regularization strength for --test")
    args = parser.parse_args()
    if args.test:
        if args.C is None:
            parser.error("--test requires --C, chosen from the cross-validation results")
        run_test(args.C, args.class_weight)
    else:
        run_cross_validation(args.class_weight)


if __name__ == "__main__":
    main()
