"""RBF-kernel support vector machine for the 12 FC 25 positions.

Run from the project folder after installing requirements-svm.txt:
    .venv/Scripts/python.exe -m models.svm
        Five-fold cross-validation over a C x gamma grid. Saves results/svm_cv.json
        and figures/svm_grid.png.
    .venv/Scripts/python.exe -m models.svm --test --C <value> --gamma <value>
        Fits on all development players and scores the held-out test set once.
        Run only after the settings are fixed. Saves results/svm_test.json.

The inputs are standardized inside the pipeline, so scikit-learn's default gamma
("scale") is about 1/35 = 0.029 here; the grid brackets that value.
"""

import argparse
import json
import statistics
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from evaluation import evaluate_predictions
from models.preprocessing import make_preprocessor
from project_data import POSITION_LABELS, load_development, load_fold, load_test
from scripts.create_splits import DEVELOPMENT_FOLDS
from scripts.prepare_data import PROJECT


# The first grid (C up to 100, gamma from 0.003) peaked at its corner, C = 100 and
# gamma = 0.003, so the grid was extended by one step in both directions.
C_VALUES = (0.1, 1, 10, 100, 1000)
GAMMA_VALUES = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3)
RESULTS_DIR = PROJECT / "results"
FIGURES_DIR = PROJECT / "figures"
MODEL_NAME = "RBF support vector machine"


def make_model(c, gamma):
    # scikit-learn trains one binary SVM per pair of positions and combines their votes.
    classifier = SVC(kernel="rbf", C=c, gamma=gamma, class_weight="balanced", cache_size=1000)
    return Pipeline([("preprocess", make_preprocessor()), ("classifier", classifier)])


def summarize(values):
    return {"mean": statistics.mean(values), "std": statistics.stdev(values)}


def save(name, payload):
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / name
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Saved {path.relative_to(PROJECT)}")


def plot_grid(results, best):
    matrix = np.array([[next(r["macro_f1"]["mean"] for r in results if r["C"] == c and r["gamma"] == g)
                        for g in GAMMA_VALUES] for c in C_VALUES])
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    image = ax.imshow(matrix, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(GAMMA_VALUES)), [f"{g:g}" for g in GAMMA_VALUES])
    ax.set_yticks(range(len(C_VALUES)), [f"{c:g}" for c in C_VALUES])
    ax.set(xlabel="gamma", ylabel="C", title="RBF SVM: mean validation macro-F1 over 5 folds")
    for i, c in enumerate(C_VALUES):
        for j, g in enumerate(GAMMA_VALUES):
            is_best = c == best["C"] and g == best["gamma"]
            ax.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center", fontsize=10,
                    color="black" if matrix[i, j] > matrix.mean() else "white",
                    fontweight="bold" if is_best else "normal")
    fig.colorbar(image, ax=ax, label="macro-F1")
    fig.tight_layout()
    FIGURES_DIR.mkdir(exist_ok=True)
    path = FIGURES_DIR / "svm_grid.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path.relative_to(PROJECT)} (best cell in bold)")


def run_cross_validation():
    folds = [load_fold(fold) for fold in range(1, DEVELOPMENT_FOLDS + 1)]
    results = []
    fold_scores = {}
    print(f"{'C':>6} {'gamma':>7}  {'macro-F1':>15}  {'accuracy':>15}  {'seconds':>8}")
    for c in C_VALUES:
        for gamma in GAMMA_VALUES:
            start = time.perf_counter()
            scores = []
            for train, validation in folds:
                model = make_model(c, gamma).fit(train.X, train.y)
                scores.append(evaluate_predictions(validation.y, model.predict(validation.X)))
            seconds = time.perf_counter() - start
            fold_scores[c, gamma] = scores
            macro_f1 = summarize([s["macro_f1"] for s in scores])
            accuracy = summarize([s["accuracy"] for s in scores])
            results.append({
                "C": c,
                "gamma": gamma,
                "macro_f1": macro_f1,
                "accuracy": accuracy,
                "seconds_for_five_folds": seconds,
                "folds": [
                    {"fold": k, "macro_f1": s["macro_f1"], "accuracy": s["accuracy"]}
                    for k, s in enumerate(scores, start=1)
                ],
            })
            print(f"{c:>6g} {gamma:>7g}  {macro_f1['mean']:.4f} ± {macro_f1['std']:.4f}  "
                  f"{accuracy['mean']:.4f} ± {accuracy['std']:.4f}  {seconds:>8.1f}")

    best = max(results, key=lambda r: r["macro_f1"]["mean"])
    best_scores = fold_scores[best["C"], best["gamma"]]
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
    print(f"\nBest C = {best['C']:g}, gamma = {best['gamma']:g} "
          f"(mean macro-F1 {best['macro_f1']['mean']:.4f})")
    print("Mean validation scores per class:   precision  recall     F1")
    for label, s in sorted(per_class.items(), key=lambda item: -item[1]["f1-score"]):
        print(f"  {label:<4}{'':30}{s['precision']:.3f}   {s['recall']:.3f}  {s['f1-score']:.3f}")

    save("svm_cv.json", {
        "model": MODEL_NAME,
        "class_weight": "balanced",
        "selection_metric": "mean macro-F1 over the five development folds",
        "results": results,
        "best_C": best["C"],
        "best_gamma": best["gamma"],
        "best_per_class": per_class,
        "best_confusion_matrix": {
            "labels": list(POSITION_LABELS),
            "rows": "actual",
            "columns": "predicted",
            "matrix": confusion,
        },
    })
    plot_grid(results, best)


def run_test(c, gamma):
    development = load_development()
    test = load_test()
    model = make_model(c, gamma).fit(development.X, development.y)
    scores = evaluate_predictions(test.y, model.predict(test.X))
    print(f"Test with C = {c:g}, gamma = {gamma:g}: macro-F1 {scores['macro_f1']:.3f}, "
          f"accuracy {scores['accuracy']:.3f}")
    save("svm_test.json", {"model": MODEL_NAME, "C": c, "gamma": gamma, **scores})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", action="store_true", help="score the held-out test set once")
    parser.add_argument("--C", type=float, help="regularization strength for --test")
    parser.add_argument("--gamma", type=float, help="RBF kernel width for --test")
    args = parser.parse_args()
    if args.test:
        if args.C is None or args.gamma is None:
            parser.error("--test requires --C and --gamma, chosen from the cross-validation results")
        run_test(args.C, args.gamma)
    else:
        run_cross_validation()


if __name__ == "__main__":
    main()
