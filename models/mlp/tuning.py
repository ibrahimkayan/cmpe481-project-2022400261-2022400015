"""Compare four starting MLP architectures on the five development folds.

Run from the project root after installing requirements-mlp.txt:
    .venv/Scripts/python.exe -m models.mlp.tuning
        Saves comparison.json and learning_curves.png in results/mlp/tuning/.
"""

from models.mlp.classifier import (
    CONFIGS, EARLY_STOPPING_FRACTION, MAX_EPOCHS, MODEL_NAME, PATIENCE, class_summary,
    cross_validate, fold_summary, plot_learning_curves, print_per_class, resolve, save,
)


def run_cross_validation():
    results = []
    outcomes = {}
    print(f"{'configuration':<18}  {'macro-F1':>15}  {'accuracy':>15}  {'mean best epoch':>15}")
    for name, config in CONFIGS.items():
        scores, records = cross_validate(config)
        outcomes[name] = (scores, records)
        summary = fold_summary(scores, records)
        results.append({"configuration": name, **resolve(config), **summary})
        print(f"{name:<18}  {summary['macro_f1']['mean']:.3f} ± {summary['macro_f1']['std']:.3f}  "
              f"{summary['accuracy']['mean']:.3f} ± {summary['accuracy']['std']:.3f}  "
              f"{summary['mean_best_epoch']:>15.1f}")

    best = max(results, key=lambda r: r["macro_f1"]["mean"])
    best_scores, best_records = outcomes[best["configuration"]]
    per_class, confusion = class_summary(best_scores)
    print(f"\nBest configuration = {best['configuration']} (mean macro-F1 {best['macro_f1']['mean']:.3f})")
    print_per_class(per_class)

    save("tuning", "comparison.json", {
        "model": MODEL_NAME,
        "selection_metric": "mean macro-F1 over the five development folds",
        "training": {
            "early_stopping_fraction_of_training_rows": EARLY_STOPPING_FRACTION,
            "patience": PATIENCE,
            "max_epochs": MAX_EPOCHS,
            "optimizer": "Adam",
        },
        "results": results,
        "best_configuration": best["configuration"],
        "best_per_class": per_class,
        "best_confusion_matrix": confusion,
        "best_learning_curves": [
            {"fold": k, "train_loss_by_epoch": r["train_loss_by_epoch"],
             "early_stopping_macro_f1_by_epoch": r["early_stopping_macro_f1_by_epoch"]}
            for k, r in enumerate(best_records, start=1)
        ],
    })
    plot_learning_curves(best["configuration"], best_records, "tuning")


if __name__ == "__main__":
    run_cross_validation()
