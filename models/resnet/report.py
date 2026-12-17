"""Held-out evidence files for the tabular ResNet, in the format of the other six methods.

Run from the project root after models.resnet.search --test:
    .venv/Scripts/python.exe -m models.resnet.report
        Reads the saved test predictions; no model is fitted and the test set is not scored
        again. Checks them against metrics.json, then saves per_class_metrics.csv,
        alternative_position_diagnostic.csv and confusion_matrix.png in results/resnet/held_out/.
"""

import json

import pandas as pd

from evaluation import evaluate_predictions
from models.extended_tree_report import plot_position_confusion
from models.held_out_tree_report import diagnostic_rates
from project_data import POSITION_LABELS
from scripts.prepare_data import PROJECT


HELD_OUT_DIR = PROJECT / "results" / "resnet" / "held_out"


def main():
    metrics = json.loads((HELD_OUT_DIR / "metrics.json").read_text(encoding="utf-8"))
    predictions = pd.read_csv(HELD_OUT_DIR / "predictions.csv")
    scores = evaluate_predictions(predictions["actual_position"], predictions["predicted_position"])
    if any(metrics[key] != value for key, value in scores.items()):
        raise ValueError("Stored test scores disagree with the saved predictions")

    matrix = pd.crosstab(predictions["actual_position"], predictions["predicted_position"]).reindex(
        index=POSITION_LABELS, columns=POSITION_LABELS, fill_value=0).to_numpy()
    roles, wide_errors, wide_matches = diagnostic_rates(predictions, matrix)

    per_class = pd.DataFrame(scores["per_class"]).T
    per_class["support"] = per_class["support"].astype(int)
    per_class.to_csv(HELD_OUT_DIR / "per_class_metrics.csv", index_label="position", lineterminator="\n")
    roles.to_csv(HELD_OUT_DIR / "alternative_position_diagnostic.csv", index_label="position",
                 lineterminator="\n")
    settings = metrics["settings"]
    label = (f"{metrics['configuration']}: width {settings['width']}, {settings['blocks']} blocks, "
             f"learning rate {settings['learning_rate']:g}")
    plot_position_confusion("resnet", scores, label, HELD_OUT_DIR / "confusion_matrix.png",
                            evaluation="held-out test", partition="held-out", model_name="Tabular ResNet")

    total = roles.loc["ALL"]
    print(f"Test macro-F1 {scores['macro_f1']:.4f}, primary accuracy {scores['accuracy']:.2%}, "
          f"any-listed hit rate {total['any_listed_position_hit_rate']:.2%}")
    print(f"{int(total['primary_errors_matching_alternative'])} of {int(total['errors'])} primary errors "
          f"matched a listed alternative; {wide_errors} wingers were predicted as LM or RM "
          f"({wide_matches} of them a listed alternative)")
    for name in ("per_class_metrics.csv", "alternative_position_diagnostic.csv", "confusion_matrix.png"):
        print(f"Saved {(HELD_OUT_DIR / name).relative_to(PROJECT)}")


if __name__ == "__main__":
    main()
