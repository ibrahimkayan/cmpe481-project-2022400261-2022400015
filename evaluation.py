"""Metrics shared by the FC 25 classifiers."""

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from project_data import POSITION_LABELS


def evaluate_predictions(y_true, y_pred):
    """Evaluate prediction labels in the same row order as the true labels."""
    actual = list(y_true)
    predicted = list(y_pred)
    if not actual or len(actual) != len(predicted):
        raise ValueError("Provide equal, nonempty lists of actual and predicted labels")
    unexpected = (set(actual) | set(predicted)) - set(POSITION_LABELS)
    if unexpected:
        raise ValueError(f"Unexpected position labels: {sorted(unexpected, key=str)}")
    report = classification_report(
        actual, predicted, labels=list(POSITION_LABELS), output_dict=True, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": report["macro avg"]["f1-score"],
        "per_class": {label: report[label] for label in POSITION_LABELS},
        "labels": list(POSITION_LABELS),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=POSITION_LABELS).tolist(),
    }
