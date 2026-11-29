"""Multinomial logistic regression model and result paths for the 12 FC 25 positions."""

import json

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from models.preprocessing import make_preprocessor
from scripts.prepare_data import PROJECT


MODEL_NAME = "multinomial logistic regression"
RESULTS_DIR = PROJECT / "results" / "logistic_regression"


def make_model(c, class_weight):
    # With the lbfgs solver, a multiclass target is fitted as one softmax model.
    classifier = LogisticRegression(C=c, class_weight=class_weight, max_iter=5000, random_state=42)
    return Pipeline([("preprocess", make_preprocessor()), ("classifier", classifier)])


def save(stage, name, payload):
    """Write a JSON result to results/logistic_regression/<stage>/<name>."""
    folder = RESULTS_DIR / stage
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Saved {path.relative_to(PROJECT)}")
