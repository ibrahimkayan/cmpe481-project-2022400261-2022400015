"""RBF-kernel support vector machine and result paths for the 12 FC 25 positions."""

import json

from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from models.preprocessing import make_preprocessor
from scripts.prepare_data import PROJECT


MODEL_NAME = "RBF support vector machine"
RESULTS_DIR = PROJECT / "results" / "svm"


def make_model(c, gamma):
    # scikit-learn trains one binary SVM per pair of positions and combines their votes.
    classifier = SVC(kernel="rbf", C=c, gamma=gamma, class_weight="balanced", cache_size=1000)
    return Pipeline([("preprocess", make_preprocessor()), ("classifier", classifier)])


def save(stage, name, payload):
    """Write a JSON result to results/svm/<stage>/<name>."""
    folder = RESULTS_DIR / stage
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Saved {path.relative_to(PROJECT)}")
