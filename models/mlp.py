"""Keras MLP for the 12 FC 25 positions.

Run from the project folder after installing requirements-mlp.txt:
    .venv/Scripts/python.exe -m models.mlp
        Five-fold cross-validation over a few architectures. Saves results/mlp_cv.json
        and figures/mlp_learning_curves.png.
    .venv/Scripts/python.exe -m models.mlp --test --config <name>
        Fits on all development players and scores the held-out test set once.
        Run only after the settings are fixed. Saves results/mlp_test.json.

Every fit holds out a stratified 10% of its training rows for early stopping on macro-F1.
Preprocessing and class weights use the remaining fitting rows only, and the reported
scores come from the shared validation fold or the test set.
"""

import argparse
import json
import os
import statistics

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from evaluation import evaluate_predictions
from models.preprocessing import make_preprocessor
from project_data import POSITION_LABELS, load_development, load_fold, load_test
from scripts.create_splits import DEVELOPMENT_FOLDS
from scripts.prepare_data import PROJECT


CONFIGS = {
    "small": {"hidden_units": (64, 32), "dropout": 0.3, "learning_rate": 1e-3},
    "base": {"hidden_units": (128, 64), "dropout": 0.3, "learning_rate": 1e-3},
    "wide": {"hidden_units": (256, 128), "dropout": 0.3, "learning_rate": 1e-3},
    "base_high_dropout": {"hidden_units": (128, 64), "dropout": 0.5, "learning_rate": 1e-3},
}
EARLY_STOPPING_FRACTION = 0.10
MAX_EPOCHS = 200
PATIENCE = 15
BATCH_SIZE = 64
SEED = 42
CLASS_INDICES = list(range(len(POSITION_LABELS)))
LABEL_INDEX = {label: index for index, label in enumerate(POSITION_LABELS)}
RESULTS_DIR = PROJECT / "results"
FIGURES_DIR = PROJECT / "figures"
MODEL_NAME = "Keras MLP"


class MacroF1EarlyStopping(keras.callbacks.Callback):
    """Stop when macro-F1 on the held-out fitting rows stops improving, then restore the best weights."""

    def __init__(self, X, y, patience):
        super().__init__()
        self.X, self.y, self.patience = X, y, patience
        self.best_f1, self.best_epoch, self.best_weights, self.wait = -1.0, 0, None, 0
        self.scores = []

    def on_epoch_end(self, epoch, logs=None):
        predicted = np.asarray(self.model(self.X, training=False)).argmax(axis=1)
        score = float(f1_score(self.y, predicted, average="macro", labels=CLASS_INDICES, zero_division=0))
        self.scores.append(score)
        if score > self.best_f1:
            self.best_f1, self.best_epoch, self.wait = score, epoch + 1, 0
            self.best_weights = self.model.get_weights()
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.model.stop_training = True

    def on_train_end(self, logs=None):
        if self.best_weights is not None:
            self.model.set_weights(self.best_weights)


def build_model(n_inputs, config):
    layers = [keras.Input(shape=(n_inputs,))]
    for units in config["hidden_units"]:
        layers += [keras.layers.Dense(units, activation="relu"), keras.layers.Dropout(config["dropout"])]
    layers.append(keras.layers.Dense(len(POSITION_LABELS), activation="softmax"))
    model = keras.Sequential(layers)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=config["learning_rate"]),
                  loss="sparse_categorical_crossentropy")
    return model


def to_array(preprocessor, X):
    output = preprocessor.transform(X)
    return (output.toarray() if hasattr(output, "toarray") else output).astype("float32")


def encode(labels):
    return np.array([LABEL_INDEX[label] for label in labels])


def fit_and_predict(train, X_score, config, seed):
    """Fit on train with an inner early-stopping split and return labels predicted for X_score."""
    X_fit, X_stop, y_fit, y_stop = train_test_split(
        train.X, train.y, test_size=EARLY_STOPPING_FRACTION, stratify=train.y, random_state=SEED)
    preprocessor = make_preprocessor().fit(X_fit)
    X_fit = to_array(preprocessor, X_fit)
    y_fit = encode(y_fit)
    class_weight = compute_class_weight("balanced", classes=np.array(CLASS_INDICES), y=y_fit)

    keras.utils.set_random_seed(seed)
    model = build_model(X_fit.shape[1], config)
    stopper = MacroF1EarlyStopping(to_array(preprocessor, X_stop), encode(y_stop), PATIENCE)
    history = model.fit(X_fit, y_fit, epochs=MAX_EPOCHS, batch_size=BATCH_SIZE,
                        class_weight=dict(enumerate(class_weight)), callbacks=[stopper], verbose=0)

    probabilities = model.predict(to_array(preprocessor, X_score), verbose=0)
    predicted = [POSITION_LABELS[index] for index in probabilities.argmax(axis=1)]
    record = {
        "best_epoch": stopper.best_epoch,
        "epochs_run": len(history.history["loss"]),
        "early_stopping_macro_f1": stopper.best_f1,
        "train_loss_by_epoch": [float(v) for v in history.history["loss"]],
        "early_stopping_macro_f1_by_epoch": stopper.scores,
    }
    return predicted, record


def summarize(values):
    return {"mean": statistics.mean(values), "std": statistics.stdev(values)}


def save(name, payload):
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / name
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Saved {path.relative_to(PROJECT)}")


def plot_learning_curves(name, records):
    fig, (loss_ax, f1_ax) = plt.subplots(1, 2, figsize=(13, 4.5))
    for fold, record in enumerate(records, start=1):
        epochs = range(1, record["epochs_run"] + 1)
        loss_ax.plot(epochs, record["train_loss_by_epoch"], label=f"fold {fold}")
        line, = f1_ax.plot(epochs, record["early_stopping_macro_f1_by_epoch"], label=f"fold {fold}")
        f1_ax.scatter(record["best_epoch"], record["early_stopping_macro_f1"], color=line.get_color(), zorder=3)
    loss_ax.set(title="Training loss (class-weighted cross-entropy)", xlabel="epoch", ylabel="loss")
    f1_ax.set(title="Macro-F1 on the early-stopping rows (dot = restored epoch)", xlabel="epoch",
              ylabel="macro-F1")
    for ax in (loss_ax, f1_ax):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"MLP learning curves, configuration '{name}'")
    fig.tight_layout()
    FIGURES_DIR.mkdir(exist_ok=True)
    path = FIGURES_DIR / "mlp_learning_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path.relative_to(PROJECT)}")


def run_cross_validation():
    results = []
    scores_by_config = {}
    records_by_config = {}
    print(f"{'configuration':<18}  {'macro-F1':>15}  {'accuracy':>15}  {'mean best epoch':>15}")
    for name, config in CONFIGS.items():
        scores, records = [], []
        for fold in range(1, DEVELOPMENT_FOLDS + 1):
            train, validation = load_fold(fold)
            predicted, record = fit_and_predict(train, validation.X, config, SEED + fold)
            scores.append(evaluate_predictions(validation.y, predicted))
            records.append(record)
        scores_by_config[name], records_by_config[name] = scores, records
        macro_f1 = summarize([s["macro_f1"] for s in scores])
        accuracy = summarize([s["accuracy"] for s in scores])
        mean_epoch = statistics.mean(r["best_epoch"] for r in records)
        results.append({
            "configuration": name,
            **config,
            "macro_f1": macro_f1,
            "accuracy": accuracy,
            "mean_best_epoch": mean_epoch,
            "folds": [
                {"fold": k, "macro_f1": s["macro_f1"], "accuracy": s["accuracy"],
                 "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"]}
                for k, (s, r) in enumerate(zip(scores, records), start=1)
            ],
        })
        print(f"{name:<18}  {macro_f1['mean']:.3f} ± {macro_f1['std']:.3f}  "
              f"{accuracy['mean']:.3f} ± {accuracy['std']:.3f}  {mean_epoch:>15.1f}")

    best = max(results, key=lambda r: r["macro_f1"]["mean"])
    best_scores = scores_by_config[best["configuration"]]
    best_records = records_by_config[best["configuration"]]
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
    print(f"\nBest configuration = {best['configuration']} (mean macro-F1 {best['macro_f1']['mean']:.3f})")
    print("Mean validation scores per class:   precision  recall     F1")
    for label, s in sorted(per_class.items(), key=lambda item: -item[1]["f1-score"]):
        print(f"  {label:<4}{'':30}{s['precision']:.3f}   {s['recall']:.3f}  {s['f1-score']:.3f}")

    save("mlp_cv.json", {
        "model": MODEL_NAME,
        "class_weight": "balanced",
        "selection_metric": "mean macro-F1 over the five development folds",
        "training": {
            "early_stopping_fraction_of_training_rows": EARLY_STOPPING_FRACTION,
            "early_stopping_metric": "macro-F1",
            "patience": PATIENCE,
            "max_epochs": MAX_EPOCHS,
            "batch_size": BATCH_SIZE,
            "optimizer": "Adam",
        },
        "results": results,
        "best_configuration": best["configuration"],
        "best_per_class": per_class,
        "best_confusion_matrix": {
            "labels": list(POSITION_LABELS),
            "rows": "actual",
            "columns": "predicted",
            "matrix": confusion,
        },
        "best_learning_curves": [
            {"fold": k, "train_loss_by_epoch": r["train_loss_by_epoch"],
             "early_stopping_macro_f1_by_epoch": r["early_stopping_macro_f1_by_epoch"]}
            for k, r in enumerate(best_records, start=1)
        ],
    })
    plot_learning_curves(best["configuration"], best_records)


def run_test(name):
    config = CONFIGS[name]
    test = load_test()
    predicted, record = fit_and_predict(load_development(), test.X, config, SEED)
    scores = evaluate_predictions(test.y, predicted)
    print(f"Test with configuration '{name}': macro-F1 {scores['macro_f1']:.3f}, "
          f"accuracy {scores['accuracy']:.3f} (restored epoch {record['best_epoch']})")
    save("mlp_test.json", {"model": MODEL_NAME, "configuration": name, **config,
                           "best_epoch": record["best_epoch"], **scores})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", action="store_true", help="score the held-out test set once")
    parser.add_argument("--config", choices=CONFIGS, help="architecture for --test")
    args = parser.parse_args()
    if args.test:
        if args.config is None:
            parser.error("--test requires --config, chosen from the cross-validation results")
        run_test(args.config)
    else:
        run_cross_validation()


if __name__ == "__main__":
    main()
