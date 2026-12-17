"""Keras tabular ResNet and its training helpers for the 12 FC 25 positions.

The architecture is the ResNet baseline of Gorishniy et al. (2021), "Revisiting Deep
Learning Models for Tabular Data", the paper that also introduced the FT-Transformer:

    input -> Dense(width) -> n x block -> BatchNorm -> ReLU -> Dense(12, softmax)
    block(x) = x + Dropout(Dense(width)(Dropout(ReLU(Dense(width * factor)(BatchNorm(x))))))

The skip connection (x + ...) lets each block learn a correction to its input, so deeper
stacks train as stably as a shallow MLP. models/resnet/search.py runs the development
search and the held-out evaluation with the protocol of models/mlp/search.py.

Training follows the MLP exactly: every fit holds out a stratified 10% of its training rows
for early stopping, on macro-F1 or on the loss of those rows, and preprocessing and class
weights use the remaining fitting rows only.
"""

import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from evaluation import evaluate_predictions
from models.mlp.classifier import (
    CLASS_INDICES, EARLY_STOPPING_FRACTION, MAX_EPOCHS, PATIENCE, SEED, HoldoutEarlyStopping,
    encode, to_array,
)
from models.preprocessing import make_preprocessor
from project_data import POSITION_LABELS, load_fold
from scripts.create_splits import DEVELOPMENT_FOLDS
from scripts.prepare_data import PROJECT


# Settings every configuration inherits unless it overrides them. The training defaults
# match the MLP's starting point so the two searches begin from the same place.
TRAINING_DEFAULTS = {
    "hidden_factor": 2,         # block hidden layer = width * hidden_factor units
    "residual_dropout": 0.0,    # dropout on the block output, before the skip addition
    "batch_size": 64,
    "l2": 0.0,
    "early_stopping": "macro_f1",  # or "val_loss": loss on the held-out fitting rows
    "class_weight": "balanced",    # or None
}
CONFIGS = {
    "small": {"width": 64, "blocks": 1, "dropout": 0.2, "learning_rate": 1e-3},
    "base": {"width": 128, "blocks": 2, "dropout": 0.2, "learning_rate": 1e-3},
    "deep": {"width": 128, "blocks": 4, "dropout": 0.2, "learning_rate": 1e-3},
    "wide": {"width": 256, "blocks": 2, "dropout": 0.2, "learning_rate": 1e-3},
}
RESULTS_DIR = PROJECT / "results" / "resnet"
MODEL_NAME = "Keras tabular ResNet"


def resolve(config):
    """Return the full settings of a configuration."""
    return {**TRAINING_DEFAULTS, **config}


def build_model(n_inputs, settings):
    regularizer = keras.regularizers.L2(settings["l2"]) if settings["l2"] else None

    def dense(units, activation=None):
        return keras.layers.Dense(units, activation=activation, kernel_regularizer=regularizer)

    inputs = keras.Input(shape=(n_inputs,))
    x = dense(settings["width"])(inputs)
    for _ in range(settings["blocks"]):
        h = keras.layers.BatchNormalization()(x)
        h = dense(settings["width"] * settings["hidden_factor"], "relu")(h)
        h = keras.layers.Dropout(settings["dropout"])(h)
        h = dense(settings["width"])(h)
        if settings["residual_dropout"]:
            h = keras.layers.Dropout(settings["residual_dropout"])(h)
        x = keras.layers.Add()([x, h])
    x = keras.layers.ReLU()(keras.layers.BatchNormalization()(x))
    outputs = keras.layers.Dense(len(POSITION_LABELS), activation="softmax")(x)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=settings["learning_rate"]),
                  loss="sparse_categorical_crossentropy")
    return model


def fit_and_predict(train, X_score, config, seed):
    """Fit on train with an inner early-stopping split and return labels predicted for X_score."""
    settings = resolve(config)
    X_fit, X_stop, y_fit, y_stop = train_test_split(
        train.X, train.y, test_size=EARLY_STOPPING_FRACTION, stratify=train.y, random_state=SEED)
    preprocessor = make_preprocessor().fit(X_fit)
    X_fit = to_array(preprocessor, X_fit)
    y_fit = encode(y_fit)
    class_weight = None
    if settings["class_weight"] == "balanced":
        weights = compute_class_weight("balanced", classes=np.array(CLASS_INDICES), y=y_fit)
        class_weight = dict(enumerate(weights))

    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    model = build_model(X_fit.shape[1], settings)
    stopper = HoldoutEarlyStopping(to_array(preprocessor, X_stop), encode(y_stop), PATIENCE,
                                   settings["early_stopping"])
    history = model.fit(X_fit, y_fit, epochs=MAX_EPOCHS, batch_size=settings["batch_size"],
                        class_weight=class_weight, callbacks=[stopper], verbose=0)

    probabilities = model.predict(to_array(preprocessor, X_score), verbose=0)
    predicted = [POSITION_LABELS[index] for index in probabilities.argmax(axis=1)]
    record = {
        "parameters": model.count_params(),
        "best_epoch": stopper.best_epoch,
        "epochs_run": len(history.history["loss"]),
        "early_stopping_macro_f1": stopper.f1_by_epoch[stopper.best_epoch - 1],
        "train_loss_by_epoch": [round(float(v), 5) for v in history.history["loss"]],
        "early_stopping_macro_f1_by_epoch": [round(v, 5) for v in stopper.f1_by_epoch],
        "early_stopping_loss_by_epoch": [round(v, 5) for v in stopper.loss_by_epoch],
    }
    return predicted, record


def cross_validate(config):
    """Score one configuration on the five development folds."""
    scores, records = [], []
    for fold in range(1, DEVELOPMENT_FOLDS + 1):
        train, validation = load_fold(fold)
        predicted, record = fit_and_predict(train, validation.X, config, SEED + fold)
        scores.append(evaluate_predictions(validation.y, predicted))
        records.append(record)
    return scores, records


def save(stage, name, payload):
    """Write a JSON result to results/resnet/<stage>/<name>."""
    folder = RESULTS_DIR / stage
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Saved {path.relative_to(PROJECT)}")


def plot_learning_curves(name, records, stage):
    fig, (loss_ax, f1_ax) = plt.subplots(1, 2, figsize=(13, 4.5))
    for fold, record in enumerate(records, start=1):
        epochs = range(1, record["epochs_run"] + 1)
        loss_ax.plot(epochs, record["early_stopping_loss_by_epoch"], label=f"fold {fold}")
        line, = f1_ax.plot(epochs, record["early_stopping_macro_f1_by_epoch"], label=f"fold {fold}")
        f1_ax.scatter(record["best_epoch"], record["early_stopping_macro_f1"], color=line.get_color(), zorder=3)
    loss_ax.set(title="Loss on the early-stopping rows", xlabel="epoch", ylabel="loss")
    f1_ax.set(title="Macro-F1 on the early-stopping rows (dot = restored epoch)", xlabel="epoch",
              ylabel="macro-F1")
    for ax in (loss_ax, f1_ax):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"ResNet learning curves, configuration '{name}'")
    fig.tight_layout()
    folder = RESULTS_DIR / stage
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "learning_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path.relative_to(PROJECT)}")
