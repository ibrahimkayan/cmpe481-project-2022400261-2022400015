"""FT-Transformer classifier and training-only feature preprocessing for FC 25."""

from dataclasses import dataclass
import os
from time import perf_counter

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
import keras
from keras import layers, ops
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
import tensorflow as tf

from project_data import CATEGORICAL_FEATURES, POSITION_LABELS


LABEL_TO_ID = {role: index for index, role in enumerate(POSITION_LABELS)}
FOOT_TO_ID = {"Left": 0, "Right": 1}
BATCH_SIZE = 256
CPU_THREADS = 4
BASE_PARAMETERS = {
    "token_width": 16,
    "attention_blocks": 1,
    "attention_heads": 2,
    "dropout": 0.10,
    "learning_rate": 0.003,
    "weight_decay": 0.0001,
    "class_weight": "none",
}


def configure_runtime():
    if keras.backend.backend() != "tensorflow":
        raise RuntimeError("Use the TensorFlow backend for this experiment")
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(CPU_THREADS)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()


@dataclass(frozen=True)
class Preprocessor:
    numeric_columns: tuple[str, ...]
    scaler: StandardScaler

    @classmethod
    def fit(cls, features):
        columns = tuple(name for name in features if name not in CATEGORICAL_FEATURES)
        return cls(columns, StandardScaler().fit(features.loc[:, list(columns)]))

    def transform(self, features):
        numeric = self.scaler.transform(features.loc[:, list(self.numeric_columns)]).astype(np.float32)
        foot = features["preferred_foot"].map(FOOT_TO_ID).to_numpy(dtype=np.int32).reshape(-1, 1)
        return {"numeric_features": numeric, "preferred_foot": foot}


class FeatureTokenizer(layers.Layer):
    """Learn independent affine tokens for numeric columns and one class token."""

    def __init__(self, width):
        super().__init__(name="feature_tokenizer")
        self.width = width

    def build(self, input_shape):
        n_features = int(input_shape[0][-1])
        limit = self.width ** -0.5
        self.numeric_weight = self.add_weight(
            name="numeric_weight", shape=(n_features, self.width),
            initializer=keras.initializers.RandomUniform(-limit, limit),
        )
        self.numeric_bias = self.add_weight(
            name="numeric_bias", shape=(n_features, self.width),
            initializer=keras.initializers.RandomUniform(-limit, limit),
        )
        self.class_token = self.add_weight(
            name="class_token", shape=(1, 1, self.width),
            initializer=keras.initializers.RandomUniform(-limit, limit),
        )

    def call(self, inputs):
        numeric, foot_token = inputs
        numeric_tokens = ops.expand_dims(numeric, -1) * self.numeric_weight + self.numeric_bias
        class_tokens = ops.broadcast_to(self.class_token, (ops.shape(numeric)[0], 1, self.width))
        return ops.concatenate((class_tokens, numeric_tokens, foot_token), axis=1)


def build_classifier(n_numeric, parameters):
    width = parameters["token_width"]
    heads = parameters["attention_heads"]
    if width % heads:
        raise ValueError("The token width must be divisible by the number of attention heads")
    dropout = parameters["dropout"]
    numeric = keras.Input(shape=(n_numeric,), name="numeric_features")
    foot = keras.Input(shape=(1,), dtype="int32", name="preferred_foot")
    foot_token = layers.Embedding(2, width, name="preferred_foot_embedding")(foot)
    tokens = FeatureTokenizer(width)((numeric, foot_token))
    for index in range(parameters["attention_blocks"]):
        last_block = index == parameters["attention_blocks"] - 1
        normalized = layers.LayerNormalization(epsilon=1e-5)(tokens) if index else tokens
        query = normalized[:, :1] if last_block else normalized
        attention = layers.MultiHeadAttention(heads, width // heads, dropout=dropout)(query, normalized)
        residual = tokens[:, :1] if last_block else tokens
        tokens = layers.Add()((residual, layers.Dropout(dropout)(attention)))
        hidden = layers.LayerNormalization(epsilon=1e-5)(tokens)
        values, gates = ops.split(layers.Dense(width * 4)(hidden), 2, axis=-1)
        gated = values * ops.relu(gates)
        projected = layers.Dense(width)(layers.Dropout(dropout)(gated))
        tokens = layers.Add()((tokens, layers.Dropout(dropout)(projected)))
    summary = layers.Activation("relu")(layers.LayerNormalization(epsilon=1e-5)(tokens[:, 0]))
    logits = layers.Dense(len(POSITION_LABELS), name="position_logits")(summary)
    model = keras.Model({"numeric_features": numeric, "preferred_foot": foot}, logits, name="ft_transformer")
    model.compile(
        optimizer=keras.optimizers.AdamW(
            learning_rate=parameters["learning_rate"], weight_decay=parameters["weight_decay"]
        ),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        jit_compile=False,
        steps_per_execution=8,
    )
    return model


def as_dataset(preprocessor, features, labels=None, *, weight_scheme="none", shuffle_seed=None):
    inputs = preprocessor.transform(features)
    if labels is None:
        data = tf.data.Dataset.from_tensor_slices(inputs)
    else:
        target = labels.map(LABEL_TO_ID).to_numpy(dtype=np.int32)
        if weight_scheme == "balanced":
            weights = compute_sample_weight("balanced", target).astype(np.float32)
            data = tf.data.Dataset.from_tensor_slices((inputs, target, weights))
        elif weight_scheme == "none":
            data = tf.data.Dataset.from_tensor_slices((inputs, target))
        else:
            raise ValueError(f"Unknown training weight scheme: {weight_scheme}")
    if shuffle_seed is not None:
        data = data.shuffle(len(features), seed=shuffle_seed, reshuffle_each_iteration=True)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 1
    return data.batch(BATCH_SIZE).with_options(options).prefetch(1)


def fit_classifier(train, parameters, epochs, seed, *, inner_validation=None, patience=None):
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    preprocessor = Preprocessor.fit(train.X)
    training = as_dataset(
        preprocessor, train.X, train.y,
        weight_scheme=parameters["class_weight"], shuffle_seed=seed,
    )
    callbacks, validation = [], None
    if inner_validation is not None:
        validation = as_dataset(preprocessor, inner_validation.X, inner_validation.y)
        callbacks = [keras.callbacks.EarlyStopping(
            monitor="val_loss", min_delta=0.0005, patience=patience, mode="min",
        )]
    model = build_classifier(len(preprocessor.numeric_columns), parameters)
    start = perf_counter()
    history = model.fit(
        training, validation_data=validation, epochs=epochs,
        callbacks=callbacks, shuffle=False, verbose=0,
    )
    elapsed = perf_counter() - start
    if not all(np.isfinite(series).all() for series in history.history.values()):
        raise RuntimeError("FT-Transformer training produced a non-finite loss")
    return model, preprocessor, history.history, elapsed


def predict_positions(model, preprocessor, features):
    logits = model.predict(as_dataset(preprocessor, features), verbose=0)
    if logits.shape != (len(features), len(POSITION_LABELS)) or not np.isfinite(logits).all():
        raise ValueError("Unexpected FT-Transformer output shape or values")
    return np.asarray(POSITION_LABELS)[logits.argmax(axis=1)]
