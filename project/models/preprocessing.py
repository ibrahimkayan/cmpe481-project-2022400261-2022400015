"""Fold-safe encoding and scaling for models that need standardized inputs."""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from project_data import CATEGORICAL_FEATURES


def make_preprocessor():
    """Encode preferred foot as one 0/1 column and standardize every other input.

    Use it as the first step of a Pipeline so that each fold fits the encoder
    and the scaler on its training rows only.
    """
    return ColumnTransformer(
        [("categorical", OneHotEncoder(drop="if_binary"), list(CATEGORICAL_FEATURES))],
        remainder=StandardScaler(),
    )
