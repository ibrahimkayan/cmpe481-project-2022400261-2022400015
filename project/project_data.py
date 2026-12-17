"""Load the canonical FC 25 features, labels, and player partitions."""

from dataclasses import dataclass
import json

import pandas as pd

from scripts.create_splits import DEVELOPMENT_FOLDS, SPLIT_FILE
from scripts.prepare_data import AUDIT_FILE, OUTPUT_FILE, PROFILE_FEATURES, skill_column


POSITION_LABELS = ("CAM", "CB", "CDM", "CM", "GK", "LB", "LM", "LW", "RB", "RM", "RW", "ST")
CATEGORICAL_FEATURES = ("preferred_foot",)


@dataclass(frozen=True)
class Players:
    """Feature table and label series, with player_id as their index."""

    X: pd.DataFrame
    y: pd.Series


def load_table():
    audit = json.loads(AUDIT_FILE.read_text(encoding="utf-8"))
    features = [skill_column(name) for name in audit["complete_shared_numeric_skill_features"]]
    features += list(PROFILE_FEATURES.values())
    feature_types = {
        name: "str" if name in CATEGORICAL_FEATURES else "int64" for name in features
    }
    players = pd.read_csv(
        OUTPUT_FILE, dtype={"player_id": "int64", "position": "str", **feature_types}
    )
    assignments = pd.read_csv(
        SPLIT_FILE, dtype={"player_id": "int64", "split": "str", "cv_fold": "Int64"}
    )
    if list(players.columns) != ["player_id", "position", *features] or players.isna().any().any():
        raise ValueError("Prepared CSV has unexpected columns or missing values")
    if players["position"].value_counts().to_dict() != audit["primary_position_counts"]:
        raise ValueError("Position counts differ from the audited dataset")
    if not players["preferred_foot"].isin(("Left", "Right")).all():
        raise ValueError("Unexpected preferred-foot values")
    if list(assignments.columns) != ["player_id", "split", "cv_fold"]:
        raise ValueError("Unexpected split columns")
    players = players.set_index("player_id")
    assignments = assignments.set_index("player_id")
    if not players.index.is_unique or not assignments.index.is_unique:
        raise ValueError("Player IDs must be unique in both files")
    if set(players.index) != set(assignments.index):
        raise ValueError("Prepared data and split assignments contain different player IDs")
    if not assignments["split"].isin(("development", "test")).all():
        raise ValueError("Unexpected split assignment")
    table = players.join(assignments, validate="one_to_one")
    development = table[table["split"] == "development"]
    test = table[table["split"] == "test"]
    if len(development) != 13736 or len(test) != 2425:
        raise ValueError("Development or test size differs from the shared split")
    if not development["cv_fold"].isin(range(1, DEVELOPMENT_FOLDS + 1)).all():
        raise ValueError("Each development player must be assigned a validation fold")
    if test["cv_fold"].notna().any():
        raise ValueError("Test players must have blank fold assignments")
    required_labels = set(POSITION_LABELS)
    if set(test["position"]) != required_labels or any(
        set(development.loc[development["cv_fold"] == fold, "position"]) != required_labels
        for fold in range(1, DEVELOPMENT_FOLDS + 1)
    ):
        raise ValueError("A split or fold is missing one or more classes")
    return table, features


def as_players(table, features):
    return Players(table.loc[:, features].copy(), table["position"].copy())


def load_fold(fold):
    """Return training players and validation players for a numbered fold."""
    if fold not in range(1, DEVELOPMENT_FOLDS + 1):
        raise ValueError(f"Fold must be between 1 and {DEVELOPMENT_FOLDS}")
    table, features = load_table()
    development = table[table["split"] == "development"]
    validation = development["cv_fold"] == fold
    return (
        as_players(development[~validation], features),
        as_players(development[validation], features),
    )


def load_development():
    """Return all development players for fitting a final model."""
    table, features = load_table()
    return as_players(table[table["split"] == "development"], features)


def load_test():
    """Return the held-out test players for final evaluation."""
    table, features = load_table()
    return as_players(table[table["split"] == "test"], features)


if __name__ == "__main__":
    players, features = load_table()
    print(f"Verified {len(players):,} players, {len(features)} features, {len(POSITION_LABELS)} classes.")
    print(f"Development: {sum(players['split'] == 'development'):,}; test: {sum(players['split'] == 'test'):,}.")
