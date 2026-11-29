"""Create XGBoost presentation evidence from development predictions."""

from hashlib import sha256
import io
import json
from urllib.parse import urlsplit

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from evaluation import evaluate_predictions
from models.xgboost.classifier import OUTPUT, provenance
from scripts.create_splits import SPLIT_FILE
from scripts.prepare_data import AUDIT_FILE, SOURCE_DIR


PRESENTATION = OUTPUT / "presentation"
NAMES = {
    "baseline": "Baseline",
    "depth_4": "Maximum depth 4",
    "depth_8": "Maximum depth 8",
    "slower_boosting": "Lower rate, 200 rounds",
    "balanced_weights": "Balanced training weights",
}


def joined_positions(predictions):
    assignments = pd.read_csv(SPLIT_FILE).query("split == 'development'")
    expected = assignments.set_index("player_id")["cv_fold"]
    received = predictions.set_index("player_id")
    if not received.index.is_unique or set(received.index) != set(expected.index):
        raise ValueError("Predictions must cover each development player once")
    if not np.array_equal(received["validation_fold"], expected.reindex(received.index)):
        raise ValueError("A prediction belongs to a different development fold")

    audit = json.loads(AUDIT_FILE.read_text(encoding="utf-8"))
    raw = (SOURCE_DIR / audit["file"]).read_bytes()
    if sha256(raw).hexdigest() != audit["sha256"]:
        raise ValueError("Source data differs from the audit")
    source = pd.read_csv(io.BytesIO(raw), usecols=["url", "Position", "Alternative positions"],
                         keep_default_na=False)
    source["player_id"] = source["url"].map(
        lambda url: int(urlsplit(url).path.rstrip("/").rsplit("/", 1)[-1])
    )
    joined = predictions.merge(source.drop(columns="url"), on="player_id", validate="one_to_one")
    if len(joined) != len(predictions) or not joined["actual_position"].eq(joined["Position"]).all():
        raise ValueError("Saved predictions do not match the source primary positions")
    return joined


def describe_alternatives(joined):
    alternatives = [[slot.strip() for slot in text.split(",") if slot.strip()]
                    for text in joined["Alternative positions"]]
    hits = np.array([
        roles.index(label) + 1 if label in roles else 0
        for roles, label in zip(alternatives, joined["predicted_position"], strict=True)
    ])
    exact = joined["actual_position"].eq(joined["predicted_position"])
    counts = pd.DataFrame({
        "position": joined["actual_position"],
        "support": 1,
        "exact_primary": exact,
        "first_alternative_matches": ~exact & (hits == 1),
        "second_alternative_matches": ~exact & (hits == 2),
        "third_alternative_matches": ~exact & (hits == 3),
    })
    alternative_counts = np.array([len(roles) for roles in alternatives])
    counts["players_with_alternatives"] = alternative_counts > 0
    for number, name in enumerate(("first", "second", "third"), start=1):
        counts[f"{name}_alternative_available_on_error"] = ~exact & (alternative_counts >= number)
    counts["exact_or_alternative"] = exact | (hits > 0)
    by_class = counts.groupby("position", sort=True).sum()
    by_class.loc["ALL"] = by_class.sum()
    by_class.to_csv(PRESENTATION / "alternative_position_diagnostic.csv", lineterminator="\n")
    wing = joined["actual_position"].isin(["LW", "RW"])
    midfield = joined["predicted_position"].isin(["LM", "RM"])
    return by_class.loc["ALL"], int((wing & midfield).sum()), int((wing & midfield & (hits > 0)).sum())


def plot_configurations(experiments, winner):
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    fig.suptitle("XGBoost configuration comparison", fontsize=16, fontweight="bold")
    for index, entry in enumerate(experiments):
        color = "#0C688F" if entry["configuration"] == winner else "#667E8D"
        ax.errorbar(entry["macro_f1_mean"], index, xerr=entry["macro_f1_sample_sd"],
                    fmt="o", color=color, capsize=4)
    ax.set_yticks(range(len(experiments)), [NAMES[e["configuration"]] for e in experiments])
    ax.invert_yaxis()
    ax.set_xlabel("Development macro-F1, five-fold mean with one standard deviation")
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(PRESENTATION / "configuration_comparison.png", dpi=160)
    plt.close(fig)


def plot_confusion(scores, name):
    labels = scores["labels"]
    counts = np.array(scores["confusion_matrix"])
    fractions = 100 * counts / counts.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(9.5, 8.3), layout="constrained")
    fig.suptitle("XGBoost validation confusion matrix", fontsize=16, fontweight="bold")
    ax.set_title(f"{NAMES[name]} | {counts.sum():,} players across five development folds", fontsize=10)
    heatmap = ax.imshow(fractions, cmap="Blues", vmin=0, vmax=100)
    for row in range(len(labels)):
        for col in range(len(labels)):
            value = fractions[row, col]
            if value >= 8 or row == col:
                ax.text(col, row, f"{value:.0f}%", ha="center", va="center",
                        color="white" if value >= 57 else "#203445", fontsize=8)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), [f"{label} ({n:,})" for label, n in zip(labels, counts.sum(axis=1))])
    ax.set_xlabel("Predicted position")
    ax.set_ylabel("Actual position (support)")
    fig.colorbar(heatmap, ax=ax, shrink=0.83, format=PercentFormatter(), label="Share of actual position")
    fig.savefig(PRESENTATION / "validation_confusion_matrix.png", dpi=160)
    plt.close(fig)


def write_notes(report, selected, alternative_counts, winger_errors, winger_alternatives):
    table = [
        "| Configuration | Mean macro-F1 | Fold SD | Mean accuracy |",
        "| --- | ---: | ---: | ---: |",
    ]
    for result in report["experiments"]:
        table.append(
            f"| {NAMES[result['configuration']]} | {result['macro_f1_mean']:.4f} "
            f"| {result['macro_f1_sample_sd']:.4f} | {result['accuracy_mean']:.2%} |"
        )
    classes = selected["pooled_validation"]["per_class"]
    errors = alternative_counts["support"] - alternative_counts["exact_primary"]
    matches = alternative_counts["exact_or_alternative"] - alternative_counts["exact_primary"]
    settings = selected["parameters"]
    note = f"""# XGBoost progress results

XGBoost grows trees in successive boosting rounds to reduce multiclass prediction loss. We compared a baseline, two depth limits, a lower learning rate with more rounds, and balanced sample weights computed from the training labels in each fold.

The pipeline used the same 35 raw features and five stratified development folds as Random Forest. Preferred foot was one-hot encoded within each training fold. The 12 position labels were mapped to integer indices and converted back to position codes for scoring. Each of the 13,736 development players contributed one validation prediction. The 2,425 held-out players are reserved for the final comparison.

{chr(10).join(table)}

**Selected by mean validation macro-F1:** {NAMES[selected["configuration"]]}. It used {settings["n_estimators"]} boosting rounds, a learning rate of {settings["learning_rate"]}, and maximum depth {settings["max_depth"]}. The configuration scores are close. Fold SD describes variation across the five folds.

## Errors and role overlap

- Left-winger recall was {classes["LW"]["recall"]:.1%} and right-winger recall was {classes["RW"]["recall"]:.1%}. The row-normalized confusion matrix shows where these predictions went.
- {winger_errors} wingers were predicted as wide midfielders. In {winger_alternatives} of those cases, the predicted role was listed as an alternative for the player.
- **{matches:,} of {errors:,} primary-position errors ({matches / errors:.1%})** matched a listed alternative. The [diagnostic table](alternative_position_diagnostic.csv) breaks these down by actual position and order in the source list. It uses alternatives after prediction. The exact primary position defines the main scores.

See the [configuration chart](configuration_comparison.png), [confusion matrix](validation_confusion_matrix.png), and [per-class metrics](per_class_metrics.csv). The [model comparison record](../tuning/comparison.json) contains each configuration's parameters and fold results.

## Reproduce

Prepare FC 25 using the project README. From the project root, install the packages in REQUIREMENTS, then run the baseline, tuning, and report modules from the project Python environment.

COMMANDS
"""
    backtick = chr(96)
    commands = "\n".join((
        r".\.venv\Scripts\python.exe -m pip install -r requirements-xgboost.txt",
        r".\.venv\Scripts\python.exe -m models.xgboost.classifier",
        r".\.venv\Scripts\python.exe -m models.xgboost.classifier --tune",
        r".\.venv\Scripts\python.exe -m models.xgboost.report",
    ))
    note = note.replace("REQUIREMENTS", backtick + "requirements-xgboost.txt" + backtick)
    note = note.replace("COMMANDS", f"{backtick * 3}powershell\n{commands}\n{backtick * 3}")
    (PRESENTATION / "README.md").write_text(note, encoding="utf-8", newline="\n")


def main():
    tuning = OUTPUT / "tuning"
    report = json.loads((tuning / "comparison.json").read_text(encoding="utf-8"))
    if any(report[key] != value for key, value in provenance().items()):
        raise ValueError("Saved results use a different dataset, split, or package version")
    selected = max(report["experiments"], key=lambda result: result["macro_f1_mean"])
    if selected["configuration"] != report["selected_configuration"]:
        raise ValueError("Saved configuration choice differs from the selection rule")
    predictions = pd.read_csv(tuning / "selected_validation_predictions.csv")
    scores = evaluate_predictions(predictions["actual_position"], predictions["predicted_position"])
    if scores != selected["pooled_validation"]:
        raise ValueError("Saved predictions do not reproduce the pooled scores")
    joined = joined_positions(predictions)

    PRESENTATION.mkdir(parents=True, exist_ok=True)
    alternatives, winger_errors, winger_alternatives = describe_alternatives(joined)
    per_class = pd.DataFrame.from_dict(scores["per_class"], orient="index")
    per_class["support"] = per_class["support"].astype(int)
    per_class.to_csv(PRESENTATION / "per_class_metrics.csv", index_label="position", lineterminator="\n")
    plot_configurations(report["experiments"], selected["configuration"])
    plot_confusion(scores, selected["configuration"])
    write_notes(report, selected, alternatives, winger_errors, winger_alternatives)
    print("Saved XGBoost presentation notes, charts, and per-class results.")


if __name__ == "__main__":
    main()
