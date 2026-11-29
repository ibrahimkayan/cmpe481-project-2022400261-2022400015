"""Build presentation evidence from the saved Random Forest validation results."""

from collections import Counter
import csv
from hashlib import sha256
import io
import json
from urllib.parse import urlsplit

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

from models.random_forest.tuning import TUNING_DIR
from scripts.create_splits import SPLIT_FILE
from scripts.prepare_data import AUDIT_FILE, SOURCE_DIR


PRESENTATION_DIR = TUNING_DIR.parent / "presentation"
DISPLAY = {
    "baseline": "Default forest",
    "depth_12": "Maximum depth 12",
    "depth_24": "Maximum depth 24",
    "leaf_3": "Minimum leaf size 3",
    "balanced_subsample": "Balanced class weights",
}
INK = "#183831"
GREEN = "#217456"
GRAY = "#60756D"
GRID = "#DCE7E3"


def plot_configurations(results, selected):
    fig, ax = plt.subplots(figsize=(9.5, 4), layout="constrained")
    fig.suptitle("Random Forest configuration comparison", fontsize=16, fontweight="bold")
    names = [DISPLAY[result["name"]] for result in results]
    low = min(result["macro_f1_mean"] - result["macro_f1_sample_std"] for result in results)
    high = max(result["macro_f1_mean"] + result["macro_f1_sample_std"] for result in results)
    width = high - low
    for row, result in enumerate(results):
        score, spread = result["macro_f1_mean"], result["macro_f1_sample_std"]
        best = result["name"] == selected["name"]
        color = GREEN if best else GRAY
        ax.errorbar(score, row, xerr=spread, fmt="o", color=color, capsize=4, markersize=8 if best else 6)
        ax.text(
            high + 0.10 * width, row, f"{score:.4f} +/- {spread:.4f}",
            va="center", color=color, fontweight="bold" if best else "normal",
        )
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlim(low - 0.12 * width, high + 0.78 * width)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.set_xlabel("Validation macro-F1, five-fold mean with one standard deviation")
    ax.set_axisbelow(True)
    ax.xaxis.grid(color=GRID)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.savefig(PRESENTATION_DIR / "configuration_comparison.png", dpi=160)
    plt.close(fig)


def plot_confusion(selected):
    scores = selected["pooled_validation"]
    labels = scores["labels"]
    counts = np.asarray(scores["confusion_matrix"])
    normalized = counts / counts.sum(axis=1, keepdims=True) * 100
    fig, ax = plt.subplots(figsize=(9.5, 8.3), layout="constrained")
    fig.suptitle("Random Forest validation confusion matrix", fontsize=16, fontweight="bold")
    ax.set_title(f"{DISPLAY[selected['name']]} | 13,736 players across five folds", fontsize=10)
    heatmap = ax.imshow(normalized, cmap="Greens", vmin=0, vmax=100)
    for row in range(len(labels)):
        for col in range(len(labels)):
            value = normalized[row, col]
            if value >= 8 or row == col:
                ax.text(col, row, f"{value:.0f}%", ha="center", va="center",
                        color="white" if value >= 57 else INK, fontsize=8)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), [f"{code}  ({n:,})" for code, n in zip(labels, counts.sum(axis=1))])
    ax.set_xlabel("Predicted position")
    ax.set_ylabel("Actual position (support)")
    colorbar = fig.colorbar(heatmap, ax=ax, shrink=0.83, format=PercentFormatter())
    colorbar.set_label("Share of each actual position")
    fig.savefig(PRESENTATION_DIR / "validation_confusion_matrix.png", dpi=160)
    plt.close(fig)


def write_per_class(selected):
    scores = selected["pooled_validation"]
    with (PRESENTATION_DIR / "per_class_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("position", "support", "correct", "precision", "recall", "f1"))
        for i, label in enumerate(scores["labels"]):
            row = scores["per_class"][label]
            writer.writerow((
                label, int(row["support"]), scores["confusion_matrix"][i][i],
                row["precision"], row["recall"], row["f1-score"],
            ))


ALTERNATE_FIELDS = (
    "support", "players_with_alternatives", "exact_primary", "errors",
    "first_alternative_available_on_error", "second_alternative_available_on_error",
    "third_alternative_available_on_error", "first_alternative_match",
    "second_alternative_match", "third_alternative_match",
)
ALT_SLOTS = ("first", "second", "third")


def analyze_alternative_positions():
    """Describe matches to ordered alternate roles after prediction."""
    audit = json.loads(AUDIT_FILE.read_text(encoding="utf-8"))
    raw = (SOURCE_DIR / audit["file"]).read_bytes()
    if sha256(raw).hexdigest() != audit["sha256"]:
        raise ValueError("Raw dataset differs from the audited source")

    with SPLIT_FILE.open(encoding="utf-8", newline="") as stream:
        expected_folds = {
            row["player_id"]: row["cv_fold"]
            for row in csv.DictReader(stream)
            if row["split"] == "development"
        }

    player_roles = {}
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")):
        player = urlsplit(row["url"]).path.rstrip("/").rsplit("/", 1)[-1]
        if player in expected_folds:
            actual = row["Position"]
            alternatives = [value.strip() for value in row["Alternative positions"].split(",") if value.strip()]
            if actual in alternatives or len(alternatives) != len(set(alternatives)) or len(alternatives) > len(ALT_SLOTS):
                raise ValueError("Unexpected alternate-position list in the audited snapshot")
            player_roles[player] = (actual, alternatives)

    by_position = {position: Counter() for position in sorted(audit["primary_position_counts"])}
    winger_to_midfield = Counter()
    seen = set()
    with (TUNING_DIR / "selected_validation_predictions.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        for row in csv.DictReader(stream):
            player = row["player_id"]
            if player in seen or expected_folds.get(player) != row["validation_fold"]:
                raise ValueError("Selected predictions differ from the shared development folds")
            seen.add(player)
            actual, alternatives = player_roles[player]
            if actual != row["actual_position"]:
                raise ValueError("Prediction label differs from the raw primary position")
            prediction = row["predicted_position"]
            counts = by_position[actual]
            counts["support"] += 1
            counts["players_with_alternatives"] += bool(alternatives)
            if prediction == actual:
                counts["exact_primary"] += 1
                continue

            counts["errors"] += 1
            for slot in ALT_SLOTS[:len(alternatives)]:
                counts[f"{slot}_alternative_available_on_error"] += 1
            matched_slot = ALT_SLOTS[alternatives.index(prediction)] if prediction in alternatives else None
            if matched_slot:
                counts[f"{matched_slot}_alternative_match"] += 1

            if actual in {"LW", "RW"} and prediction in {"LM", "RM"}:
                winger_to_midfield["errors"] += 1
                if matched_slot:
                    winger_to_midfield["alternate_matches"] += 1

    if seen != expected_folds.keys():
        raise ValueError("Selected predictions do not cover the entire development set")
    total = Counter()
    for counts in by_position.values():
        total.update(counts)
    return total, by_position, winger_to_midfield


def count_alternate_matches(counts):
    return sum(counts[f"{slot}_alternative_match"] for slot in ALT_SLOTS)


def write_alternate_table(total, by_position):
    path = PRESENTATION_DIR / "alternative_position_diagnostic.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("actual_position", *ALTERNATE_FIELDS, "exact_or_listed_alternative"))
        for position, counts in [*by_position.items(), ("ALL", total)]:
            writer.writerow((
                position, *(counts[field] for field in ALTERNATE_FIELDS),
                counts["exact_primary"] + count_alternate_matches(counts),
            ))


def write_notes(report, selected, alternate_diagnostic):
    results = report["experiments"]
    baseline = next(result for result in results if result["name"] == "baseline")
    balanced = next(result for result in results if result["name"] == "balanced_subsample")
    table = [
        "| Configuration | Mean macro-F1 | Fold SD | Mean accuracy |",
        "| --- | ---: | ---: | ---: |",
    ]
    for result in results:
        name = DISPLAY[result["name"]]
        if result["name"] == selected["name"]:
            name += " (selected)"
        table.append(
            f"| {name} | {result['macro_f1_mean']:.4f} | {result['macro_f1_sample_std']:.4f} "
            f"| {result['accuracy_mean']:.2%} |"
        )
    score = selected["pooled_validation"]
    labels = score["labels"]
    matrix = score["confusion_matrix"]
    per_class = score["per_class"]
    winger_correct = [matrix[labels.index(code)][labels.index(code)] for code in ("LW", "RW")]
    winger_total = [int(per_class[code]["support"]) for code in ("LW", "RW")]
    predicted_midfield = sum(matrix[labels.index(code)][labels.index(pred)] for code in ("LW", "RW") for pred in ("LM", "RM"))

    totals, by_position, winger_to_midfield = alternate_diagnostic
    total_matches = count_alternate_matches(totals)
    if winger_to_midfield["errors"] != predicted_midfield:
        raise ValueError("Alternate-position diagnostic disagrees with the confusion matrix")
    if totals["support"] != sum(sum(row) for row in matrix):
        raise ValueError("Alternate-position diagnostic disagrees with validation support")
    alternate_table = [
        "| Source list slot | Errors with this slot available | Matches to this slot |",
        "| --- | ---: | ---: |",
    ]
    for slot in ALT_SLOTS:
        alternate_table.append(
            f"| {slot.title()} alternative | {totals[slot + '_alternative_available_on_error']:,} "
            f"| {totals[slot + '_alternative_match']:,} |"
        )

    note = f"""# Random Forest progress results

These are **development cross-validation results**. Each of the 13,736 development players was predicted by a model trained on the other four folds. The same 35 inputs and five folds were used throughout. The 2,425 held-out players are reserved for the final comparison.

All forests used 100 trees and seed 42. We fit preferred-foot encoding inside each training fold and changed one setting per experiment. Mean macro-F1 gives all 12 positions equal weight and was the selection metric.

{chr(10).join(table)}

The most-frequent-class reference scored {report["reference_most_frequent"]["macro_f1_mean"]:.4f} mean macro-F1 and {report["reference_most_frequent"]["accuracy_mean"]:.2%} mean accuracy.

## Findings to explain

1. **{DISPLAY[selected["name"]]} had the highest observed mean macro-F1.** The configuration scores are close. The fold standard deviation describes variation across the folds and gives no significance test for differences.
2. **Overall accuracy hides the weakest positions.** The selected forest correctly predicted {winger_correct[0]} of {winger_total[0]} left wingers and {winger_correct[1]} of {winger_total[1]} right wingers. Of the {sum(winger_total)} wingers, {predicted_midfield} were predicted as left or right midfielders. This is consistent with the crossing and dribbling overlap in the [EDA](../../eda/nearby_position_skills.png).
3. **Class weighting had mixed effects.** Right-winger recall rose from {baseline["pooled_validation"]["per_class"]["RW"]["recall"]:.1%} to {balanced["pooled_validation"]["per_class"]["RW"]["recall"]:.1%}. Left-winger recall moved from {baseline["pooled_validation"]["per_class"]["LW"]["recall"]:.1%} to {balanced["pooled_validation"]["per_class"]["LW"]["recall"]:.1%}. The weighted configuration's mean macro-F1 was {balanced["macro_f1_mean"]:.4f}.

Use the [configuration chart](configuration_comparison.png) for model selection and the [confusion matrix](validation_confusion_matrix.png) for the error analysis. The matrix percentages are normalized within each actual position. Diagonal cells show recall. The [per-class table](per_class_metrics.csv) and [full experiment record](../tuning/comparison.json) give exact values.

## Alternative-position diagnostic

Join the saved development predictions to the source's `Alternative positions` field by player ID. **{total_matches:,} of {totals["errors"]:,} primary-position errors ({total_matches / totals["errors"]:.1%})** matched a listed alternative. This includes **{winger_to_midfield["alternate_matches"]} of {winger_to_midfield["errors"]}** winger-to-wide-midfielder errors. Of the errors, {totals["first_alternative_available_on_error"]:,} had at least one listed alternative.

{chr(10).join(alternate_table)}

The slot numbers describe the order in the CSV. The source gives no preference ranking, and many players have fewer than three alternatives. Counting the primary and any listed alternative together gives **{totals["exact_primary"] + total_matches:,} of {totals["support"]:,}** development predictions ({(totals["exact_primary"] + total_matches) / totals["support"]:.1%}). This is a separate diagnostic for role overlap. Exact primary-position macro-F1 and accuracy remain the comparison metrics. See the [per-position diagnostic](alternative_position_diagnostic.csv) for the full counts.

## Reproduce

From the project root, in the Python environment with the prepared dataset:

```powershell
.\\.venv\\Scripts\\python.exe -m pip install -r requirements-eda.txt
.\\.venv\\Scripts\\python.exe -m models.random_forest.classifier
.\\.venv\\Scripts\\python.exe -m models.random_forest.tuning
.\\.venv\\Scripts\\python.exe -m models.random_forest.report
```
"""
    (PRESENTATION_DIR / "README.md").write_text(note, encoding="utf-8", newline="\n")


def main():
    report = json.loads((TUNING_DIR / "comparison.json").read_text(encoding="utf-8"))
    results = report["experiments"]
    selected = max(results, key=lambda result: result["macro_f1_mean"])
    if selected["name"] != report["selected_configuration"]:
        raise ValueError("Selected configuration differs from the best recorded macro-F1")
    PRESENTATION_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK})
    plot_configurations(results, selected)
    plot_confusion(selected)
    write_per_class(selected)
    diagnostic = analyze_alternative_positions()
    write_alternate_table(diagnostic[0], diagnostic[1])
    write_notes(report, selected, diagnostic)
    print(f"Presentation evidence saved to {PRESENTATION_DIR}")


if __name__ == "__main__":
    main()
