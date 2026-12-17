"""Generate the current presentation evidence from an extended tree search."""

import argparse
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
from scripts.create_splits import SPLIT_FILE
from scripts.prepare_data import AUDIT_FILE, PROJECT, SOURCE_DIR


NAMES = {"random_forest": "Random Forest", "xgboost": "XGBoost"}
DISPLAY = {
    'features035_balanced': 'Balanced weights, 35% features, 200 trees',
    'balanced': 'Balanced class weights',
    'depth24_leaf3_features035': 'Depth 24, leaf size 3, 35% features',
    'leaf3_features035': 'Leaf size 3, 35% features',
    'depth24_balanced_subsample': 'Depth 24, weights per bootstrap sample',
    'initial_baseline': 'Original baseline',
    'balanced_shallow_slow': 'Balanced weights, depth 4, 300 rounds',
    'child_weight5': 'Minimum child weight 5',
    'child_weight3': 'Minimum child weight 3',
    'row_sampling080': '80% row sampling',
    'row_and_feature_sampling': '80% rows, 75% features',
    'shallow_regularized': 'Shallow trees with sampling',
    'feature_sampling075': '75% feature sampling',
    'initial_slower_boosting': 'Initial winner, 200 rounds',
    'depth4_rate010': 'Depth 4, learning rate 0.10',
    'balanced_rate010': 'Balanced weights, 200 rounds',
}


def role_diagnostic(predictions):
    audit = json.loads(AUDIT_FILE.read_text(encoding="utf-8"))
    payload = (SOURCE_DIR / audit["file"]).read_bytes()
    if sha256(payload).hexdigest() != audit["sha256"]:
        raise ValueError("Raw data differs from the audited snapshot")
    raw = pd.read_csv(io.BytesIO(payload), usecols=["url", "Position", "Alternative positions"],
                      keep_default_na=False)
    raw["player_id"] = raw["url"].map(lambda url: int(urlsplit(url).path.rstrip("/").rsplit("/", 1)[-1]))
    joined = predictions.merge(raw.drop(columns="url"), on="player_id", validate="one_to_one")
    if len(joined) != len(predictions) or not joined["actual_position"].eq(joined["Position"]).all():
        raise ValueError("Prediction labels differ from the original primary positions")
    alternatives = [[role.strip() for role in value.split(",") if role.strip()]
                    for value in joined["Alternative positions"]]
    slots = np.array([roles.index(prediction) + 1 if prediction in roles else 0
                      for roles, prediction in zip(alternatives, joined["predicted_position"], strict=True)])
    available = np.array([len(roles) for roles in alternatives])
    exact = joined["actual_position"].eq(joined["predicted_position"])
    table = pd.DataFrame({
        "position": joined["actual_position"], "support": 1, "exact_primary": exact,
        "errors": ~exact, "exact_or_listed_role": exact | (slots > 0),
    })
    for index in range(1, 4):
        with_slot = (available >= index) & ~exact
        table[f"error_with_alternative_slot_{index}"] = with_slot
        table[f"error_matches_alternative_slot_{index}"] = (slots == index) & ~exact
    counts = table.groupby("position", sort=True).sum()
    counts.loc["ALL"] = counts.sum()
    wide_errors = joined["actual_position"].isin(("LW", "RW")) & joined["predicted_position"].isin(("LM", "RM"))
    return counts, int(wide_errors.sum()), int((wide_errors & (slots > 0)).sum())


def plot_comparison(report, initial, output):
    candidates = sorted(report["trials"], key=lambda trial: trial["macro_f1_mean"], reverse=True)[:6]
    if initial not in candidates:
        candidates = candidates[:5] + [initial]
    fig, ax = plt.subplots(figsize=(9.4, 4.7), layout="constrained")
    name = NAMES[report["model"]]
    fig.suptitle(f"{name}: leading configurations", fontsize=16, fontweight="bold")
    for row, trial in enumerate(candidates):
        color = "#178060" if trial["configuration"] == report["selected_configuration"] else "#687C87"
        ax.errorbar(trial["macro_f1_mean"], row, xerr=trial["macro_f1_sample_sd"],
                    fmt="o", color=color, capsize=4)
    ax.set_yticks(range(len(candidates)), [DISPLAY.get(trial["configuration"], trial["configuration"]) for trial in candidates])
    ax.invert_yaxis()
    ax.set_xlabel("Development macro-F1, five-fold mean with one standard deviation")
    ax.grid(axis="x", alpha=0.23)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "leading_configurations.png", dpi=160)
    plt.close(fig)


def plot_confusion(report, selected, output):
    configuration = selected["configuration"]
    plot_position_confusion(
        report["model"], selected["pooled_validation"], DISPLAY.get(configuration, configuration),
        output / "validation_confusion_matrix.png", evaluation="validation", partition="development",
    )


def plot_position_confusion(model, pool, configuration, path, *, evaluation, partition, model_name=None):
    labels = pool["labels"]
    counts = np.asarray(pool["confusion_matrix"])
    rates = 100 * counts / counts.sum(axis=1, keepdims=True)
    name = NAMES[model] if model_name is None else model_name
    fig, ax = plt.subplots(figsize=(9.5, 8.2), layout="constrained")
    fig.suptitle(f"{name}: {evaluation} confusion matrix", fontsize=16, fontweight="bold")
    ax.set_title(f"{configuration} | {counts.sum():,} {partition} players", fontsize=10)
    colors = {"random_forest": "Greens", "ft_transformer": "Purples"}.get(model, "Blues")
    heat = ax.imshow(rates, vmin=0, vmax=100, cmap=colors)
    for row, col in np.ndindex(rates.shape):
        value = rates[row, col]
        if row == col or value >= 8:
            ax.text(col, row, f"{value:.0f}%", ha="center", va="center",
                    color="white" if value >= 58 else "#213742", fontsize=8)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), [
        f"{label} ({n:,})" for label, n in zip(labels, counts.sum(axis=1), strict=True)
    ])
    ax.set_xlabel("Predicted position")
    ax.set_ylabel("Actual position (support)")
    fig.colorbar(heat, ax=ax, shrink=0.84, format=PercentFormatter(), label="Share of actual position")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_notes(report, initial, selected, total_roles, wide_errors, wide_matches, output):
    name = NAMES[report["model"]]
    code = chr(96)
    settings = selected["parameters"]
    display = (("n_estimators", "max_depth", "max_features", "min_samples_leaf", "class_weight", "random_state")
               if report["model"] == "random_forest" else
               ("n_estimators", "learning_rate", "max_depth", "min_child_weight", "subsample",
                "colsample_bytree", "random_state"))
    setting_table = "\n".join(f"| {key} | {settings.get(key, 'library default')} |" for key in display)
    if report["model"] == "xgboost":
        setting_table += f"\n| Training sample weights | {selected['training_sample_weights']} |"
    classes = selected["pooled_validation"]["per_class"]
    errors = int(total_roles["errors"])
    matched = int(total_roles["exact_or_listed_role"] - total_roles["exact_primary"])
    dependency_file = "requirements-eda.txt" if report["model"] == "random_forest" else "requirements-xgboost.txt"
    text = f"""# {name} · expanded development results

This report records the 17-configuration stage, comprising five initial configurations and 12 predeclared additions for **85 five-fold fits** per method. The shared 35 inputs, 12 labels and development assignments were used at this stage. See the [initial results](../presentation/README.md), the [completed search](../final_search/README.md), or the [six-method evaluation](../../../reports/progress/six_method_evaluation.md).

| Selection stage | Configuration | Mean macro-F1 | Fold SD | Mean accuracy |
| --- | --- | ---: | ---: | ---: |
| Best of the initial five | {initial['configuration']} | {initial['macro_f1_mean']:.4f} | {initial['macro_f1_sample_sd']:.4f} | {initial['accuracy_mean']:.2%} |
| **Best of all 17** | **{selected['configuration']}** | **{selected['macro_f1_mean']:.4f}** | **{selected['macro_f1_sample_sd']:.4f}** | **{selected['accuracy_mean']:.2%}** |

We selected by mean validation macro-F1. Fold SD describes variation across the five folds. The complete [search plan](search_plan.json), [configuration table](comparison.csv), and [experiment record](combined_comparison.json) keep every trial and the full selected parameters.

| Selected setting | Value |
| --- | --- |
{setting_table}

## What the model gets wrong

- Left-winger precision and recall were **{classes['LW']['precision']:.1%}** and **{classes['LW']['recall']:.1%}**. Right-winger precision and recall were **{classes['RW']['precision']:.1%}** and **{classes['RW']['recall']:.1%}**.
- The model predicted **{wide_errors:,} wingers** as wide midfielders. In **{wide_matches:,}** of those cases, the predicted role was listed as an alternative for that player.
- Overall, **{matched:,} of {errors:,} primary-position errors ({matched / errors:.1%})** matched a listed alternative. The alternative list was joined after prediction. Exact primary labels define the main scores, and CSV list order is used descriptively.

Use the [configuration chart](leading_configurations.png), [confusion matrix](validation_confusion_matrix.png), [per-class metrics](per_class_metrics.csv), and [alternative-position counts](alternative_position_diagnostic.csv) to explain these results. Diagonal values in the row-normalized matrix show recall.

## Reproduce

Prepare the FC 25 data using the project README. Use {code}{dependency_file}{code} in the Python environment. Run from the repository root.

{code * 3}powershell
.\\.venv\\Scripts\\python.exe -m models.extended_tree_search --model {report["model"]}
.\\.venv\\Scripts\\python.exe -m models.extended_tree_report --model {report["model"]}
{code * 3}
"""
    (output / "README.md").write_text(text, encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=NAMES.keys())
    args = parser.parse_args()
    output = PROJECT / "results" / args.model / "extended_search"
    report = json.loads((output / "combined_comparison.json").read_text(encoding="utf-8"))
    if len(report["trials"]) != 17 or report["model"] != args.model:
        raise ValueError("Expected a complete 17-configuration comparison")
    selected = max(report["trials"], key=lambda trial: trial["macro_f1_mean"])
    initial = max((trial for trial in report["trials"] if trial["stage"] == "initial"),
                  key=lambda trial: trial["macro_f1_mean"])
    if selected["configuration"] != report["selected_configuration"]:
        raise ValueError("Saved selection differs from the selection rule")
    predictions = pd.read_csv(output / "selected_validation_predictions.csv")
    assignments = pd.read_csv(SPLIT_FILE).query("split == 'development'")[["player_id", "cv_fold"]]
    paired = predictions.merge(assignments, on="player_id", validate="one_to_one")
    if len(paired) != len(predictions) or len(paired) != len(assignments) or not paired["validation_fold"].eq(paired["cv_fold"]).all():
        raise ValueError("Predictions differ from the canonical validation assignments")
    scores = evaluate_predictions(predictions["actual_position"], predictions["predicted_position"])
    if scores != selected["pooled_validation"]:
        raise ValueError("The selected predictions do not reproduce the reported metrics")
    per_class = pd.DataFrame(scores["per_class"]).T
    per_class["support"] = per_class["support"].astype(int)
    per_class.to_csv(output / "per_class_metrics.csv", index_label="position", lineterminator="\n")
    counts, wide_errors, wide_matches = role_diagnostic(predictions)
    counts.to_csv(output / "alternative_position_diagnostic.csv", index_label="position", lineterminator="\n")
    plot_comparison(report, initial, output)
    plot_confusion(report, selected, output)
    write_notes(report, initial, selected, counts.loc["ALL"], wide_errors, wide_matches, output)
    print(f"Verified and saved {args.model} presentation evidence in {output}")


if __name__ == "__main__":
    main()
