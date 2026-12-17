"""Verify the completed validation search and regenerate its presentation evidence."""

import argparse
from pathlib import Path
from statistics import mean, stdev

import pandas as pd

from models.batched_tree_search import (
    MODELS, XGB_DEFAULTS, archive_inputs, batch_summary, best, freeze_plan,
)
from models.extended_tree_report import (
    DISPLAY, NAMES, plot_comparison, plot_confusion, plt, role_diagnostic,
)
from models.extended_tree_search import (
    METRICS, fingerprint, read_json, reference_rows, summarize_predictions,
)
from project_data import load_fold
from scripts.create_splits import DEVELOPMENT_FOLDS
from scripts.prepare_data import PROJECT


def load_selection(output):
    report = read_json(output / "combined_comparison.json")
    predictions = pd.read_csv(output / "selected_validation_predictions.csv")
    selected = best(report["trials"])
    if report["selected_configuration"] != selected["configuration"]:
        raise ValueError("The saved winner disagrees with mean validation macro-F1")
    return report, selected, predictions


def verify(model, folder, output):
    report, selected, predictions = load_selection(output)
    archive, provenance = archive_inputs(model, folder)
    plan_path = output / "search_plan.json"
    plan = read_json(plan_path)
    if (plan != freeze_plan(model, archive, provenance)
            or report["model"] != model
            or report["final_plan_sha256"] != fingerprint(plan_path)
            or any(report[key] != value for key, value in provenance.items())):
        raise ValueError("Final results differ from the frozen search inputs")
    trials = report["trials"]
    archived = archive["trials"]
    if trials[:len(archived)] != archived:
        raise ValueError("An archived trial has changed")
    new_trials = trials[len(archived):]
    progress = []
    incumbent = best(archived)
    for index in range(0, len(new_trials), plan["batch_size"]):
        group = new_trials[index:index + plan["batch_size"]]
        candidates = plan["candidates"][index:index + plan["batch_size"]]
        if len(group) != len(candidates) or any(
            trial[key] != value
            for trial, candidate in zip(group, candidates, strict=True)
            for key, value in candidate.items()
        ):
            raise ValueError("An executed trial differs from its predeclared batch")
        if progress and progress[-1]["decision"] != "continue":
            raise ValueError("The search continued after reaching the stopping rule")
        record, incumbent = batch_summary(progress, incumbent, group, plan)
        progress.append(record)
    if (not progress or progress != report["batches"] or selected != incumbent
            or progress[-1]["decision"] == "continue"
            or progress[-1]["decision"] != report["stop_reason"]):
        raise ValueError("The search does not reproduce the stopping rule")
    folds = [(fold, *load_fold(fold)) for fold in range(1, DEVELOPMENT_FOLDS + 1)]
    reference = reference_rows(folds)
    expected_counts = reference.groupby("validation_fold").size().to_dict()
    for trial in trials:
        fold_stats = trial["folds"]
        counts = {fold["validation_fold"]: fold["validation_players"] for fold in fold_stats}
        if len(fold_stats) != DEVELOPMENT_FOLDS or counts != expected_counts:
            raise ValueError("A trial has incomplete fold coverage")
        for metric in METRICS:
            values = [fold[metric] for fold in fold_stats]
            if trial[f"{metric}_mean"] != mean(values) or trial[f"{metric}_sample_sd"] != stdev(values):
                raise ValueError(f"A reported {metric} does not match its folds")
    durations = {fold["validation_fold"]: fold["fit_seconds"] for fold in selected["folds"]}
    if any(selected[key] != value for key, value in
           summarize_predictions(predictions, reference, durations).items()):
        raise ValueError("The final predictions do not reproduce the selected scores")
    return report, selected, predictions, plan


def batch_plot(report, anchor, output):
    batches = report["batches"]
    x = [17, *[record["cumulative_trials"] for record in batches]]
    y = [anchor["macro_f1_mean"], *[record["best_macro_f1"] for record in batches]]
    color = "#1B7658" if report["model"] == "random_forest" else "#146C92"
    fig, ax = plt.subplots(figsize=(8.5, 4.0), layout="constrained")
    ax.plot(x, y, marker="o", linewidth=2, color=color, drawstyle="steps-post")
    for trial_count, score in zip(x, y, strict=True):
        ax.annotate(f"{score:.4f}", (trial_count, score), xytext=(0, 9),
                    textcoords="offset points", ha="center", color=color)
    ax.scatter(x[1:], [record["best_batch_macro_f1"] for record in batches], s=45,
               marker="x", color="#875431", label="Best config in each new batch", zorder=4)
    ax.set_xticks(x)
    ax.set_xlim(x[0] - 2, x[-1] + 2)
    low = min(y[0], *[record["best_batch_macro_f1"] for record in batches])
    ax.set_ylim(low - 0.002, max(y) + 0.004)
    ax.set_title(f"{NAMES[report['model']]}: best macro-F1 as the search expanded",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Configurations evaluated")
    ax.set_ylabel("Mean development macro-F1")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(output / "search_progress.png", dpi=160)
    plt.close(fig)


def stage_row(label, trial):
    return (f"| {label} | {trial['configuration']} | {trial['macro_f1_mean']:.4f} "
            f"| {trial['macro_f1_sample_sd']:.4f} | {trial['accuracy_mean']:.2%} |")


def batch_row(record):
    gain = record["two_batch_gain"]
    two_batch = "Pending" if gain is None else f"{gain:+.4f}"
    decision = {"continue": "Continue", "trial_cap": "Stop at cap",
                "below_gain_threshold": "Stop below threshold"}[record["decision"]]
    return (f"| {record['batch']} | {record['new_trials']} | {record['cumulative_trials']} "
            f"| {record['best_batch_macro_f1']:.4f} | {record['best_macro_f1']:.4f} "
            f"| {record['batch_gain']:+.4f} | {two_batch} | {decision} |")


def diagnostic_row(label, trial, counts, wide_errors, wide_matches):
    classes = trial["pooled_validation"]["per_class"]
    matched = int(counts["exact_or_listed_role"] - counts["exact_primary"])
    errors = int(counts["errors"])
    return (f"| {label} | {classes['LW']['precision']:.1%} / {classes['LW']['recall']:.1%} "
            f"| {classes['RW']['precision']:.1%} / {classes['RW']['recall']:.1%} "
            f"| {wide_errors:,} ({wide_matches:,} listed) | {matched:,}/{errors:,} ({matched / errors:.1%}) |")


def write_report(report, selected, plan, output, anchor_roles, final_roles):
    model = report["model"]
    name = NAMES[model]
    trials = report["trials"]
    initial = best(trials[:5])
    anchor = best(trials[:plan["archive_size"]])
    threshold = plan["minimum_two_batch_gain"]
    last = report["batches"][-1]
    if report["stop_reason"] == "below_gain_threshold":
        reason = (f"The best mean macro-F1 gained **{last['two_batch_gain']:+.6f}** across the "
                  f"last two batches, below **{threshold:.3f}**, so we stopped at "
                  f"**{len(trials)} configurations**.")
    else:
        reason = f"The search reached the predeclared cap of **{len(trials)} configurations**."
    selection = ("The 17-trial winner kept the highest mean macro-F1 across the expanded search."
                 if selected == anchor else
                 f"The selected configuration changed to **{selected['configuration']}**, "
                 f"which tested {selected['description'].lower()}.")
    settings = selected["parameters"]
    if model == "random_forest":
        parameters = ("n_estimators", "max_depth", "max_features", "min_samples_leaf",
                      "min_samples_split", "class_weight", "random_state")
        single = "tree count, feature fraction, depth and minimum leaf size"
        joint = "combinations of tree count, feature fraction and depth, plus class weights computed per bootstrap sample"
        dependency = "requirements-eda.txt"
    else:
        parameters = ("n_estimators", "learning_rate", "max_depth", "min_child_weight",
                      "reg_lambda", "subsample", "colsample_bytree", "random_state")
        single = "boosting rounds, depth, regularization, minimum child weight and sampling fractions"
        joint = "paired learning rates and boosting rounds, depth and rounds, and regularization and sampling settings, plus uniform weights"
        dependency = "requirements-xgboost.txt"
    defaults = XGB_DEFAULTS if model == "xgboost" else {}
    previous_settings = {**defaults, **anchor["parameters"]}
    effective_settings = {**defaults, **settings}
    settings_table = "\n".join(
        f"| {key} | {previous_settings[key]} | {effective_settings[key]} |" for key in parameters
    )
    training_effects = {
        "n_estimators": "changes how many trees Random Forest averages or how many boosting rounds XGBoost runs",
        "max_depth": "sets the maximum depth of each tree",
        "max_features": "changes the fraction of inputs considered at each split",
        "min_samples_leaf": "sets the minimum sample count in a leaf",
        "min_samples_split": "sets the minimum sample count required for a split",
        "class_weight": "changes class weighting within Random Forest",
        "learning_rate": "changes how much each boosting round contributes",
        "subsample": "changes the fraction of training rows sampled for each boosting round",
        "colsample_bytree": "changes the fraction of features available to each tree",
        "min_child_weight": "changes the minimum sum of instance weight Hessians in a child",
        "reg_lambda": "changes the L2 penalty on XGBoost leaf weights",
    }
    effects = [f"- {key} {training_effects[key]}."
               for key in parameters if previous_settings[key] != effective_settings[key]]
    if model == "xgboost":
        if anchor["training_sample_weights"] != selected["training_sample_weights"]:
            effects.append("- Training sample weights change the contribution of each player to the objective.")
        settings_table += (f"\n| Training sample weights | {anchor['training_sample_weights']} | "
                           f"{selected['training_sample_weights']} |")
    highest_accuracy = max(trials, key=lambda trial: trial["accuracy_mean"])
    accuracy_tradeoff = ""
    if highest_accuracy != selected:
        accuracy_tradeoff = (
            f"The highest-accuracy trial, {highest_accuracy['configuration']} "
            f"({highest_accuracy['accuracy_mean']:.2%}), scored "
            f"{highest_accuracy['macro_f1_mean']:.4f} on macro-F1. "
            f"The selected trial scored {selected['macro_f1_mean']:.4f} on macro-F1."
        )
    accuracy_change = (selected["accuracy_mean"] - anchor["accuracy_mean"]) * 100
    fold_delta = [b["macro_f1"] - a["macro_f1"]
                  for a, b in zip(anchor["folds"], selected["folds"], strict=True)]
    folds = ", ".join(f"{x:+.4f}" for x in fold_delta)
    code = chr(96)
    markdown = f"""# {name} final tuning and development results

We reused the first 17 results (five initial configurations and 12 follow-ups), then trained **{len(trials) - 17} new configurations** on the same five stratified development folds. All **{len(trials)} configurations** represent **{len(trials) * 5} fold fits** in total, including **{(len(trials) - 17) * 5} new fits**. Every fit used the shared 35 inputs and 12 primary FC 25 positions. The 2,425 held-out players provide a separate evaluation after configuration selection.

| Selection stage | Configuration | Mean macro-F1 | Fold SD | Mean accuracy |
| --- | --- | ---: | ---: | ---: |
{stage_row("Initial 5", initial)}
{stage_row("After 5 + 12", anchor)}
{stage_row("Final development selection", selected)}

## Why we extended and where we stopped

The first expansion improved macro-F1. We wanted to check whether more settings around the winner would yield a worthwhile gain. Batch 1 varied {single} one at a time relative to the 17-trial winner. Batch 2 tested {joint}. We saved all candidates, including reserve combinations, before fitting. The [frozen plan](search_plan.json) records their full parameters in execution order.

After the first two batches, we stopped when the best mean validation macro-F1 improved by less than **{threshold:.3f}** over the last two batches combined. Additional batches were available up to **{plan['total_trial_cap']} total configurations**. {reason} The threshold expresses a practical minimum gain for the tuning budget. Fold SD describes variation across folds. The validation scores guide selection and can be optimistic after a large search.

| Batch | New trials | Total trials | Best in batch | Best so far | Batch gain | Last two batches | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
{chr(10).join(batch_row(record) for record in report['batches'])}

## What changed in training and performance

The extra trials retrained a fresh model for each configuration and fold. Encoding and any training weights used the training portion of each fold. {selection} Mean macro-F1 changed by **{selected['macro_f1_mean'] - anchor['macro_f1_mean']:+.4f}** and mean accuracy by **{accuracy_change:+.2f} percentage points** relative to the 17-trial winner. On folds 1 through 5, the macro-F1 changes were {folds}. Mean macro-F1 gives equal weight to all 12 positions and determined the final selection, with the earliest configuration retained in an exact tie. {accuracy_tradeoff}

| Setting | After 17 trials | Final |
| --- | --- | --- |
{settings_table}

{chr(10).join(effects)}

## Wingers and alternative positions

| Selection | LW precision / recall | RW precision / recall | Wingers predicted LM/RM | Primary-label errors matching an alternative |
| --- | ---: | ---: | ---: | ---: |
{diagnostic_row("After 17 trials", anchor, *anchor_roles)}
{diagnostic_row("Final selection", selected, *final_roles)}

Alternative positions are an error diagnostic joined after predictions. The reported accuracy and macro-F1 use the first listed position. The per-class table includes the change in precision, recall and F1 from the 17-trial winner. The [alternative-position counts](alternative_position_diagnostic.csv) include matches by slot and actual class.

## Evidence for the presentation

- [Search curve](search_progress.png) and [batch decisions](batch_progress.csv) show the improvement that triggered the stopping rule.
- [Leading configurations](leading_configurations.png) and the [full trial table](comparison.csv) show which configurations were competitive.
- [Validation confusion matrix](validation_confusion_matrix.png), [per-class metrics](per_class_metrics.csv), and [out-of-fold predictions](selected_validation_predictions.csv) support the error analysis. Each row of the confusion matrix is normalized by the number of actual players in that position.
- [Feature importance](feature_importance.md) measures the loss in validation macro-F1 after shuffling individual features.
- [Full experiment record](combined_comparison.json) contains fold scores, parameters, and the final choice. The [17-trial report](../extended_search/README.md) preserves the earlier stage.

## Reproduce

Prepare the audited FC 25 snapshot using the repository README and install the dependencies in {code}{dependency}{code}. Run from this branch's repository root with Python 3.12.

{code * 3}powershell
.\\.venv\\Scripts\\python.exe -m models.batched_tree_search --model {model}
.\\.venv\\Scripts\\python.exe -m models.batched_tree_report --model {model}
.\\.venv\\Scripts\\python.exe -m models.frozen_tree --model {model} --feature-importance
{code * 3}

Run the command below to refit this frozen configuration on the full development set and evaluate the shared holdout. See the [study guide](../../../reports/progress/README.md) for the recorded results. It saves accuracy, macro-F1, per-class results, a confusion matrix and player-level predictions under {code}results/{model}/held_out/{code}.

{code * 3}powershell
.\\.venv\\Scripts\\python.exe -m models.frozen_tree --model {model} --held-out
{code * 3}
"""
    (output / "README.md").write_text(markdown, encoding="utf-8", newline="\n")


def compare_methods(forest_output, xgboost_output):
    forest, rf, rf_predictions = load_selection(forest_output)
    boosting, xgb, xgb_predictions = load_selection(xgboost_output)
    keys = ["player_id", "validation_fold", "actual_position"]
    if (forest["model"] != "random_forest" or boosting["model"] != "xgboost"
            or any(forest[key] != boosting[key] for key in ("prepared_data_sha256", "shared_split_sha256"))
            or not rf_predictions[keys].equals(xgb_predictions[keys])):
        raise ValueError("The models must share identical players, labels and validation folds")
    paired = pd.DataFrame({
        "fold": [row["validation_fold"] for row in rf["folds"]],
        "random_forest_macro_f1": [row["macro_f1"] for row in rf["folds"]],
        "xgboost_macro_f1": [row["macro_f1"] for row in xgb["folds"]],
    })
    paired["xgboost_minus_random_forest"] = paired["xgboost_macro_f1"] - paired["random_forest_macro_f1"]
    paired.to_csv(xgboost_output / "paired_fold_metrics.csv", index=False, lineterminator="\n")
    rows = []
    findings = []
    for report, selected, predictions in ((forest, rf, rf_predictions), (boosting, xgb, xgb_predictions)):
        name = NAMES[report["model"]]
        classes = selected["pooled_validation"]["per_class"]
        outfield = mean(scores["f1-score"] for role, scores in classes.items() if role != "GK")
        _, errors, matches = role_diagnostic(predictions)
        last = report["batches"][-1]
        gain = last["two_batch_gain"]
        gain_text = f"{gain:+.6f}" if gain is not None else "N/A"
        stop = "Trial cap" if report["stop_reason"] == "trial_cap" else "Below 0.003 gain"
        rows.append(f"| {name} | {len(report['trials'])} | {stop} | {gain_text} "
                    f"| {selected['macro_f1_mean']:.4f} | {selected['macro_f1_sample_sd']:.4f} "
                    f"| {selected['accuracy_mean']:.2%} | {outfield:.4f} |")
        findings.append(f"- **{name}** had {classes['LW']['recall']:.1%} LW recall and "
                        f"{classes['RW']['recall']:.1%} RW recall. {matches:,} of {errors:,} wingers "
                        f"predicted as LM/RM had that wide midfield role listed as an alternative.")
    gap = xgb["macro_f1_mean"] - rf["macro_f1_mean"]
    fold_wins = int((paired["xgboost_minus_random_forest"] > 0).sum())
    forest_report = "the Random Forest report in the supplied results directory"
    if forest_output.resolve() == (PROJECT / "results/random_forest/final_search").resolve():
        forest_report = "[Random Forest report](../../random_forest/final_search/README.md)"
    markdown = f"""# Random Forest and XGBoost final development comparison

Both methods use identical development players, 35 inputs, 12 targets and five stratified validation folds. The [held-out report](../../../reports/progress/held_out_findings.md) documents test results separately. The search plans were fixed in advance. Each method applied the same stopping rule to its own macro-F1 history.

| Method | Trials | Stopping reason | Last two batches | Macro-F1 | Fold SD | Accuracy | Pooled outfield macro-F1 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(rows)}

XGBoost minus Random Forest was **{gap:+.4f} mean macro-F1**. XGBoost had higher macro-F1 on **{fold_wins} of the five shared folds**. The [paired fold table](paired_fold_metrics.csv) gives the fold-by-fold values. Pooled outfield macro-F1 uses the 11 outfield class F1 scores from predictions for the full development set.

Random Forest averages trees trained on bootstrap samples with randomly selected candidate features. XGBoost builds trees sequentially to improve the current ensemble. Both used training-time weighting where specified in the selected configuration. Model structure, training weights, and tuned settings can all contribute to the observed gap.

{chr(10).join(findings)}

The [XGBoost report](README.md) and {forest_report} document the search decisions, confusion matrices and per-class metrics. Present these as paired development results. The alternative-position diagnostic describes label overlap and the primary listed role defines the scores.
"""
    (xgboost_output / "head_to_head.md").write_text(markdown, encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--forest-results", type=Path,
                        help="Random Forest final_search directory for the paired XGBoost report")
    args = parser.parse_args()
    if args.forest_results and args.model != "xgboost":
        parser.error("--forest-results is only used for the paired XGBoost report")
    folder = PROJECT / "results" / args.model
    output = folder / "final_search"
    report, selected, predictions, plan = verify(args.model, folder, output)
    anchor = best(report["trials"][:plan["archive_size"]])
    initial = best(report["trials"][:5])
    anchor_predictions = pd.read_csv(folder / "extended_search/selected_validation_predictions.csv")
    anchor_counts, anchor_errors, anchor_matches = role_diagnostic(anchor_predictions)
    final_counts, final_errors, final_matches = role_diagnostic(predictions)
    table = pd.DataFrame(selected["pooled_validation"]["per_class"]).T
    previous = pd.DataFrame(anchor["pooled_validation"]["per_class"]).T
    for metric in ("precision", "recall", "f1-score"):
        table[f"{metric}_delta_from_17"] = table[metric] - previous[metric]
    table["support"] = table["support"].astype(int)
    table.to_csv(output / "per_class_metrics.csv", index_label="position", lineterminator="\n")
    final_counts.to_csv(output / "alternative_position_diagnostic.csv",
                        index_label="position", lineterminator="\n")
    DISPLAY.update({trial["configuration"]: trial["description"] for trial in plan["candidates"]})
    plot_comparison(report, initial, output)
    plot_confusion(report, selected, output)
    batch_plot(report, anchor, output)
    write_report(report, selected, plan, output,
                 (anchor_counts.loc["ALL"], anchor_errors, anchor_matches),
                 (final_counts.loc["ALL"], final_errors, final_matches))
    if args.model == "xgboost":
        forest_results = args.forest_results or PROJECT / "results/random_forest/final_search"
        if args.forest_results or forest_results.is_dir():
            compare_methods(forest_results, output)
    print(f"Verified and saved {args.model} final development evidence in {output}")


if __name__ == "__main__":
    main()
