"""Verify FT-Transformer selection and generate development and holdout evidence."""

import argparse
import csv
from functools import partial
from statistics import mean, median_low, stdev

import pandas as pd

from models.extended_tree_report import plot_position_confusion, plt, role_diagnostic
from models.extended_tree_search import fingerprint, read_json, reference_rows, summarize_predictions, write_json
from models.frozen_tree import save_held_out, score_predictions
from models.ft_transformer.classifier import configure_runtime, fit_classifier, predict_positions
from models.ft_transformer.experiments import MODEL, OUTPUT, ROOT, SEED, search_plan
from models.held_out_tree_report import comparison_row, diagnostic_rates, verify_test_record
from project_data import load_development, load_fold, load_test
from scripts.create_splits import DEVELOPMENT_FOLDS
from scripts.prepare_data import PROJECT


NAME = "FT-Transformer"
PROGRESS = PROJECT / "reports/progress"


def verify_development():
    plan_path = OUTPUT / "search_plan.json"
    plan = read_json(plan_path)
    if plan != search_plan():
        raise ValueError("The frozen FT-Transformer plan differs from the training inputs")
    result_path = OUTPUT / "combined_comparison.json"
    report = read_json(result_path)
    if (report["model"] != MODEL or report["search_plan_sha256"] != fingerprint(plan_path)
            or any(report[key] != plan[key] for key in ("prepared_data_sha256", "shared_split_sha256"))):
        raise ValueError("FT-Transformer search files do not match the frozen plan")
    trials = report["trials"]
    if not trials or not 1 <= len(report["batches"]) <= len(plan["batches"]):
        raise ValueError("Missing or inconsistent search batches")
    winner = max(trials, key=lambda trial: trial["macro_f1_mean"])
    end = 0
    best_by_batch = []
    for record, batch in zip(report["batches"], plan["batches"]):
        entries = trials[end:end + len(batch)]
        if [{key: entry[key] for key in ("configuration", "parameters")} for entry in entries] != batch:
            raise ValueError("Saved configurations do not follow the planned candidate order")
        end += len(batch)
        incumbent = max(trials[:end], key=lambda trial: trial["macro_f1_mean"])
        score = incumbent["macro_f1_mean"]
        gain = score - best_by_batch[-2] if len(best_by_batch) >= 2 else None
        best_by_batch.append(score)
        decision = "continue"
        if end == plan["maximum_trials"]:
            decision = "trial_cap"
        elif end >= plan["minimum_trials"] and gain < plan["minimum_recent_gain"]:
            decision = "below_gain_threshold"
        expected_record = {
            "batch": len(best_by_batch), "new_trials": len(batch), "cumulative_trials": end,
            "batch_best_macro_f1": max(entry["macro_f1_mean"] for entry in entries),
            "best_macro_f1": score, "best_configuration": incumbent["configuration"],
            "last_two_batches_gain": gain, "decision": decision,
        }
        if record != expected_record or (end < len(trials) and decision != "continue"):
            raise ValueError("The recorded search progression fails the stopping-rule check")
    if (end != len(trials) or end < plan["minimum_trials"] or decision == "continue"
            or decision != report["stop_reason"] or report["selected_configuration"] != winner["configuration"]):
        raise ValueError("The FT-Transformer search is incomplete or the selection is inconsistent")
    folds = [(fold, *load_fold(fold)) for fold in range(1, DEVELOPMENT_FOLDS + 1)]
    reference = reference_rows(folds)
    lengths = {fold: len(validation.y) for fold, _, validation in folds}
    for trial in trials:
        fold_metrics = trial["folds"]
        if {row["validation_fold"]: row["validation_players"] for row in fold_metrics} != lengths:
            raise ValueError("Missing or inconsistent validation fold")
        if len(fold_metrics) != DEVELOPMENT_FOLDS:
            raise ValueError("An FT-Transformer trial repeated a validation fold")
        for metric in ("macro_f1", "accuracy"):
            values = [row[metric] for row in fold_metrics]
            if trial[f"{metric}_mean"] != mean(values) or trial[f"{metric}_sample_sd"] != stdev(values):
                raise ValueError("Trial totals differ from the fold metrics")
        if trial["final_epochs"] != median_low(row["best_epoch"] for row in fold_metrics):
            raise ValueError("Final epoch count is inconsistent with the development records")
    predictions = pd.read_csv(OUTPUT / "selected_validation_predictions.csv")
    duration = {row["validation_fold"]: row["fit_seconds"] for row in winner["folds"]}
    checked = summarize_predictions(predictions, reference, duration)
    saved_folds = [{key: value for key, value in row.items() if key != "best_epoch"} for row in winner["folds"]]
    if any((saved_folds if key == "folds" else winner[key]) != value for key, value in checked.items()):
        raise ValueError("Winner predictions do not reproduce the saved development metrics")
    histories = read_json(OUTPUT / "selected_learning_history.json")
    if (len(histories) != DEVELOPMENT_FOLDS
            or [row["fold"] for row in histories] != list(lengths)
            or [row["best_epoch"] for row in histories] != [row["best_epoch"] for row in winner["folds"]]
            or any(len(row["refit_history"]["loss"]) != row["best_epoch"] for row in histories)):
        raise ValueError("Learning histories disagree with the selected fold epochs")
    return report, winner, predictions, histories, plan


def write_position_tables(scores, roles, directory):
    table = pd.DataFrame(scores["per_class"]).T
    table["support"] = table["support"].astype(int)
    table.to_csv(directory / "per_class_metrics.csv", index_label="position", lineterminator="\n")
    roles.to_csv(directory / "alternative_position_diagnostic.csv", index_label="position", lineterminator="\n")


def plot_search(batches):
    counts = [row["cumulative_trials"] for row in batches]
    scores = [row["best_macro_f1"] for row in batches]
    fig, ax = plt.subplots(figsize=(8.4, 4.1), layout="constrained")
    ax.plot(counts, scores, color="#69449B", marker="o", drawstyle="steps-post")
    for count, score in zip(counts, scores, strict=True):
        ax.annotate(f"{score:.4f}", (count, score), xytext=(0, 10),
                    textcoords="offset points", ha="center")
    ax.set_xticks(counts)
    ax.set_ylim(min(scores) - 0.004, max(scores) + 0.006)
    ax.set_title("FT-Transformer: tuning progress", fontweight="bold")
    ax.set_xlabel("Configurations evaluated on all five folds")
    ax.set_ylabel("Best mean validation macro-F1")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUTPUT / "search_progress.png", dpi=160)
    plt.close(fig)


def plot_history(histories):
    fig, ax = plt.subplots(figsize=(8.4, 4.1), layout="constrained")
    for log in histories:
        series = log["inner_history"]["val_loss"]
        epoch = log["best_epoch"]
        line, = ax.plot(range(1, len(series) + 1), series, label=f"Fold {log['fold']}")
        ax.scatter(epoch, series[epoch - 1], color=line.get_color(), zorder=3)
    ax.set_title("FT-Transformer: inner validation loss", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUTPUT / "learning_curves.png", dpi=160)
    plt.close(fig)


def development_report(report, winner, predictions, histories, plan):
    roles, wide_errors, wide_matches = role_diagnostic(predictions)
    write_position_tables(winner["pooled_validation"], roles, OUTPUT)
    plot_position_confusion(MODEL, winner["pooled_validation"], winner["configuration"],
                            OUTPUT / "validation_confusion_matrix.png", evaluation="validation",
                            partition="development", model_name=NAME)
    plot_search(report["batches"])
    plot_history(histories)
    initial = report["trials"][0]
    last = report["batches"][-1]
    if report["stop_reason"] == "below_gain_threshold":
        stop = (f"The gain over the last two batches was {last['last_two_batches_gain']:+.6f}, "
                f"below {plan['minimum_recent_gain']:.3f}, so the search stopped.")
    else:
        stop = (f"The search reached its predeclared {plan['maximum_trials']}-configuration cap. "
                f"The gain over the last two batches was {last['last_two_batches_gain']:+.6f}, "
                f"with {plan['minimum_recent_gain']:.3f} as the stopping threshold.")
    config_table = "\n".join(f"| {name} | {value} |" for name, value in winner["parameters"].items())
    fold_epochs = ", ".join(str(row["best_epoch"]) for row in winner["folds"])
    class_metrics = winner["pooled_validation"]["per_class"]
    code = chr(96)
    markdown = f"""# FT-Transformer development results

The model converts each of the 34 numerical features to a learned token and embeds preferred foot as a categorical token. Self-attention operates inside each player row. A learned classification token passes to a 12-position prediction head. The compact architecture follows the tabular FT-Transformer design. [Gorishniy et al., NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/file/9d86d83f925f2149e9edb0ac3b49229c-Paper.pdf)

## Training and model selection

We used the same 35 inputs, 12 primary labels and five stratified development folds as the tree models. Inside each outer training set, a stratified {plan['inner_validation_fraction']:.0%} subset determined the epoch count using validation cross-entropy. We then initialized a fresh model, fitted preprocessing on the full outer training set, and trained it for the selected number of epochs. The shared outer validation players supplied the score. Any class weights were computed from the rows used to fit that model.

We froze the candidate order before the search and evaluated **{len(report['trials'])} configurations** across all five folds. That means **{5 * len(report['trials'])} scored fold refits**, each preceded by its inner training run. We used mean outer validation macro-F1 for selection and checked gains after batches of four. {stop} [Search plan](search_plan.json) · [All trials](comparison.csv) · [Batch decisions](batch_progress.csv) · [Search curve](search_progress.png)

| Configuration | Mean validation macro-F1 | Fold SD | Mean accuracy |
| --- | ---: | ---: | ---: |
| Baseline | {initial['macro_f1_mean']:.4f} | {initial['macro_f1_sample_sd']:.4f} | {initial['accuracy_mean']:.2%} |
| **{winner['configuration']}** | **{winner['macro_f1_mean']:.4f}** | **{winner['macro_f1_sample_sd']:.4f}** | **{winner['accuracy_mean']:.2%}** |

| Selected parameter | Value |
| --- | --- |
{config_table}

The selected epoch counts were **{fold_epochs}** across folds 1 through 5. We fixed **{winner['final_epochs']} epochs** for the full-development refit, using their median. The dots on the learning curves mark the minimum recorded inner loss. [Learning curves](learning_curves.png) · [Recorded histories](selected_learning_history.json)

## Position-level evidence

Left- and right-winger recall were **{class_metrics['LW']['recall']:.1%}** and **{class_metrics['RW']['recall']:.1%}** on the pooled validation predictions. The model predicted {wide_errors:,} actual wingers as wide midfielders, including {wide_matches:,} whose predicted role was listed as an alternative. [Confusion matrix](validation_confusion_matrix.png) · [Per-class scores](per_class_metrics.csv) · [Alternative-position counts](alternative_position_diagnostic.csv)

## Reproduce

Install {code}requirements-ft-transformer.txt{code} in the project's Python 3.12 environment. Prepare the shared dataset using the project README.

{code * 3}powershell
.\\.venv\\Scripts\\python.exe -m models.ft_transformer.experiments search
.\\.venv\\Scripts\\python.exe -m models.ft_transformer.report development
{code * 3}

The search can resume from completed development folds in its local cache. The [experiment record](combined_comparison.json) and [selected validation predictions](selected_validation_predictions.csv) contain the full selection evidence.
"""
    (OUTPUT / "README.md").write_text(markdown, encoding="utf-8", newline="\n")


def fit_held_out(winner, plan):
    destination = ROOT / "held_out"
    if destination.exists():
        raise FileExistsError(f"Held-out results already exist: {destination}")
    configure_runtime()
    development = load_development()
    if len(development.y) != 13736:
        raise ValueError("Expected the shared development data")
    model, preprocessor, _, seconds = fit_classifier(
        development, winner["parameters"], winner["final_epochs"], SEED + 200,
    )
    test = load_test()
    if len(test.y) != 2425 or len(test.y.index.intersection(development.y.index)):
        raise ValueError("Expected the disjoint canonical holdout")
    scores, predictions = score_predictions(test, partial(predict_positions, model, preprocessor))
    save_held_out(destination, {
        "model": MODEL, "evaluation": "shared_held_out_test",
        "selection_record_sha256": fingerprint(OUTPUT / "combined_comparison.json"),
        "prepared_data_sha256": plan["prepared_data_sha256"],
        "shared_split_sha256": plan["shared_split_sha256"],
        "configuration": winner["configuration"],
        "parameters": winner["parameters"],
        "training_sample_weights": winner["training_sample_weights"],
        "epochs": winner["final_epochs"], "seed": SEED + 200,
        "trainable_parameters": model.count_params(),
        "development_players": len(development.y), "test_players": len(test.y),
        "fit_seconds": seconds, **scores,
    }, predictions)
    print(f"Saved frozen FT-Transformer held-out predictions from {len(test.y):,} players.", flush=True)


def held_out_report(plan):
    destination = ROOT / "held_out"
    test = load_test()
    expected = pd.DataFrame({"player_id": test.y.index.to_numpy(), "actual_position": test.y.to_numpy()})
    chosen, scores, predictions, matrix = verify_test_record(
        MODEL, ROOT, expected, plan["prepared_data_sha256"], plan["shared_split_sha256"],
    )
    metrics = read_json(destination / "metrics.json")
    if metrics["epochs"] != chosen["final_epochs"] or metrics["seed"] != SEED + 200:
        raise ValueError("The held-out run disagrees with the frozen epoch or seed")
    roles, wide_errors, wide_matches = diagnostic_rates(predictions, matrix)
    write_position_tables(scores, roles, destination)
    plot_position_confusion(MODEL, scores, chosen["configuration"], destination / "confusion_matrix.png",
                            evaluation="held-out test", partition="held-out", model_name=NAME)
    row = comparison_row(MODEL, chosen, scores, roles.loc["ALL"], model_name=NAME)
    with (PROGRESS / "held_out_comparison.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(row):
            raise ValueError("The three methods must share the test comparison schema")
        tree_rows = list(reader)
    with (PROGRESS / "three_method_comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row), lineterminator="\n")
        writer.writeheader()
        writer.writerows([*tree_rows, row])
    markdown = f"""# FT-Transformer on the shared FC 25 holdout

We trained the frozen configuration **{chosen['configuration']}** on all **13,736 development players** for **{metrics['epochs']} epochs**. The compact neural network had **{metrics['trainable_parameters']:,} trainable parameters**. The model predicted the same **2,425 test players** as Random Forest and XGBoost. Development data determined the settings and epoch count.

| Test metric | Result |
| --- | ---: |
| Primary-position macro-F1 | {scores['macro_f1']:.4f} |
| Primary-position accuracy | {scores['accuracy']:.2%} |
| Any listed position hit rate | {row['test_any_listed_position_hit_rate']:.2%} |
| Primary errors matching an alternative | {row['test_primary_errors_matching_alternative']:,}/{row['test_primary_errors']:,} |

The supplementary rate counts the existing single prediction as a hit when it is the recorded primary role or any listed alternative. The primary-position scores use the recorded primary label. Left- and right-winger recall were **{scores['per_class']['LW']['recall']:.1%}** and **{scores['per_class']['RW']['recall']:.1%}**. The model predicted {wide_errors:,} wingers as wide midfielders, including {wide_matches:,} whose predicted role was listed as an alternative.

[Metrics and data fingerprints](metrics.json) · [Predictions](predictions.csv) · [Per-position scores](per_class_metrics.csv) · [Confusion matrix](confusion_matrix.png) · [Alternative-position counts](alternative_position_diagnostic.csv) · [Three-method comparison](../../../reports/progress/three_method_comparison.csv)

Regenerate the report from the saved predictions with {chr(96)}python -m models.ft_transformer.report held-out-report{chr(96)}.
"""
    (destination / "README.md").write_text(markdown, encoding="utf-8", newline="\n")
    print(f"FT-Transformer holdout: F1={scores['macro_f1']:.4f}, accuracy={scores['accuracy']:.2%}, "
          f"any listed={row['test_any_listed_position_hit_rate']:.2%}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("development", "held-out", "held-out-report"))
    args = parser.parse_args()
    report, winner, predictions, histories, plan = verify_development()
    if args.stage == "development":
        development_report(report, winner, predictions, histories, plan)
    else:
        if args.stage == "held-out":
            fit_held_out(winner, plan)
        held_out_report(plan)


if __name__ == "__main__":
    main()
