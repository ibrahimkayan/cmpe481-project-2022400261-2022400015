"""Build a comparison from saved development and holdout records."""

import argparse
from csv import DictWriter
import math
from statistics import mean, stdev

import numpy as np
import pandas as pd

from evaluation import evaluate_predictions
from models.extended_tree_report import plot_position_confusion
from models.extended_tree_search import fingerprint, read_json
from models.held_out_tree_report import diagnostic_rates, verify_test_record
from project_data import POSITION_LABELS, load_test
from scripts.create_splits import SPLIT_FILE
from scripts.prepare_data import OUTPUT_FILE, PROJECT


METHODS = (
    ("random_forest", "Random Forest"), ("xgboost", "XGBoost"),
    ("ft_transformer", "FT-Transformer"), ("logistic_regression", "Logistic Regression"),
    ("svm", "RBF SVM"), ("mlp", "MLP"),
)
REPLAY_MODELS = {
    "logistic_regression": ("tuning/comparison.json", "tuning/comparison_unweighted.json"),
    "svm": ("tuning/comparison.json",),
    "mlp": ("final_search/comparison.json",),
}
SEARCH_RECORDS = {**REPLAY_MODELS, "resnet": ("final_search/comparison.json",)}
NEURAL_SEARCH_MODELS = {"mlp", "resnet"}


def checked_matrix(metrics, expected):
    matrix = np.asarray(metrics["confusion_matrix"])
    labels = list(POSITION_LABELS)
    support = expected["actual_position"].value_counts().reindex(labels).to_numpy()
    if (metrics["labels"] != labels or matrix.shape != (len(labels), len(labels))
            or not np.issubdtype(matrix.dtype, np.integer) or (matrix < 0).any()
            or not np.array_equal(matrix.sum(axis=1), support)):
        raise ValueError("Recorded confusion matrix does not match shared test class support")
    correct, assigned = matrix.diagonal(), matrix.sum(axis=0)
    precision = np.divide(correct, assigned, out=np.zeros(len(labels)), where=assigned > 0)
    recall = correct / support
    f1 = 2 * correct / (assigned + support)
    for key, value in (("accuracy", correct.sum() / support.sum()), ("macro_f1", f1.mean())):
        if not math.isclose(metrics[key], value, rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Recorded test {key} is inconsistent with the confusion matrix")
    for index, label in enumerate(labels):
        values = {"precision": precision[index], "recall": recall[index],
                  "f1-score": f1[index], "support": support[index]}
        if any(not math.isclose(metrics["per_class"][label][key], value, rel_tol=0, abs_tol=1e-12)
               for key, value in values.items()):
            raise ValueError(f"Recorded per-class scores fail the count check for {label}")
    return matrix


def selection_revision(model, folder, metrics):
    if model in SEARCH_RECORDS:
        records = [(path, read_json(folder / path)) for path in SEARCH_RECORDS[model]]
        trials = []
        for path, record in records:
            candidates = record["trials"] if model in NEURAL_SEARCH_MODELS else record["results"]
            if model == "resnet":
                planned = read_json(folder / "final_search/search_plan.json")["candidates"]
                if len(candidates) > len(planned) or any(
                    any(candidate[key] != value for key, value in specification.items())
                    for candidate, specification in zip(candidates, planned)
                ):
                    raise ValueError("ResNet trial records differ from the frozen search plan")
            for candidate in candidates:
                folds = candidate["folds"]
                if [entry["fold"] for entry in folds] != list(range(1, 6)):
                    raise ValueError(f"{model} validation record lacks the five ordered folds")
                for key in ("macro_f1", "accuracy"):
                    values = [entry[key] for entry in folds]
                    if (not math.isclose(mean(values), candidate[key]["mean"], abs_tol=1e-12) or
                            not math.isclose(stdev(values), candidate[key]["std"], abs_tol=1e-12)):
                        raise ValueError(f"{model} recorded validation summaries fail the fold check")
                trials.append((candidate, record, path))
        selected, record, path = max(trials, key=lambda entry: entry[0]["macro_f1"]["mean"])
        if model in NEURAL_SEARCH_MODELS:
            configuration = selected["configuration"]
            if (not record["complete"] or configuration != record["selected_configuration"]
                    or configuration != metrics["configuration"]
                    or selected["settings"] != metrics["settings"]
                    or selected["settings"] != record["selected_settings"]):
                raise ValueError(f"{model} test did not use the selected development settings")
        else:
            if selected["C"] != record["best_C"] or metrics["C"] != selected["C"]:
                raise ValueError(f"{model} test did not use the selected regularization")
            configuration = f"C={selected['C']:g}"
            if model == "svm":
                if selected["gamma"] != record["best_gamma"] or metrics["gamma"] != selected["gamma"]:
                    raise ValueError("SVM test did not use the selected gamma")
                configuration += f", gamma={selected['gamma']:g}, balanced"
            else:
                if record["class_weight"] != metrics["class_weight"]:
                    raise ValueError("Logistic regression test did not use the selected weighting")
                configuration += f", {metrics['class_weight']}"
        return (configuration, len(trials), selected["macro_f1"]["mean"], selected["macro_f1"]["std"],
                selected["accuracy"]["mean"], f"results/{model}/{path}")

    path = "final_search/combined_comparison.json"
    record = read_json(folder / path)
    selected = max(record["trials"], key=lambda entry: entry["macro_f1_mean"])
    if record["selected_configuration"] != selected["configuration"]:
        raise ValueError(f"{model} selection does not match its best development result")
    for trial in record["trials"]:
        if [entry["validation_fold"] for entry in trial["folds"]] != list(range(1, 6)):
            raise ValueError(f"{model} validation record lacks the five ordered folds")
        for key in ("macro_f1", "accuracy"):
            values = [entry[key] for entry in trial["folds"]]
            if mean(values) != trial[f"{key}_mean"] or stdev(values) != trial[f"{key}_sample_sd"]:
                raise ValueError(f"{model} recorded validation summaries fail the fold check")
    return (selected["configuration"], len(record["trials"]), selected["macro_f1_mean"],
            selected["macro_f1_sample_sd"], selected["accuracy_mean"], f"results/{model}/{path}")


def read_evaluation(model, folder, original_path, expected, data_hash, split_hash, configuration, validation_path):
    held_out = original_path.parent
    if model not in SEARCH_RECORDS:
        _, metrics, predictions, matrix = verify_test_record(model, folder, expected, data_hash, split_hash)
        return held_out, metrics, predictions, matrix

    fingerprints = {
        "configuration": configuration,
        "prepared_data_sha256": data_hash,
        "shared_split_sha256": split_hash,
        "test_players": len(expected),
    }
    selection_hash = fingerprint(PROJECT / validation_path)
    if model == "resnet":
        directory = held_out
        fingerprints.update({
            "model": "Keras tabular ResNet",
            "evaluation": "shared_held_out_test",
            "selection_record_sha256": selection_hash,
            "development_players": 13736,
        })
    else:
        directory = held_out / "replay"
        fingerprints.update({
            "model": model,
            "evaluation": "shared_held_out_replay",
            "published_metrics_sha256": fingerprint(original_path),
            "validation_record_sha256": selection_hash,
        })
    metrics = read_json(directory / "metrics.json")
    if any(metrics[key] != value for key, value in fingerprints.items()):
        raise ValueError(f"{model} held-out provenance is inconsistent")
    predictions = pd.read_csv(directory / "predictions.csv")
    if (list(predictions) != ["player_id", "actual_position", "predicted_position"]
            or not predictions[["player_id", "actual_position"]].equals(expected)):
        raise ValueError(f"{model} predictions do not match the canonical test assignments")
    scores = evaluate_predictions(predictions["actual_position"], predictions["predicted_position"])
    if any(metrics[key] != value for key, value in scores.items()):
        raise ValueError(f"{model} held-out metrics disagree with saved predictions")
    return directory, metrics, predictions, checked_matrix(metrics, expected)


def method_summary(model, name, expected, data_hash, split_hash, *, refresh_replay_artifacts=True):
    folder = PROJECT / "results" / model
    original_path = folder / "held_out/metrics.json"
    original = read_json(original_path)
    checked_matrix(original, expected)
    configuration, count, f1, sd, accuracy, validation_path = selection_revision(model, folder, original)
    directory, metrics, predictions, matrix = read_evaluation(
        model, folder, original_path, expected, data_hash, split_hash, configuration, validation_path
    )

    archived = read_json(PROJECT / validation_path)
    if model in REPLAY_MODELS and model not in NEURAL_SEARCH_MODELS:
        first = archived["results"][0]
    else:
        first = archived["trials"][0]
    starting_f1 = first["macro_f1"]["mean"] if model in SEARCH_RECORDS else first["macro_f1_mean"]
    roles, wide_errors, wide_matches = diagnostic_rates(predictions, matrix)
    if directory.name == "replay" and refresh_replay_artifacts:
        table = pd.DataFrame(metrics["per_class"]).T
        table["support"] = table["support"].astype(int)
        table.to_csv(directory / "per_class_metrics.csv", index_label="position", lineterminator="\n")
        roles.to_csv(directory / "alternative_position_diagnostic.csv", index_label="position", lineterminator="\n")
        plot_position_confusion(
            model, metrics, configuration, directory / "confusion_matrix.png",
            evaluation="held-out replay", partition="held-out", model_name=name,
        )
    shared = directory.relative_to(PROJECT).as_posix()
    return {
        "method": name, "selected_configuration": configuration, "configurations": count,
        "first_trial_cv_macro_f1": starting_f1, "selected_cv_macro_f1_gain": f1 - starting_f1,
        "validation_macro_f1_mean": f1, "validation_macro_f1_fold_sd": sd,
        "validation_accuracy_mean": accuracy, "test_players": len(expected),
        "test_macro_f1": metrics["macro_f1"], "test_primary_accuracy": metrics["accuracy"],
        "test_any_listed_position_hit_rate": float(roles.loc["ALL", "any_listed_position_hit_rate"]),
        "test_exact_primary_correct": int(roles.loc["ALL", "exact_primary"]),
        "test_primary_errors": int(roles.loc["ALL", "errors"]),
        "test_primary_errors_matching_alternative": int(roles.loc["ALL", "primary_errors_matching_alternative"]),
        "test_lw_recall": metrics["per_class"]["LW"]["recall"],
        "test_lw_precision": metrics["per_class"]["LW"]["precision"],
        "test_rw_recall": metrics["per_class"]["RW"]["recall"],
        "test_rw_precision": metrics["per_class"]["RW"]["precision"],
        "test_wingers_predicted_lm_or_rm": wide_errors,
        "test_winger_to_midfield_alternative_matches": wide_matches,
        "published_test_macro_f1": original["macro_f1"],
        "published_test_accuracy": original["accuracy"],
        "published_best_epoch": original.get("best_epoch"),
        "replay_best_epoch": metrics.get("best_epoch") if directory.name == "replay" else None,
        "test_run": "frozen replay" if directory.name == "replay" else "original saved run",
        "validation_record": validation_path,
        "held_out_record": f"{shared}/metrics.json",
        "prediction_record": f"{shared}/predictions.csv",
        "published_held_out_record": original_path.relative_to(PROJECT).as_posix(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="include the ResNet and write reports/final")
    final = parser.parse_args().final
    test = load_test()
    expected = pd.DataFrame({"player_id": test.y.index.to_numpy(), "actual_position": test.y.to_numpy()})
    if len(expected) != 2425 or not expected["player_id"].is_unique:
        raise ValueError("Expected 2,425 canonical test players")
    data_hash, split_hash = fingerprint(OUTPUT_FILE), fingerprint(SPLIT_FILE)
    methods = (*METHODS, ("resnet", "Tabular ResNet")) if final else METHODS
    rows = [
        method_summary(*method, expected, data_hash, split_hash, refresh_replay_artifacts=not final)
        for method in methods
    ]
    output = PROJECT / "reports" / ("final" if final else "progress")
    output.mkdir(parents=True, exist_ok=True)
    prefix = "seven_method" if final else "six_method"
    with (output / f"{prefix}_comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    table, tuning, wingers, alternatives, archive, sources = [], [], [], [], [], []
    for row in rows:
        name = row["method"]
        table.append(
            f"| {name} | {row['validation_macro_f1_mean']:.4f} | {row['validation_macro_f1_fold_sd']:.4f} "
            f"| {row['test_macro_f1']:.4f} | {row['test_primary_accuracy']:.2%} "
            f"| {row['test_any_listed_position_hit_rate']:.2%} |"
        )
        tuning.append(
            f"| {name} | {row['configurations']} | {row['first_trial_cv_macro_f1']:.4f} "
            f"| {row['validation_macro_f1_mean']:.4f} | {row['selected_cv_macro_f1_gain']:+.4f} "
            f"| {row['selected_configuration']} |"
        )
        wingers.append(f"| {name} | {row['test_lw_recall']:.1%} | {row['test_lw_precision']:.1%} "
                       f"| {row['test_rw_recall']:.1%} | {row['test_rw_precision']:.1%} |")
        errors = row["test_primary_errors"]
        matches = row["test_primary_errors_matching_alternative"]
        share = f"{matches / errors:.1%}" if errors else "n/a"
        alternatives.append(f"| {name} | {errors:,} | {matches:,} | {share} |")
        archive.append(
            f"| {name} | {row['published_test_macro_f1']:.4f} | {row['published_test_accuracy']:.2%} "
            f"| {row['test_run']} | {row['test_macro_f1']:.4f} | {row['test_primary_accuracy']:.2%} |"
        )
        path = "../../" + row["held_out_record"].rsplit("/", 1)[0]
        sources.append(
            f"- {name} · [Validation record](../../{row['validation_record']}) · "
            f"[Test metrics]({path}/metrics.json) · [Predictions]({path}/predictions.csv) · "
            f"[Per-class scores]({path}/per_class_metrics.csv) · [Confusion matrix]({path}/confusion_matrix.png) · "
            f"[Alternative positions]({path}/alternative_position_diagnostic.csv) · "
            f"[Original published scores](../../{row['published_held_out_record']})"
        )
    best_f1 = max(rows, key=lambda row: row["test_macro_f1"])
    best_accuracy = max(rows, key=lambda row: row["test_primary_accuracy"])
    if best_f1["method"] == best_accuracy["method"]:
        leaders = (f"**{best_f1['method']}** led test macro-F1 at **{best_f1['test_macro_f1']:.4f}** "
                   f"and primary accuracy at **{best_accuracy['test_primary_accuracy']:.2%}**.")
    else:
        leaders = (f"**{best_f1['method']}** led test macro-F1 at **{best_f1['test_macro_f1']:.4f}**. "
                   f"**{best_accuracy['method']}** led primary accuracy at **{best_accuracy['test_primary_accuracy']:.2%}**.")
    published_best = max(rows, key=lambda row: row["published_test_macro_f1"])
    mlp = next(row for row in rows if row["method"] == "MLP")
    count_word = "seven" if final else "six"
    early_stopping = (
        "The MLP and Tabular ResNet each use 1,374 development players to choose when to stop training "
        "and fit their weights on the remaining 12,362."
        if final else
        "The MLP uses 1,374 development players to choose when to stop training and fits its weights on the remaining 12,362."
    )
    chronology = (
        "\n\nTabular ResNet was added after the first six test results were known. Its configuration "
        "was selected on the development folds. The shared test set was then scored with the selected configuration."
        if final else ""
    )
    command_flag = " --final" if final else ""
    regeneration = "the final tables" if final else "both tables and the replay figures"
    markdown = f"""# {count_word.title()}-method evaluation

All {count_word} methods use the same 35 input features, 12 primary labels, five development folds and **2,425 test players**. Each test row below pairs primary-position scores and any-listed-position scores from the same saved predictions. {early_stopping} The other five test-time fits use all 13,736 development players.

| Method | Mean CV macro-F1 | CV fold SD | Test macro-F1 | Primary test accuracy | Any-listed-position hit rate |
| --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(table)}

In the prediction-backed comparison, {leaders} The CV standard deviation describes variation across the five development folds. The test values come from a single split.{chronology}

The any-listed-position hit rate is supplementary. It counts the same single prediction as a hit when it matches the primary role or any recorded alternative. Primary-position metrics use the recorded primary label.

| Method | Primary-position errors | Errors matching an alternative | Share of primary errors |
| --- | ---: | ---: | ---: |
{chr(10).join(alternatives)}

## Tuning

| Method | Configurations | First tried CV macro-F1 | Selected CV macro-F1 | Gain | Selected configuration |
| --- | ---: | ---: | ---: | ---: | --- |
{chr(10).join(tuning)}

The first tried configuration is the first stored trial in the selected method's search record. Starting settings and search budgets vary by method.

## Winger performance

| Method | LW recall | LW precision | RW recall | RW precision |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(wingers)}

The holdout contains 51 primary left wingers and 54 primary right wingers. Recall measures the share of actual wingers recovered. Precision measures the share of predicted wingers that match the recorded primary role.

## Original published results and replay provenance

The original logistic regression, RBF SVM and MLP reports contained aggregate test metrics and confusion matrices. We replayed their frozen configurations on the same test split to record the player-level predictions needed for the supplementary analysis. The original result files and figures remain in each method's held-out directory. The table below distinguishes each run explicitly.

| Method | Original test macro-F1 | Original test accuracy | Prediction-backed source | Paired test macro-F1 | Paired test accuracy |
| --- | ---: | ---: | --- | ---: | ---: |
{chr(10).join(archive)}

**{published_best['method']}** led macro-F1 in the original published results at **{published_best['published_test_macro_f1']:.4f}**. The MLP restored epoch **{mlp['published_best_epoch']}** in that run and **{mlp['replay_best_epoch']}** in the replay, so its scores are listed under their respective runs. Every replay used the settings chosen in development before accessing the holdout.

## Source records

{chr(10).join(sources)}

The [comparison CSV]({prefix}_comparison.csv) includes exact scores, counts, settings and source paths. Use {chr(96)}python -m models.project_evaluation_report{command_flag}{chr(96)} to regenerate {regeneration} from the saved predictions.
"""
    (output / f"{prefix}_evaluation.md").write_text(markdown, encoding="utf-8", newline="\n")
    for row in rows:
        print(f"{row['method']}: test F1={row['test_macro_f1']:.4f}, "
              f"accuracy={row['test_primary_accuracy']:.2%}, "
              f"any listed={row['test_any_listed_position_hit_rate']:.2%}")


if __name__ == "__main__":
    main()
