"""Build one comparison from the six committed validation and holdout records."""

from csv import DictWriter
import math
from statistics import mean, stdev

import numpy as np
import pandas as pd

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
PARTNER_RECORDS = {
    "logistic_regression": ("tuning/comparison.json", "tuning/comparison_unweighted.json"),
    "svm": ("tuning/comparison.json",),
    "mlp": ("final_search/comparison.json",),
}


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
    if model in PARTNER_RECORDS:
        records = [(path, read_json(folder / path)) for path in PARTNER_RECORDS[model]]
        trials = []
        for path, record in records:
            candidates = record["trials"] if model == "mlp" else record["results"]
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
        if model == "mlp":
            configuration = selected["configuration"]
            if (not record["complete"] or configuration != record["selected_configuration"]
                    or configuration != metrics["configuration"]
                    or selected["settings"] != metrics["settings"]
                    or selected["settings"] != record["selected_settings"]):
                raise ValueError("MLP test did not use the selected development settings")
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


def method_summary(model, name, expected, data_hash, split_hash):
    folder = PROJECT / "results" / model
    held_out = folder / "held_out"
    metrics = read_json(held_out / "metrics.json")
    matrix = checked_matrix(metrics, expected)
    configuration, count, f1, sd, accuracy, validation_path = selection_revision(model, folder, metrics)
    any_rate = None
    if (held_out / "predictions.csv").exists():
        _, _, predictions, _ = verify_test_record(model, folder, expected, data_hash, split_hash)
        roles, _, _ = diagnostic_rates(predictions, matrix)
        any_rate = float(roles.loc["ALL", "any_listed_position_hit_rate"])
    if model in PARTNER_RECORDS:
        table = pd.DataFrame(metrics["per_class"]).T
        table["support"] = table["support"].astype(int)
        table.to_csv(held_out / "per_class_metrics.csv", index_label="position", lineterminator="\n")
        plot_position_confusion(
            model, metrics, configuration, held_out / "confusion_matrix.png",
            evaluation="held-out test", partition="held-out", model_name=name,
        )
    return {
        "method": name, "selected_configuration": configuration, "configurations": count,
        "validation_macro_f1_mean": f1, "validation_macro_f1_fold_sd": sd,
        "validation_accuracy_mean": accuracy, "test_players": len(expected),
        "test_macro_f1": metrics["macro_f1"], "test_primary_accuracy": metrics["accuracy"],
        "test_any_listed_position_hit_rate": any_rate,
        "test_lw_recall": metrics["per_class"]["LW"]["recall"],
        "test_lw_precision": metrics["per_class"]["LW"]["precision"],
        "test_rw_recall": metrics["per_class"]["RW"]["recall"],
        "test_rw_precision": metrics["per_class"]["RW"]["precision"],
        "validation_record": validation_path,
        "held_out_record": f"results/{model}/held_out/metrics.json",
    }


def main():
    test = load_test()
    expected = pd.DataFrame({"player_id": test.y.index.to_numpy(), "actual_position": test.y.to_numpy()})
    if len(expected) != 2425 or not expected["player_id"].is_unique:
        raise ValueError("Expected 2,425 canonical test players")
    data_hash, split_hash = fingerprint(OUTPUT_FILE), fingerprint(SPLIT_FILE)
    rows = [method_summary(*method, expected, data_hash, split_hash) for method in METHODS]
    output = PROJECT / "reports/progress"
    with (output / "six_method_comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    table, wingers, sources = [], [], []
    for (identifier, name), row in zip(METHODS, rows, strict=True):
        any_rate = row["test_any_listed_position_hit_rate"]
        formatted = "—" if any_rate is None else f"{any_rate:.2%}"
        table.append(
            f"| {name} | {row['configurations']} | {row['validation_macro_f1_mean']:.4f} "
            f"| {row['validation_macro_f1_fold_sd']:.4f} | {row['test_macro_f1']:.4f} "
            f"| {row['test_primary_accuracy']:.2%} | {formatted} |"
        )
        wingers.append(f"| {name} | {row['test_lw_recall']:.1%} | {row['test_lw_precision']:.1%} "
                       f"| {row['test_rw_recall']:.1%} | {row['test_rw_precision']:.1%} |")
        path = f"../../results/{identifier}/held_out"
        sources.append(
            f"- {name} · [Validation record](../../{row['validation_record']}) · "
            f"[Held-out metrics]({path}/metrics.json) · [Per-class scores]({path}/per_class_metrics.csv) · "
            f"[Confusion matrix]({path}/confusion_matrix.png)"
        )
    best_f1 = max(rows, key=lambda row: row["test_macro_f1"])
    best_accuracy = max(rows, key=lambda row: row["test_primary_accuracy"])
    markdown = f"""# Six-method evaluation

The models share **16,161 FC 25 players**, **35 inputs**, **12 primary positions**, the same five development folds and the same holdout of **2,425 players**. The published validation choices were checked against their fold scores and the recorded test metrics against their confusion matrices. The three PRs use the shared data loader and evaluator. The MLP's evaluation sets aside 10% of the development players for early stopping during the final fit. The other five models fit their test-time models on all 13,736 development players.

| Method | Configurations | Mean CV macro-F1 | CV fold SD | Test macro-F1 | Test accuracy | Any listed position hit rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(table)}

**{best_f1['method']}** has the highest test macro-F1 on this split ({best_f1['test_macro_f1']:.4f}). **{best_accuracy['method']}** has the highest test accuracy ({best_accuracy['test_primary_accuracy']:.2%}). The development standard deviation describes variation across the five folds. The test values are single-split scores.

The any listed position hit rate is supplementary. It gives credit when the model's single prediction matches the primary role or any recorded alternative. Random Forest, XGBoost and FT-Transformer retain the player-level predictions needed for this analysis. An em dash indicates that the committed evaluation contains aggregate results without player-level predictions.

## Winger performance

| Method | LW recall | LW precision | RW recall | RW precision |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(wingers)}

The shared holdout contains 51 primary left wingers and 54 primary right wingers. Recall measures the share of actual wingers recovered. Precision measures the share of winger predictions that match the primary role.

## Source records

{chr(10).join(sources)}

The [comparison CSV](six_method_comparison.csv) includes the selected settings and full-precision metrics. Run {chr(96)}python -m models.project_evaluation_report{chr(96)} in the project environment to regenerate this report from the saved records.
"""
    (output / "six_method_evaluation.md").write_text(markdown, encoding="utf-8", newline="\n")
    for row in rows:
        print(f"{row['method']}: CV F1={row['validation_macro_f1_mean']:.4f}, "
              f"test F1={row['test_macro_f1']:.4f}, test accuracy={row['test_primary_accuracy']:.2%}")


if __name__ == "__main__":
    main()
