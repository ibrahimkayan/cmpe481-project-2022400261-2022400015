"""Verify saved tree holdout predictions and build the comparison without refitting."""

import math

import numpy as np
import pandas as pd

from evaluation import evaluate_predictions
from models.batched_tree_search import best
from models.extended_tree_report import NAMES, plot_position_confusion, role_diagnostic
from models.extended_tree_search import fingerprint, read_json
from project_data import POSITION_LABELS, load_test
from scripts.create_splits import SPLIT_FILE
from scripts.prepare_data import OUTPUT_FILE, PROJECT


def verify_test_record(model, folder, expected_rows, data_hash, split_hash):
    selection_path = folder / "final_search/combined_comparison.json"
    selection = read_json(selection_path)
    chosen = best(selection["trials"])
    output = folder / "held_out"
    metrics = read_json(output / "metrics.json")
    expected_metadata = {
        "model": model,
        "evaluation": "shared_held_out_test",
        "selection_record_sha256": fingerprint(selection_path),
        "prepared_data_sha256": data_hash,
        "shared_split_sha256": split_hash,
        "configuration": chosen["configuration"],
        "parameters": chosen["parameters"],
        "training_sample_weights": chosen["training_sample_weights"],
        "development_players": 13736,
        "test_players": len(expected_rows),
    }
    if (selection["model"] != model or chosen["configuration"] != selection["selected_configuration"]
            or selection["prepared_data_sha256"] != data_hash
            or selection["shared_split_sha256"] != split_hash
            or any(metrics[key] != value for key, value in expected_metadata.items())):
        raise ValueError(f"{model} test metadata differs from the frozen selection")

    predictions = pd.read_csv(output / "predictions.csv")
    if (list(predictions.columns) != ["player_id", "actual_position", "predicted_position"]
            or not predictions["player_id"].is_unique
            or not predictions[["player_id", "actual_position"]].equals(expected_rows)):
        raise ValueError(f"{model} predictions do not match the canonical held-out IDs and positions")

    scores = evaluate_predictions(predictions["actual_position"], predictions["predicted_position"])
    if any(metrics[key] != value for key, value in scores.items()):
        raise ValueError(f"{model} stored scores disagree with the saved predictions")

    counts = pd.crosstab(predictions["actual_position"], predictions["predicted_position"]).reindex(
        index=POSITION_LABELS, columns=POSITION_LABELS, fill_value=0
    ).to_numpy()
    correct = counts.diagonal()
    support = [scores["per_class"][role]["support"] for role in POSITION_LABELS]
    if (counts.tolist() != scores["confusion_matrix"] or counts.sum() != len(expected_rows)
            or counts.sum(axis=1).tolist() != support):
        raise ValueError(f"{model} confusion matrix or class support fails the count check")
    primary_f1 = np.mean(2 * correct / (counts.sum(axis=1) + counts.sum(axis=0)))
    if (not math.isclose(primary_f1, scores["macro_f1"], rel_tol=0, abs_tol=1e-12)
            or correct.sum() / counts.sum() != scores["accuracy"]):
        raise ValueError(f"{model} macro-F1 or accuracy fails the independent count check")
    return chosen, scores, predictions, counts


def diagnostic_rates(predictions, matrix):
    roles, wide_errors, wide_matches = role_diagnostic(predictions)
    roles["primary_errors_matching_alternative"] = roles["exact_or_listed_role"] - roles["exact_primary"]
    roles["primary_position_accuracy"] = roles["exact_primary"] / roles["support"]
    roles["any_listed_position_hit_rate"] = roles["exact_or_listed_role"] / roles["support"]
    roles["primary_error_alternative_match_rate"] = (
        roles["primary_errors_matching_alternative"] / roles["errors"].where(roles["errors"].gt(0))
    )
    expected_primary = dict(zip(POSITION_LABELS, matrix.diagonal(), strict=True))
    if (roles.loc[list(POSITION_LABELS), "exact_primary"].to_dict() != expected_primary
            or int(roles.loc["ALL", "support"]) != len(predictions)
            or not roles["exact_or_listed_role"].between(roles["exact_primary"], roles["support"]).all()):
        raise ValueError("Listed-position counts do not agree with exact primary counts")
    return roles, wide_errors, wide_matches


def write_model_results(model, selected, scores, roles, output):
    per_class = pd.DataFrame(scores["per_class"]).T
    per_class["support"] = per_class["support"].astype(int)
    per_class.to_csv(output / "per_class_metrics.csv", index_label="position", lineterminator="\n")
    roles.to_csv(output / "alternative_position_diagnostic.csv", index_label="position", lineterminator="\n")
    configuration = selected.get("description", selected["configuration"])
    plot_position_confusion(
        model, scores, configuration, output / "confusion_matrix.png",
        evaluation="held-out test", partition="held-out",
    )


def comparison_row(model, chosen, scores, total, *, model_name=None):
    return {
        "method": NAMES[model] if model_name is None else model_name,
        "selected_configuration": chosen["configuration"],
        "development_players": 13736,
        "test_players": int(total["support"]),
        "validation_macro_f1_mean": chosen["macro_f1_mean"],
        "validation_macro_f1_fold_sd": chosen["macro_f1_sample_sd"],
        "test_macro_f1": scores["macro_f1"],
        "validation_accuracy_mean": chosen["accuracy_mean"],
        "validation_accuracy_fold_sd": chosen["accuracy_sample_sd"],
        "test_primary_accuracy": scores["accuracy"],
        "test_exact_primary_correct": int(total["exact_primary"]),
        "test_any_listed_position_hits": int(total["exact_or_listed_role"]),
        "test_any_listed_position_hit_rate": total["any_listed_position_hit_rate"],
        "test_primary_errors": int(total["errors"]),
        "test_primary_errors_matching_alternative": int(total["primary_errors_matching_alternative"]),
        "test_primary_error_alternative_match_rate": total["primary_error_alternative_match_rate"],
    }


def write_comparison(rows, diagnostics, output):
    pd.DataFrame(rows).to_csv(output / "held_out_comparison.csv", index=False, lineterminator="\n")
    headline, supplementary, wingers, findings = [], [], [], []
    for row, (roles, wide_errors, wide_matches) in zip(rows, diagnostics, strict=True):
        name = row["method"]
        headline.append(
            f"| {name} | {row['validation_macro_f1_mean']:.4f} | {row['validation_macro_f1_fold_sd']:.4f} "
            f"| {row['test_macro_f1']:.4f} | {row['validation_accuracy_mean']:.2%} "
            f"| {row['test_primary_accuracy']:.2%} | {row['test_exact_primary_correct']:,} |"
        )
        supplementary.append(
            f"| {name} | {row['test_primary_accuracy']:.2%} | {row['test_any_listed_position_hit_rate']:.2%} "
            f"| {row['test_any_listed_position_hits']:,}/{row['test_players']:,} "
            f"| {row['test_primary_errors_matching_alternative']:,}/{row['test_primary_errors']:,} "
            f"({row['test_primary_error_alternative_match_rate']:.1%}) |"
        )
        for label in ("LW", "RW"):
            role = roles.loc[label]
            wingers.append(
                f"| {name} | {label} | {int(role['support'])} "
                f"| {int(role['exact_primary'])} ({role['primary_position_accuracy']:.1%}) "
                f"| {int(role['primary_errors_matching_alternative'])} "
                f"| {int(role['exact_or_listed_role'])} ({role['any_listed_position_hit_rate']:.1%}) |"
            )
        findings.append(
            f"- {name} predicted {wide_errors:,} true wingers as LM or RM. "
            f"The predicted wide-midfield role was a recorded alternative in {wide_matches:,} of those cases."
        )
    gap = rows[1]["test_macro_f1"] - rows[0]["test_macro_f1"]
    markdown = f"""# Tree models on the shared FC 25 holdout

The [six-method evaluation](six_method_evaluation.md) is the project-wide comparison.

We selected each configuration using the five development folds, then refit it once on all **13,736 development players**. Both frozen models predicted the same **2,425 held-out players**. The models used the same 35 inputs and 12 primary labels. We computed the scores from their saved predictions after joining the recorded labels. The test was run for these two frozen methods before the later methods. Later architecture and tuning decisions use development data.

## Primary-position performance

| Method | CV macro-F1 mean | CV fold SD | Test macro-F1 | CV accuracy mean | Test accuracy | Test exact correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(headline)}

XGBoost minus Random Forest was **{gap:+.4f} macro-F1** on this test split. Macro-F1 gives equal weight to each primary class. CV columns summarize five development folds. Test columns summarize one shared held-out split.

## Supplementary any listed position analysis

Each model still makes one prediction per player. We count a hit if that prediction matches the primary position or any recorded alternative. The hit rate uses all 2,425 test players. The alternative-match rate among primary errors uses only the players whose primary position was predicted incorrectly. Both use the same saved predictions, and the official macro-F1 and accuracy use the primary position.

| Method | Primary accuracy | Any listed position hit rate | Any listed hits | Primary errors matching an alternative |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(supplementary)}

| Method | Primary position | Test players | Exact primary hits (recall) | Primary errors matching an alternative | Any listed hits (rate) |
| --- | --- | ---: | ---: | ---: | ---: |
{chr(10).join(wingers)}

{chr(10).join(findings)}

These counts show where the recorded positions overlap. Players with more listed positions have more ways to register a hit. The analysis measures how the existing single predictions agree with a broader label set.

## Evidence and reproduction

- [Comparison CSV](held_out_comparison.csv)
- Random Forest [test metrics](../../results/random_forest/held_out/metrics.json), [predictions](../../results/random_forest/held_out/predictions.csv), [per-position scores](../../results/random_forest/held_out/per_class_metrics.csv), [confusion matrix](../../results/random_forest/held_out/confusion_matrix.png), and [listed-position counts](../../results/random_forest/held_out/alternative_position_diagnostic.csv)
- XGBoost [test metrics](../../results/xgboost/held_out/metrics.json), [predictions](../../results/xgboost/held_out/predictions.csv), [per-position scores](../../results/xgboost/held_out/per_class_metrics.csv), [confusion matrix](../../results/xgboost/held_out/confusion_matrix.png), and [listed-position counts](../../results/xgboost/held_out/alternative_position_diagnostic.csv)

Regenerate the figures and tables from the saved predictions with {chr(96)}python -m models.held_out_tree_report{chr(96)} in the project environment.
"""
    (output / "held_out_findings.md").write_text(markdown, encoding="utf-8", newline="\n")


def main():
    test = load_test()
    expected_rows = pd.DataFrame({
        "player_id": test.y.index.to_numpy(),
        "actual_position": test.y.to_numpy(),
    })
    if len(expected_rows) != 2425 or not expected_rows["player_id"].is_unique:
        raise ValueError("Expected 2,425 unique test players")
    data_hash, split_hash = fingerprint(OUTPUT_FILE), fingerprint(SPLIT_FILE)
    rows, diagnostics = [], []
    for model in ("random_forest", "xgboost"):
        directory = PROJECT / "results" / model
        selected, scores, predictions, matrix = verify_test_record(
            model, directory, expected_rows, data_hash, split_hash
        )
        roles, wide_errors, wide_matches = diagnostic_rates(predictions, matrix)
        write_model_results(model, selected, scores, roles, directory / "held_out")
        row = comparison_row(model, selected, scores, roles.loc["ALL"])
        rows.append(row)
        diagnostics.append((roles, wide_errors, wide_matches))
        print(f"{NAMES[model]}: macro-F1={scores['macro_f1']:.4f}, accuracy={scores['accuracy']:.2%}, "
              f"any listed position={row['test_any_listed_position_hit_rate']:.2%}", flush=True)
    write_comparison(rows, diagnostics, PROJECT / "reports/progress")


if __name__ == "__main__":
    main()
