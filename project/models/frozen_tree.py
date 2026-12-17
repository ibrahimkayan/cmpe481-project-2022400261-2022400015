"""Use the frozen tree configuration for feature analysis or project evaluation."""

import argparse
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from evaluation import evaluate_predictions
from models.batched_tree_report import NAMES, plt, verify
from models.extended_tree_search import fingerprint, write_json
from project_data import POSITION_LABELS, load_development, load_fold, load_test
from scripts.create_splits import DEVELOPMENT_FOLDS
from scripts.prepare_data import PROJECT


IMPORTANCE_REPEATS = 3
IMPORTANCE_SEED = 481


def fit_predictor(model, train, selected):
    if model == "random_forest":
        from models.random_forest.classifier import train_forest

        pipeline, seconds = train_forest(train, selected["parameters"])
        if pipeline.steps[-1][1].get_params(deep=False) != selected["parameters"]:
            raise ValueError("Random Forest did not use the frozen settings")
        return pipeline.predict, seconds

    from models.xgboost.classifier import predict_xgboost, train_xgboost

    transform, booster, seconds = train_xgboost(train, selected)
    return partial(predict_xgboost, transform, booster), seconds


def macro_f1(actual, predicted):
    return f1_score(actual, predicted, labels=POSITION_LABELS, average="macro", zero_division=0)


def fold_importance(model, selected, oof, fold):
    train, validation = load_fold(fold)
    predict, _ = fit_predictor(model, train, selected)
    baseline = predict(validation.X)
    saved = oof.loc[oof["validation_fold"].eq(fold)].set_index("player_id")
    aligned = saved.loc[validation.y.index]
    if not np.array_equal(baseline, aligned["predicted_position"]):
        raise ValueError(f"Fold {fold} predictions differ from the frozen winner")
    baseline_f1 = macro_f1(validation.y, baseline)
    generator = np.random.default_rng(IMPORTANCE_SEED + fold)
    rows = []
    for feature in validation.X:
        modified = validation.X.copy()
        column = validation.X[feature].to_numpy()
        deltas = []
        for _ in range(IMPORTANCE_REPEATS):
            modified[feature] = generator.permutation(column)
            deltas.append(baseline_f1 - macro_f1(validation.y, predict(modified)))
        rows.append({
            "feature": feature,
            "fold": fold,
            "baseline_macro_f1": baseline_f1,
            "importance_mean": float(np.mean(deltas)),
        })
    return pd.DataFrame(rows)


def feature_importance(model, selected, oof, output):
    tables = []
    for fold in range(1, DEVELOPMENT_FOLDS + 1):
        tables.append(fold_importance(model, selected, oof, fold))
        print(f"{NAMES[model]} feature analysis completed for development fold {fold}", flush=True)

    data = pd.concat(tables, ignore_index=True)
    values = data.pivot(index="feature", columns="fold", values="importance_mean")
    ranked = pd.DataFrame({"mean_macro_f1_drop": values.mean(axis=1),
                           "fold_sd": values.std(axis=1, ddof=1)})
    ranked = ranked.join(values.add_prefix("fold_")).sort_values(
        "mean_macro_f1_drop", ascending=False, kind="stable"
    )
    ranked.to_csv(output / "feature_importance.csv", lineterminator="\n")
    leading = ranked.head(8)
    fig, ax = plt.subplots(figsize=(8.5, 4.4), layout="constrained")
    ax.barh(leading.index.str.replace("_", " "), leading["mean_macro_f1_drop"],
            xerr=leading["fold_sd"], color="#187654" if model == "random_forest" else "#146C92",
            capsize=3)
    ax.invert_yaxis()
    ax.set_title(f"{NAMES[model]}: strongest inputs on the development folds", fontweight="bold")
    ax.set_xlabel("Mean macro-F1 drop after shuffling (error bars show fold SD)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    fig.savefig(output / "feature_importance.png", dpi=160)
    plt.close(fig)

    table = "\n".join(
        f"| {feature.replace('_', ' ')} | {row.mean_macro_f1_drop:+.4f} | {row.fold_sd:.4f} |"
        for feature, row in leading.iterrows()
    )
    text = f"""# {NAMES[model]} feature importance

We shuffled one input at a time on each development validation fold using the frozen model for that fold. Training inputs and model settings stayed fixed. We measured the drop in macro-F1 from the original predictions, averaging {IMPORTANCE_REPEATS} shuffles within each fold and then taking the mean across the five folds. The same shuffle seeds were used for both tree models. All 35 inputs were tested before encoding, including preferred foot as a single feature.

| Feature | Mean macro-F1 drop | Fold SD |
| --- | ---: | ---: |
{table}

A larger positive drop means the chosen model relied more on that input in this dataset. Correlated skills can substitute for each other, and shuffling may create unusual skill combinations. These scores describe the model's reliance on features and can vary by dataset and classifier.

See the [full ranking](feature_importance.csv) and the [presentation figure](feature_importance.png). This analysis took place after selection and did not feed into tuning.
"""
    (output / "feature_importance.md").write_text(text, encoding="utf-8", newline="\n")


def score_predictions(players, predict):
    predicted = predict(players.X)
    rows = pd.DataFrame({
        "player_id": players.y.index.to_numpy(),
        "actual_position": players.y.to_numpy(),
        "predicted_position": predicted,
    })
    scores = evaluate_predictions(rows["actual_position"], rows["predicted_position"])
    return scores, rows


def save_held_out(output, metadata, rows):
    if output.exists():
        raise FileExistsError(f"Held-out results already exist: {output}")
    with TemporaryDirectory(prefix=".held_out-", dir=output.parent) as directory:
        staging = Path(directory) / "results"
        staging.mkdir()
        write_json(staging / "metrics.json", metadata)
        rows.to_csv(staging / "predictions.csv", index=False, lineterminator="\n")
        staging.rename(output)


def evaluate_held_out(model, selected, output, selection_report):
    destination = output.parent / "held_out"
    if destination.exists():
        raise FileExistsError(f"Held-out results already exist: {destination}")
    development = load_development()
    predict, elapsed = fit_predictor(model, development, selected)
    test = load_test()
    if (len(development.y) != 13736 or len(test.y) != 2425
            or len(development.y.index.intersection(test.y.index))):
        raise ValueError("Expected the canonical disjoint development and holdout sets")
    scores, rows = score_predictions(test, predict)
    save_held_out(destination, {
        "model": model,
        "evaluation": "shared_held_out_test",
        "selection_record_sha256": fingerprint(output / "combined_comparison.json"),
        "prepared_data_sha256": selection_report["prepared_data_sha256"],
        "shared_split_sha256": selection_report["shared_split_sha256"],
        "configuration": selected["configuration"],
        "parameters": selected["parameters"],
        "training_sample_weights": selected["training_sample_weights"],
        "development_players": len(development.y),
        "test_players": len(test.y),
        "fit_seconds": elapsed,
        **scores,
    }, rows)
    print(f"Saved held-out metrics and predictions to {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=NAMES)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--feature-importance", action="store_true",
                      help="Measure permutation importance on the development folds")
    mode.add_argument("--held-out", action="store_true",
                      help="Refit on all development players and score the project holdout")
    args = parser.parse_args()
    folder = PROJECT / "results" / args.model
    output = folder / "final_search"
    selection_report, selected, oof, _ = verify(args.model, folder, output)
    if args.feature_importance:
        feature_importance(args.model, selected, oof, output)
    else:
        evaluate_held_out(args.model, selected, output, selection_report)


if __name__ == "__main__":
    main()
