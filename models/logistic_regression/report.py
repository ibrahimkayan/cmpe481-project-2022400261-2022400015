"""Coefficients of the multinomial logistic regression, averaged over the five folds.

Run from the project root after models.logistic_regression.tuning, with the plotting
dependencies from requirements-logistic-regression.txt installed:
    .venv/Scripts/python.exe -m models.logistic_regression.report

Uses the best C from results/logistic_regression/tuning/comparison.json with balanced
class weights. The inputs are standardized, so a coefficient is the change in a
position's log-odds score for one standard deviation of that input, and coefficients
are comparable across inputs. Saves coefficients.json and coefficients.png in
results/logistic_regression/coefficients/.
"""

import json
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from models.logistic_regression.classifier import MODEL_NAME, RESULTS_DIR, make_model, save
from project_data import load_fold
from scripts.create_splits import DEVELOPMENT_FOLDS
from scripts.prepare_data import PROJECT


COEFFICIENTS_DIR = RESULTS_DIR / "coefficients"
TOP_COUNT = 5
# Rows go from the goal outward; columns follow the input groups in the README.
POSITION_ORDER = ("GK", "CB", "LB", "RB", "CDM", "CM", "CAM", "LM", "RM", "LW", "RW", "ST")
FEATURE_GROUPS = {
    "Movement": ("acceleration", "sprint_speed", "agility", "balance", "reactions"),
    "Scoring and attack": ("attacking_positioning", "finishing", "shot_power", "long_shots",
                           "volleys", "penalties", "heading_accuracy"),
    "Passing and ball control": ("vision", "crossing", "free_kick_accuracy", "short_passing",
                                 "long_passing", "curve", "dribbling", "ball_control", "composure"),
    "Defense and physical": ("interceptions", "def_awareness", "standing_tackle", "sliding_tackle",
                             "jumping", "stamina", "strength", "aggression"),
    "Player profile": ("age", "height_cm", "weight_kg", "right_footed", "weak_foot", "skill_moves"),
}
FEATURE_ORDER = tuple(name for group in FEATURE_GROUPS.values() for name in group)


def readable(name):
    # ColumnTransformer prefixes each output; the binary foot column keeps the "Right" level.
    name = name.split("__", 1)[1]
    return "right_footed" if name == "preferred_foot_Right" else name


def fold_coefficients(c):
    """Return one {position: {feature: coefficient}} table per fold."""
    tables = []
    for fold in range(1, DEVELOPMENT_FOLDS + 1):
        train, _ = load_fold(fold)
        model = make_model(c, "balanced").fit(train.X, train.y)
        features = [readable(n) for n in model.named_steps["preprocess"].get_feature_names_out()]
        classifier = model.named_steps["classifier"]
        tables.append({
            position: dict(zip(features, row))
            for position, row in zip(classifier.classes_, classifier.coef_)
        })
    if set(tables[0][POSITION_ORDER[0]]) != set(FEATURE_ORDER):
        raise ValueError("Model inputs differ from the feature groups listed in this script")
    return tables


def summarize(tables):
    summary = {}
    for position in POSITION_ORDER:
        summary[position] = {}
        for feature in FEATURE_ORDER:
            values = [float(table[position][feature]) for table in tables]
            summary[position][feature] = {
                "mean": statistics.mean(values),
                "std": statistics.stdev(values),
                # True when all five folds agree on the direction of the effect.
                "same_sign_in_all_folds": all(v > 0 for v in values) or all(v < 0 for v in values),
            }
    return summary


def top_features(scores, reverse):
    ranked = sorted(scores.items(), key=lambda item: item[1]["mean"], reverse=reverse)
    return [{"feature": name, **values} for name, values in ranked[:TOP_COUNT]]


def plot_heatmap(summary, c):
    matrix = np.array([[summary[p][f]["mean"] for f in FEATURE_ORDER] for p in POSITION_ORDER])
    limit = np.abs(matrix).max()
    fig, ax = plt.subplots(figsize=(18, 6.5))
    image = ax.imshow(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(len(FEATURE_ORDER)), FEATURE_ORDER, rotation=60, ha="right", fontsize=9)
    ax.set_yticks(range(len(POSITION_ORDER)), POSITION_ORDER, fontsize=10)
    # Thin separators between the input groups.
    edge = 0
    for group in list(FEATURE_GROUPS.values())[:-1]:
        edge += len(group)
        ax.axvline(edge - 0.5, color="black", linewidth=0.8)
    ax.set_title(f"Multinomial logistic regression coefficients (C = {c:g}, mean of 5 folds, "
                 "standardized inputs)", fontsize=12)
    fig.colorbar(image, ax=ax, fraction=0.025, pad=0.01, label="coefficient (log-odds per 1 SD)")
    fig.tight_layout()
    COEFFICIENTS_DIR.mkdir(parents=True, exist_ok=True)
    path = COEFFICIENTS_DIR / "coefficients.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path.relative_to(PROJECT)}")


def main():
    cv = json.loads((RESULTS_DIR / "tuning" / "comparison.json").read_text(encoding="utf-8"))
    c = cv["best_C"]
    summary = summarize(fold_coefficients(c))

    by_position = {}
    for position in POSITION_ORDER:
        by_position[position] = {
            "top_positive": top_features(summary[position], reverse=True),
            "top_negative": top_features(summary[position], reverse=False),
        }
        positive = ", ".join(f"{t['feature']} {t['mean']:+.2f}" for t in by_position[position]["top_positive"][:3])
        negative = ", ".join(f"{t['feature']} {t['mean']:+.2f}" for t in by_position[position]["top_negative"][:3])
        print(f"{position:<4} + {positive}\n     - {negative}")

    unstable = sum(not v["same_sign_in_all_folds"] for p in summary.values() for v in p.values())
    print(f"\n{unstable} of {len(POSITION_ORDER) * len(FEATURE_ORDER)} coefficients change sign between folds.")

    save("coefficients", "coefficients.json", {
        "model": MODEL_NAME,
        "C": c,
        "class_weight": "balanced",
        "note": "Coefficients on standardized inputs, mean and std over the five development folds. "
                "In a softmax model, compare a feature's coefficients across positions rather than "
                "reading one value alone. Highly correlated inputs can share or offset their weights.",
        "top_features_by_position": by_position,
        "coefficients": summary,
    })
    plot_heatmap(summary, c)


if __name__ == "__main__":
    main()
