"""Draw the initial-versus-expanded comparison for the progress presentation."""

import argparse
import json
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from scripts.prepare_data import PROJECT


DIRECTORY = PROJECT / "results/xgboost/extended_search"
FOREST_REPORT = "results/random_forest/extended_search/combined_comparison.json"


def selections(report):
    trials = report["trials"]
    if len(trials) != 17 or sum(trial["stage"] == "initial" for trial in trials) != 5:
        raise ValueError("Expected five initial trials plus twelve follow-up configurations")
    initial = max((trial for trial in trials if trial["stage"] == "initial"),
                  key=lambda trial: trial["macro_f1_mean"])
    current = max(trials, key=lambda trial: trial["macro_f1_mean"])
    if current["configuration"] != report["selected_configuration"]:
        raise ValueError("Reported selection differs from the validation selection rule")
    return initial, current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forest-ref",
                        help="Optional Git revision for the Random Forest report")
    args = parser.parse_args()
    if args.forest_ref:
        payload = subprocess.check_output(
            ["git", "show", f"{args.forest_ref}:{FOREST_REPORT}"], cwd=PROJECT, encoding="utf-8"
        )
    else:
        payload = (PROJECT / FOREST_REPORT).read_text(encoding="utf-8")
    forest = json.loads(payload)
    xgboost = json.loads((DIRECTORY / "combined_comparison.json").read_text(encoding="utf-8"))
    if any(forest[key] != xgboost[key] for key in ("prepared_data_sha256", "shared_split_sha256")):
        raise ValueError("The two methods do not share identical data and validation folds")
    pairs = [selections(forest), selections(xgboost)]
    names = ["Random Forest", "XGBoost"]
    colors = ["#187654", "#146C92"]

    fig, (aggregate, roles) = plt.subplots(1, 2, figsize=(11.8, 4.2), layout="constrained")
    fig.suptitle("What changed after the expanded search?", fontsize=17, fontweight="bold")
    aggregate.set_title("Mean validation macro-F1")
    for row, ((initial, selected), color) in enumerate(zip(pairs, colors, strict=True)):
        previous, latest = initial["macro_f1_mean"], selected["macro_f1_mean"]
        aggregate.plot([previous, latest], [row, row], color=color, linewidth=2, alpha=0.65)
        for trial, fill in ((initial, "white"), (selected, color)):
            score = trial["macro_f1_mean"]
            aggregate.errorbar(score, row, xerr=trial["macro_f1_sample_sd"], color=color,
                               fmt="o", markerfacecolor=fill, capsize=3, markersize=7)
            aggregate.annotate(f"{score:.4f}", (score, row), xytext=(0, 13),
                               textcoords="offset points", ha="center", color=color, fontsize=9)
    aggregate.set_yticks(range(2), names)
    aggregate.set_ylim(1.45, -0.52)
    aggregate.set_xlim(0.558, 0.635)
    aggregate.set_xlabel("Five shared development folds\nError bars show fold standard deviation")

    roles.set_title("Winger recall by position")
    row_names = []
    for offset, ((initial, selected), name, color) in enumerate(zip(pairs, names, colors, strict=True)):
        for index, role in enumerate(("LW", "RW")):
            row = offset * 2 + index
            row_names.append(f"{name} {role}")
            previous = initial["pooled_validation"]["per_class"][role]["recall"]
            latest = selected["pooled_validation"]["per_class"][role]["recall"]
            roles.plot([previous, latest], [row, row], color=color, linewidth=2, alpha=0.65)
            roles.scatter([previous, latest], [row, row], facecolors=["white", color],
                          edgecolors=color, s=46, zorder=3)
            roles.annotate(f"{latest:.1%}", (latest, row), xytext=(8, 0),
                           textcoords="offset points", va="center", color=color, fontsize=9)
    roles.set_yticks(range(4), row_names)
    roles.set_ylim(3.45, -0.5)
    roles.set_xlim(0, 0.28)
    roles.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    roles.set_xlabel("Pooled validation recall\nOpen circles: initial 5 · Filled: all 17")

    for axes in (aggregate, roles):
        axes.spines[["top", "right"]].set_visible(False)
        axes.set_axisbelow(True)
        axes.xaxis.grid(color="#DDE6E9", linewidth=0.8)
    fig.savefig(DIRECTORY / "expanded_search_comparison.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
