# Random Forest · expanded development results

This report records the 17-configuration stage, comprising five initial configurations and 12 predeclared additions for **85 five-fold fits** per method. The shared 35 inputs, 12 labels and development assignments were used at this stage. See the [initial results](../presentation/README.md), the [completed search](../final_search/README.md), or the [six-method evaluation](../../../reports/progress/six_method_evaluation.md).

| Selection stage | Configuration | Mean macro-F1 | Fold SD | Mean accuracy |
| --- | --- | ---: | ---: | ---: |
| Best of the initial five | initial_baseline | 0.5796 | 0.0055 | 74.08% |
| **Best of all 17** | **features035_balanced** | **0.5949** | **0.0035** | **73.48%** |

We selected by mean validation macro-F1. Fold SD describes variation across the five folds. The complete [search plan](search_plan.json), [configuration table](comparison.csv), and [experiment record](combined_comparison.json) keep every trial and the full selected parameters.

| Selected setting | Value |
| --- | --- |
| n_estimators | 200 |
| max_depth | None |
| max_features | 0.35 |
| min_samples_leaf | 1 |
| class_weight | balanced |
| random_state | 42 |

## What the model gets wrong

- Left-winger precision and recall were **19.6%** and **9.3%**. Right-winger precision and recall were **16.7%** and **8.3%**.
- The model predicted **344 wingers** as wide midfielders. In **221** of those cases, the predicted role was listed as an alternative for that player.
- Overall, **1,975 of 3,643 primary-position errors (54.2%)** matched a listed alternative. The alternative list was joined after prediction. Exact primary labels define the main scores, and CSV list order is used descriptively.

Use the [configuration chart](leading_configurations.png), [confusion matrix](validation_confusion_matrix.png), [per-class metrics](per_class_metrics.csv), and [alternative-position counts](alternative_position_diagnostic.csv) to explain these results. Diagonal values in the row-normalized matrix show recall.

## Reproduce

Prepare the FC 25 data using the project README. Use `requirements-eda.txt` in the Python environment. Run from the repository root.

```powershell
.\.venv\Scripts\python.exe -m models.extended_tree_search --model random_forest
.\.venv\Scripts\python.exe -m models.extended_tree_report --model random_forest
```
