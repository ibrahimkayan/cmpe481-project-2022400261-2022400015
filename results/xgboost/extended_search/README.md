# XGBoost · expanded development results

This report records the 17-configuration stage, comprising five initial configurations and 12 predeclared additions for **85 five-fold fits** per method. The shared 35 inputs, 12 labels and development assignments were used at this stage. See the [initial results](../presentation/README.md), the [completed search](../final_search/README.md), or the [six-method evaluation](../../../reports/progress/six_method_evaluation.md).

| Selection stage | Configuration | Mean macro-F1 | Fold SD | Mean accuracy |
| --- | --- | ---: | ---: | ---: |
| Best of the initial five | initial_slower_boosting | 0.5999 | 0.0090 | 74.53% |
| **Best of all 17** | **balanced_shallow_slow** | **0.6121** | **0.0068** | **73.94%** |

We selected by mean validation macro-F1. Fold SD describes variation across the five folds. The complete [search plan](search_plan.json), [configuration table](comparison.csv), and [experiment record](combined_comparison.json) keep every trial and the full selected parameters.

| Selected setting | Value |
| --- | --- |
| n_estimators | 300 |
| learning_rate | 0.05 |
| max_depth | 4 |
| min_child_weight | library default |
| subsample | 0.85 |
| colsample_bytree | 0.8 |
| random_state | 42 |
| Training sample weights | balanced |

## What the model gets wrong

- Left-winger precision and recall were **17.1%** and **22.1%**. Right-winger precision and recall were **19.3%** and **23.1%**.
- The model predicted **246 wingers** as wide midfielders. In **149** of those cases, the predicted role was listed as an alternative for that player.
- Overall, **1,949 of 3,579 primary-position errors (54.5%)** matched a listed alternative. The alternative list was joined after prediction. Exact primary labels define the main scores, and CSV list order is used descriptively.

Use the [configuration chart](leading_configurations.png), [confusion matrix](validation_confusion_matrix.png), [per-class metrics](per_class_metrics.csv), and [alternative-position counts](alternative_position_diagnostic.csv) to explain these results. Diagonal values in the row-normalized matrix show recall.

## Reproduce

Prepare the FC 25 data using the project README. Use `requirements-xgboost.txt` in the Python environment. Run from the repository root.

```powershell
.\.venv\Scripts\python.exe -m models.extended_tree_search --model xgboost
.\.venv\Scripts\python.exe -m models.extended_tree_report --model xgboost
```
