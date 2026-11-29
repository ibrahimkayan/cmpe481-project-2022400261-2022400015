# CMPE 481 progress presentation study guide

This guide brings the shared FC 25 setup and İbrahim's three completed methods into one checkout. Start with the [findings and explanations](findings.md), then use the source links below to answer questions or choose figures. The team comparison covers both teammates' methods.

## Six-method evidence

The [team evaluation](six_method_evaluation.md) and [comparison CSV](six_method_comparison.csv) collect the validation and held-out results for all six models on the shared split. Use this table for the presentation.

| Method | Implementation | Development evidence |
| --- | --- | --- |
| Logistic Regression | [Classifier](../../models/logistic_regression/classifier.py) | [Balanced search](../../results/logistic_regression/tuning/comparison.json) · [Unweighted search](../../results/logistic_regression/tuning/comparison_unweighted.json) · [Coefficients](../../results/logistic_regression/coefficients/coefficients.png) |
| RBF SVM | [Classifier](../../models/svm/classifier.py) | [Grid scores](../../results/svm/tuning/comparison.json) · [Grid figure](../../results/svm/tuning/grid.png) |
| MLP | [Classifier](../../models/mlp/classifier.py) | [Search record](../../results/mlp/final_search/comparison.json) · [Search curve](../../results/mlp/final_search/search_progress.png) · [Learning curves](../../results/mlp/final_search/learning_curves.png) |

## Shared setup and exploratory analysis

| Open | What it contains |
| --- | --- |
| [Project README](../../README.md) | Dataset source, 35 inputs, 12 position labels, split and reproduction commands |
| [Dataset audit](../../Dataset/FIFA25/nyagami_source_and_audit.json) and [preparation script](../../scripts/prepare_data.py) | Raw snapshot fingerprint, feature allowlist and how the modeling table is built |
| [Player assignments](../../Dataset/splits.csv), [data loader](../../project_data.py) and [shared metrics](../../evaluation.py) | Exact 15% holdout and five development folds, feature and label loading, and scoring |
| [EDA notebook](../../notebooks/exploratory_data_analysis.ipynb), [class counts](../../results/eda/class_balance.png), [preferred foot by position](../../results/eda/preferred_foot_by_position.png) and [similar position skills](../../results/eda/nearby_position_skills.png) | How we examined class imbalance and overlapping positions |

## Tree-model evidence

Model-specific code is grouped in the Random Forest and XGBoost directories under `models/`. The search, comparison and frozen-evaluation scripts are shared. All listed figures, model code, and experiment records are available in this checkout. The source links in the table point to the original commits.

| Material | Random Forest | XGBoost |
| --- | --- | --- |
| Training implementation | [Model code](../../models/random_forest/classifier.py) | [Model code](../../models/xgboost/classifier.py) |
| Final settings, selection and error analysis | [Final development report](../../results/random_forest/final_search/README.md) | [Final development report](../../results/xgboost/final_search/README.md) |
| Tuning history | [Search curve](../../results/random_forest/final_search/search_progress.png) · [All 41 trials](../../results/random_forest/final_search/comparison.csv) | [Search curve](../../results/xgboost/final_search/search_progress.png) · [All 41 trials](../../results/xgboost/final_search/comparison.csv) |
| Per-position results | [Confusion matrix](../../results/random_forest/final_search/validation_confusion_matrix.png) · [Class metrics](../../results/random_forest/final_search/per_class_metrics.csv) | [Confusion matrix](../../results/xgboost/final_search/validation_confusion_matrix.png) · [Class metrics](../../results/xgboost/final_search/per_class_metrics.csv) |
| Earlier reports | [Initial five](../../results/random_forest/presentation/README.md) · [17-trial search](../../results/random_forest/extended_search/README.md) | [Initial five](../../results/xgboost/presentation/README.md) · [17-trial search](../../results/xgboost/extended_search/README.md) |
| Alternative positions | [Diagnostic counts](../../results/random_forest/final_search/alternative_position_diagnostic.csv) | [Diagnostic counts](../../results/xgboost/final_search/alternative_position_diagnostic.csv) |
| Feature importance | [Chart](../../results/random_forest/final_search/feature_importance.png) · [Analysis](../../results/random_forest/final_search/feature_importance.md) | [Chart](../../results/xgboost/final_search/feature_importance.png) · [Analysis](../../results/xgboost/final_search/feature_importance.md) |
| Source branch and commit | [model/random-forest · dc32e00](https://github.com/ibrahimkayan/cmpe481-project-2022400261-2022400015/tree/dc32e00c76577eca74f8db88edbf6afd736ff2c6) | [model/xgboost · 3a7a4ec](https://github.com/ibrahimkayan/cmpe481-project-2022400261-2022400015/tree/3a7a4ec069a7f428b5e0ab7ee1766a2e7c08871e) |

## FT-Transformer evidence

- [Model code](../../models/ft_transformer/classifier.py) and [development runner](../../models/ft_transformer/experiments.py)
- [Development report](../../results/ft_transformer/final_search/README.md), [search curve](../../results/ft_transformer/final_search/search_progress.png), and [learning curves](../../results/ft_transformer/final_search/learning_curves.png)
- [Held-out report](../../results/ft_transformer/held_out/README.md), [test confusion matrix](../../results/ft_transformer/held_out/confusion_matrix.png), and [listed-position counts](../../results/ft_transformer/held_out/alternative_position_diagnostic.csv)

## Comparison for the presentation

| Method | CV macro-F1 mean | CV fold SD | Test macro-F1 | Test primary accuracy | Test any listed hit rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 0.5993 | 0.0064 | 0.6138 | 75.09% | 88.70% |
| XGBoost | 0.6174 | 0.0081 | 0.6222 | 75.26% | 89.44% |
| FT-Transformer | 0.5936 | 0.0208 | 0.6091 | 73.86% | 88.41% |

The [three-method comparison CSV](three_method_comparison.csv) adds the full counts and accuracy columns. All methods use the same five development folds and the same 2,425 test players. The any listed hit rate is supplementary.

The [17-trial paired figure](../../results/xgboost/extended_search/expanded_search_comparison.png) shows the earlier search results. The final comparison below uses the completed 41-trial searches.

Use [comparison.csv](comparison.csv) for the slide table and the [paired fold report](../../results/xgboost/final_search/head_to_head.md) for the comparison behind it. The CSV records the selected configurations, development scores, fold variability and source commits. Add one row per additional method after checking that its reported means use the same shared folds and inputs.

These cross-validation results summarize the 13,736 development players and explain model selection.

## Held-out test for the frozen tree models

The [held-out report](held_out_findings.md) and [test comparison CSV](held_out_comparison.csv) report primary-position macro-F1 and accuracy on the same 2,425 test players. The report includes a separate any listed position analysis and links to each model's confusion matrix and per-position results.
