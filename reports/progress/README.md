# CMPE 481 six-method study guide

Use the [project findings](findings.md) to study the problem, model choices, and error patterns. Use the [six-method evaluation](six_method_evaluation.md) and [comparison CSV](six_method_comparison.csv) for the shared presentation table. The evaluation includes both the prediction-backed comparison and the original published test scores.

## 1. Dataset and evaluation

- [Dataset and target](../../README.md#dataset-and-target) · [Feature allowlist and preparation](../../README.md#prepared-features) · [Source audit](../../Dataset/FIFA25/nyagami_source_and_audit.json)
- [Development folds and holdout](../../README.md#shared-split-and-evaluation) · [Saved assignments](../../Dataset/splits.csv) · [Metric implementation](../../evaluation.py)
- [EDA notebook](../../notebooks/exploratory_data_analysis.ipynb) · [Class counts](../../results/eda/class_balance.png) · [Preferred foot by position](../../results/eda/preferred_foot_by_position.png) · [Overlapping position skills](../../results/eda/nearby_position_skills.png)

## 2. Methods and tuning evidence

| Method | Model implementation | Development and interpretation evidence | Paired test evidence |
| --- | --- | --- | --- |
| Logistic Regression | [Classifier](../../models/logistic_regression/classifier.py) | [Balanced search](../../results/logistic_regression/tuning/comparison.json) · [Unweighted search](../../results/logistic_regression/tuning/comparison_unweighted.json) · [Coefficient figure](../../results/logistic_regression/coefficients/coefficients.png) | [Metrics](../../results/logistic_regression/held_out/replay/metrics.json) · [Confusion matrix](../../results/logistic_regression/held_out/replay/confusion_matrix.png) |
| RBF SVM | [Classifier](../../models/svm/classifier.py) | [Grid results](../../results/svm/tuning/comparison.json) · [Grid figure](../../results/svm/tuning/grid.png) | [Metrics](../../results/svm/held_out/replay/metrics.json) · [Confusion matrix](../../results/svm/held_out/replay/confusion_matrix.png) |
| Random Forest | [Classifier](../../models/random_forest/classifier.py) | [Final search](../../results/random_forest/final_search/README.md) · [Search curve](../../results/random_forest/final_search/search_progress.png) · [Permutation importance](../../results/random_forest/final_search/feature_importance.md) | [Metrics](../../results/random_forest/held_out/metrics.json) · [Confusion matrix](../../results/random_forest/held_out/confusion_matrix.png) |
| XGBoost | [Classifier](../../models/xgboost/classifier.py) | [Final search](../../results/xgboost/final_search/README.md) · [Search curve](../../results/xgboost/final_search/search_progress.png) · [Permutation importance](../../results/xgboost/final_search/feature_importance.md) | [Metrics](../../results/xgboost/held_out/metrics.json) · [Confusion matrix](../../results/xgboost/held_out/confusion_matrix.png) |
| MLP | [Classifier](../../models/mlp/classifier.py) | [Search record](../../results/mlp/final_search/comparison.json) · [Search curve](../../results/mlp/final_search/search_progress.png) · [Learning curves](../../results/mlp/final_search/learning_curves.png) | [Metrics](../../results/mlp/held_out/replay/metrics.json) · [Confusion matrix](../../results/mlp/held_out/replay/confusion_matrix.png) |
| FT-Transformer | [Classifier](../../models/ft_transformer/classifier.py) | [Final search](../../results/ft_transformer/final_search/README.md) · [Search curve](../../results/ft_transformer/final_search/search_progress.png) · [Learning curves](../../results/ft_transformer/final_search/learning_curves.png) | [Metrics](../../results/ft_transformer/held_out/metrics.json) · [Confusion matrix](../../results/ft_transformer/held_out/confusion_matrix.png) |

## 3. Results and error analysis

1. Read the primary-position macro-F1 and accuracy columns in the [six-method table](six_method_evaluation.md). Use macro-F1 to compare performance across positions.
2. Work through a winger row of a confusion matrix. The diagonal gives recall. Per-class precision tells you how often a winger prediction matched the primary position.
3. Explain the [any-listed-position analysis](six_method_evaluation.md). Each rate comes from exactly the same predictions as the primary-position scores in that row.
4. Check the [original and replay comparison](six_method_evaluation.md#original-published-results-and-replay-provenance) before citing a score from an older report.

## Earlier study materials

- [Earlier Random Forest, XGBoost, and FT-Transformer notes](earlier_method_notes.md) · [Three-method comparison](three_method_comparison.csv)
- [Random Forest initial five](../../results/random_forest/presentation/README.md) · [Random Forest 17-trial report](../../results/random_forest/extended_search/README.md) · [XGBoost initial five](../../results/xgboost/presentation/README.md) · [XGBoost 17-trial report](../../results/xgboost/extended_search/README.md)
- [Tree-model 17-trial comparison](../../results/xgboost/extended_search/head_to_head.md) · [Tree-model 41-trial comparison](../../results/xgboost/final_search/head_to_head.md) · [Tree-model held-out analysis](held_out_findings.md) · [FT-Transformer held-out analysis](../../results/ft_transformer/held_out/README.md)
