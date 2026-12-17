# Seven-method evaluation

All seven methods use the same 35 input features, 12 primary labels, five development folds and **2,425 test players**. Each test row below pairs primary-position scores and any-listed-position scores from the same saved predictions. The MLP and Tabular ResNet each use 1,374 development players to choose when to stop training and fit their weights on the remaining 12,362. The other five test-time fits use all 13,736 development players.

| Method | Mean CV macro-F1 | CV fold SD | Test macro-F1 | Primary test accuracy | Any-listed-position hit rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 0.5993 | 0.0064 | 0.6138 | 75.09% | 88.70% |
| XGBoost | 0.6174 | 0.0081 | 0.6222 | 75.26% | 89.44% |
| FT-Transformer | 0.5936 | 0.0208 | 0.6091 | 73.86% | 88.41% |
| Logistic Regression | 0.6137 | 0.0054 | 0.6063 | 73.40% | 88.45% |
| RBF SVM | 0.6156 | 0.0057 | 0.6208 | 74.64% | 88.58% |
| MLP | 0.6123 | 0.0112 | 0.6187 | 74.02% | 89.24% |
| Tabular ResNet | 0.6059 | 0.0131 | 0.6138 | 73.69% | 88.49% |

In the prediction-backed comparison, **XGBoost** led test macro-F1 at **0.6222** and primary accuracy at **75.26%**. The CV standard deviation describes variation across the five development folds. The test values come from a single split.

Tabular ResNet was added after the first six test results were known. Its configuration was selected on the development folds. The shared test set was then scored with the selected configuration.

The any-listed-position hit rate is supplementary. It counts the same single prediction as a hit when it matches the primary role or any recorded alternative. Primary-position metrics use the recorded primary label.

| Method | Primary-position errors | Errors matching an alternative | Share of primary errors |
| --- | ---: | ---: | ---: |
| Random Forest | 604 | 330 | 54.6% |
| XGBoost | 600 | 344 | 57.3% |
| FT-Transformer | 634 | 353 | 55.7% |
| Logistic Regression | 645 | 365 | 56.6% |
| RBF SVM | 615 | 338 | 55.0% |
| MLP | 630 | 369 | 58.6% |
| Tabular ResNet | 638 | 359 | 56.3% |

## Tuning

| Method | Configurations | First tried CV macro-F1 | Selected CV macro-F1 | Gain | Selected configuration |
| --- | ---: | ---: | ---: | ---: | --- |
| Random Forest | 41 | 0.5796 | 0.5993 | +0.0197 | followup_14 |
| XGBoost | 41 | 0.5938 | 0.6174 | +0.0237 | followup_15 |
| FT-Transformer | 20 | 0.5784 | 0.5936 | +0.0152 | width_32_heads_4_balanced |
| Logistic Regression | 10 | 0.5851 | 0.6137 | +0.0286 | C=10, balanced |
| RBF SVM | 30 | 0.4016 | 0.6156 | +0.2140 | C=100, gamma=0.001, balanced |
| MLP | 44 | 0.5941 | 0.6123 | +0.0181 | search_24 |
| Tabular ResNet | 20 | 0.6036 | 0.6059 | +0.0023 | search_01 |

The first tried configuration is the first stored trial in the selected method's search record. Starting settings and search budgets vary by method.

## Winger performance

| Method | LW recall | LW precision | RW recall | RW precision |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 11.8% | 18.8% | 13.0% | 19.4% |
| XGBoost | 17.6% | 14.8% | 20.4% | 18.0% |
| FT-Transformer | 41.2% | 17.4% | 22.2% | 14.3% |
| Logistic Regression | 39.2% | 17.9% | 25.9% | 15.4% |
| RBF SVM | 39.2% | 16.9% | 25.9% | 18.2% |
| MLP | 39.2% | 15.9% | 25.9% | 18.7% |
| Tabular ResNet | 37.3% | 15.6% | 25.9% | 16.3% |

The holdout contains 51 primary left wingers and 54 primary right wingers. Recall measures the share of actual wingers recovered. Precision measures the share of predicted wingers that match the recorded primary role.

## Original published results and replay provenance

The original logistic regression, RBF SVM and MLP reports contained aggregate test metrics and confusion matrices. We replayed their frozen configurations on the same test split to record the player-level predictions needed for the supplementary analysis. The original result files and figures remain in each method's held-out directory. The table below distinguishes each run explicitly.

| Method | Original test macro-F1 | Original test accuracy | Prediction-backed source | Paired test macro-F1 | Paired test accuracy |
| --- | ---: | ---: | --- | ---: | ---: |
| Random Forest | 0.6138 | 75.09% | original saved run | 0.6138 | 75.09% |
| XGBoost | 0.6222 | 75.26% | original saved run | 0.6222 | 75.26% |
| FT-Transformer | 0.6091 | 73.86% | original saved run | 0.6091 | 73.86% |
| Logistic Regression | 0.6064 | 73.40% | frozen replay | 0.6063 | 73.40% |
| RBF SVM | 0.6208 | 74.64% | frozen replay | 0.6208 | 74.64% |
| MLP | 0.6305 | 74.85% | frozen replay | 0.6187 | 74.02% |
| Tabular ResNet | 0.6138 | 73.69% | original saved run | 0.6138 | 73.69% |

**MLP** led macro-F1 in the original published results at **0.6305**. The MLP restored epoch **98** in that run and **37** in the replay, so its scores are listed under their respective runs. Every replay used the settings chosen in development before accessing the holdout.

## Source records

- Random Forest · [Validation record](../../results/random_forest/final_search/combined_comparison.json) · [Test metrics](../../results/random_forest/held_out/metrics.json) · [Predictions](../../results/random_forest/held_out/predictions.csv) · [Per-class scores](../../results/random_forest/held_out/per_class_metrics.csv) · [Confusion matrix](../../results/random_forest/held_out/confusion_matrix.png) · [Alternative positions](../../results/random_forest/held_out/alternative_position_diagnostic.csv) · [Original published scores](../../results/random_forest/held_out/metrics.json)
- XGBoost · [Validation record](../../results/xgboost/final_search/combined_comparison.json) · [Test metrics](../../results/xgboost/held_out/metrics.json) · [Predictions](../../results/xgboost/held_out/predictions.csv) · [Per-class scores](../../results/xgboost/held_out/per_class_metrics.csv) · [Confusion matrix](../../results/xgboost/held_out/confusion_matrix.png) · [Alternative positions](../../results/xgboost/held_out/alternative_position_diagnostic.csv) · [Original published scores](../../results/xgboost/held_out/metrics.json)
- FT-Transformer · [Validation record](../../results/ft_transformer/final_search/combined_comparison.json) · [Test metrics](../../results/ft_transformer/held_out/metrics.json) · [Predictions](../../results/ft_transformer/held_out/predictions.csv) · [Per-class scores](../../results/ft_transformer/held_out/per_class_metrics.csv) · [Confusion matrix](../../results/ft_transformer/held_out/confusion_matrix.png) · [Alternative positions](../../results/ft_transformer/held_out/alternative_position_diagnostic.csv) · [Original published scores](../../results/ft_transformer/held_out/metrics.json)
- Logistic Regression · [Validation record](../../results/logistic_regression/tuning/comparison.json) · [Test metrics](../../results/logistic_regression/held_out/replay/metrics.json) · [Predictions](../../results/logistic_regression/held_out/replay/predictions.csv) · [Per-class scores](../../results/logistic_regression/held_out/replay/per_class_metrics.csv) · [Confusion matrix](../../results/logistic_regression/held_out/replay/confusion_matrix.png) · [Alternative positions](../../results/logistic_regression/held_out/replay/alternative_position_diagnostic.csv) · [Original published scores](../../results/logistic_regression/held_out/metrics.json)
- RBF SVM · [Validation record](../../results/svm/tuning/comparison.json) · [Test metrics](../../results/svm/held_out/replay/metrics.json) · [Predictions](../../results/svm/held_out/replay/predictions.csv) · [Per-class scores](../../results/svm/held_out/replay/per_class_metrics.csv) · [Confusion matrix](../../results/svm/held_out/replay/confusion_matrix.png) · [Alternative positions](../../results/svm/held_out/replay/alternative_position_diagnostic.csv) · [Original published scores](../../results/svm/held_out/metrics.json)
- MLP · [Validation record](../../results/mlp/final_search/comparison.json) · [Test metrics](../../results/mlp/held_out/replay/metrics.json) · [Predictions](../../results/mlp/held_out/replay/predictions.csv) · [Per-class scores](../../results/mlp/held_out/replay/per_class_metrics.csv) · [Confusion matrix](../../results/mlp/held_out/replay/confusion_matrix.png) · [Alternative positions](../../results/mlp/held_out/replay/alternative_position_diagnostic.csv) · [Original published scores](../../results/mlp/held_out/metrics.json)
- Tabular ResNet · [Validation record](../../results/resnet/final_search/comparison.json) · [Test metrics](../../results/resnet/held_out/metrics.json) · [Predictions](../../results/resnet/held_out/predictions.csv) · [Per-class scores](../../results/resnet/held_out/per_class_metrics.csv) · [Confusion matrix](../../results/resnet/held_out/confusion_matrix.png) · [Alternative positions](../../results/resnet/held_out/alternative_position_diagnostic.csv) · [Original published scores](../../results/resnet/held_out/metrics.json)

The [comparison CSV](seven_method_comparison.csv) includes exact scores, counts, settings and source paths. Use `python -m models.project_evaluation_report --final` to regenerate the final tables from the saved predictions.
