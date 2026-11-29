# Six-method evaluation

The models share **16,161 FC 25 players**, **35 inputs**, **12 primary positions**, the same five development folds and the same holdout of **2,425 players**. The published validation choices were checked against their fold scores and the recorded test metrics against their confusion matrices. The three PRs use the shared data loader and evaluator. The MLP's evaluation sets aside 10% of the development players for early stopping during the final fit. The other five models fit their test-time models on all 13,736 development players.

| Method | Configurations | Mean CV macro-F1 | CV fold SD | Test macro-F1 | Test accuracy | Any listed position hit rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 41 | 0.5993 | 0.0064 | 0.6138 | 75.09% | 88.70% |
| XGBoost | 41 | 0.6174 | 0.0081 | 0.6222 | 75.26% | 89.44% |
| FT-Transformer | 20 | 0.5936 | 0.0208 | 0.6091 | 73.86% | 88.41% |
| Logistic Regression | 10 | 0.6137 | 0.0054 | 0.6064 | 73.40% | — |
| RBF SVM | 30 | 0.6156 | 0.0057 | 0.6208 | 74.64% | — |
| MLP | 44 | 0.6123 | 0.0112 | 0.6305 | 74.85% | — |

**MLP** has the highest test macro-F1 on this split (0.6305). **XGBoost** has the highest test accuracy (75.26%). The development standard deviation describes variation across the five folds. The test values are single-split scores.

The any listed position hit rate is supplementary. It gives credit when the model's single prediction matches the primary role or any recorded alternative. Random Forest, XGBoost and FT-Transformer retain the player-level predictions needed for this analysis. An em dash indicates that the committed evaluation contains aggregate results without player-level predictions.

## Winger performance

| Method | LW recall | LW precision | RW recall | RW precision |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 11.8% | 18.8% | 13.0% | 19.4% |
| XGBoost | 17.6% | 14.8% | 20.4% | 18.0% |
| FT-Transformer | 41.2% | 17.4% | 22.2% | 14.3% |
| Logistic Regression | 39.2% | 17.9% | 25.9% | 15.4% |
| RBF SVM | 39.2% | 16.9% | 25.9% | 18.2% |
| MLP | 43.1% | 19.8% | 29.6% | 19.5% |

The shared holdout contains 51 primary left wingers and 54 primary right wingers. Recall measures the share of actual wingers recovered. Precision measures the share of winger predictions that match the primary role.

## Source records

- Random Forest · [Validation record](../../results/random_forest/final_search/combined_comparison.json) · [Held-out metrics](../../results/random_forest/held_out/metrics.json) · [Per-class scores](../../results/random_forest/held_out/per_class_metrics.csv) · [Confusion matrix](../../results/random_forest/held_out/confusion_matrix.png)
- XGBoost · [Validation record](../../results/xgboost/final_search/combined_comparison.json) · [Held-out metrics](../../results/xgboost/held_out/metrics.json) · [Per-class scores](../../results/xgboost/held_out/per_class_metrics.csv) · [Confusion matrix](../../results/xgboost/held_out/confusion_matrix.png)
- FT-Transformer · [Validation record](../../results/ft_transformer/final_search/combined_comparison.json) · [Held-out metrics](../../results/ft_transformer/held_out/metrics.json) · [Per-class scores](../../results/ft_transformer/held_out/per_class_metrics.csv) · [Confusion matrix](../../results/ft_transformer/held_out/confusion_matrix.png)
- Logistic Regression · [Validation record](../../results/logistic_regression/tuning/comparison.json) · [Held-out metrics](../../results/logistic_regression/held_out/metrics.json) · [Per-class scores](../../results/logistic_regression/held_out/per_class_metrics.csv) · [Confusion matrix](../../results/logistic_regression/held_out/confusion_matrix.png)
- RBF SVM · [Validation record](../../results/svm/tuning/comparison.json) · [Held-out metrics](../../results/svm/held_out/metrics.json) · [Per-class scores](../../results/svm/held_out/per_class_metrics.csv) · [Confusion matrix](../../results/svm/held_out/confusion_matrix.png)
- MLP · [Validation record](../../results/mlp/final_search/comparison.json) · [Held-out metrics](../../results/mlp/held_out/metrics.json) · [Per-class scores](../../results/mlp/held_out/per_class_metrics.csv) · [Confusion matrix](../../results/mlp/held_out/confusion_matrix.png)

The [comparison CSV](six_method_comparison.csv) includes the selected settings and full-precision metrics. Run `python -m models.project_evaluation_report` in the project environment to regenerate this report from the saved records.
