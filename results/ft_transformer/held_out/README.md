# FT-Transformer on the shared FC 25 holdout

We trained the frozen configuration **width_32_heads_4_balanced** on all **13,736 development players** for **18 epochs**. The compact neural network had **13,324 trainable parameters**. The model predicted the same **2,425 test players** as Random Forest and XGBoost. Development data determined the settings and epoch count.

| Test metric | Result |
| --- | ---: |
| Primary-position macro-F1 | 0.6091 |
| Primary-position accuracy | 73.86% |
| Any listed position hit rate | 88.41% |
| Primary errors matching an alternative | 353/634 |

The supplementary rate counts the existing single prediction as a hit when it is the recorded primary role or any listed alternative. The primary-position scores use the recorded primary label. Left- and right-winger recall were **41.2%** and **22.2%**. The model predicted 19 wingers as wide midfielders, including 13 whose predicted role was listed as an alternative.

[Metrics and data fingerprints](metrics.json) · [Predictions](predictions.csv) · [Per-position scores](per_class_metrics.csv) · [Confusion matrix](confusion_matrix.png) · [Alternative-position counts](alternative_position_diagnostic.csv) · [Three-method comparison](../../../reports/progress/three_method_comparison.csv)

Regenerate the report from the saved predictions with `python -m models.ft_transformer.report held-out-report`.
