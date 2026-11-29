# Random Forest and XGBoost final development comparison

Both methods use identical development players, 35 inputs, 12 targets and five stratified validation folds. The [held-out report](../../../reports/progress/held_out_findings.md) documents test results separately. The search plans were fixed in advance. Each method applied the same stopping rule to its own macro-F1 history.

| Method | Trials | Stopping reason | Last two batches | Macro-F1 | Fold SD | Accuracy | Pooled outfield macro-F1 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 41 | Below 0.003 gain | +0.000096 | 0.5993 | 0.0064 | 73.44% | 0.5632 |
| XGBoost | 41 | Below 0.003 gain | +0.000236 | 0.6174 | 0.0081 | 74.19% | 0.5827 |

XGBoost minus Random Forest was **+0.0181 mean macro-F1**. XGBoost had higher macro-F1 on **5 of the five shared folds**. The [paired fold table](paired_fold_metrics.csv) gives the fold-by-fold values. Pooled outfield macro-F1 uses the 11 outfield class F1 scores from predictions for the full development set.

Random Forest averages trees trained on bootstrap samples with randomly selected candidate features. XGBoost builds trees sequentially to improve the current ensemble. Both used training-time weighting where specified in the selected configuration. Model structure, training weights, and tuned settings can all contribute to the observed gap.

- **Random Forest** had 12.1% LW recall and 12.9% RW recall. 202 of 317 wingers predicted as LM/RM had that wide midfield role listed as an alternative.
- **XGBoost** had 23.8% LW recall and 25.4% RW recall. 141 of 237 wingers predicted as LM/RM had that wide midfield role listed as an alternative.

The [XGBoost report](README.md) and [Random Forest report](../../random_forest/final_search/README.md) document the search decisions, confusion matrices and per-class metrics. Present these as paired development results. The alternative-position diagnostic describes label overlap and the primary listed role defines the scores.
