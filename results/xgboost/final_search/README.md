# XGBoost final tuning and development results

We reused the first 17 results (five initial configurations and 12 follow-ups), then trained **24 new configurations** on the same five stratified development folds. All **41 configurations** represent **205 fold fits** in total, including **120 new fits**. Every fit used the shared 35 inputs and 12 primary FC 25 positions. The 2,425 held-out players provide a separate evaluation after configuration selection.

| Selection stage | Configuration | Mean macro-F1 | Fold SD | Mean accuracy |
| --- | --- | ---: | ---: | ---: |
| Initial 5 | initial_slower_boosting | 0.5999 | 0.0090 | 74.53% |
| After 5 + 12 | balanced_shallow_slow | 0.6121 | 0.0068 | 73.94% |
| Final development selection | followup_15 | 0.6174 | 0.0081 | 74.19% |

## Why we extended and where we stopped

The first expansion improved macro-F1. We wanted to check whether more settings around the winner would yield a worthwhile gain. Batch 1 varied boosting rounds, depth, regularization, minimum child weight and sampling fractions one at a time relative to the 17-trial winner. Batch 2 tested paired learning rates and boosting rounds, depth and rounds, and regularization and sampling settings, plus uniform weights. We saved all candidates, including reserve combinations, before fitting. The [frozen plan](search_plan.json) records their full parameters in execution order.

After the first two batches, we stopped when the best mean validation macro-F1 improved by less than **0.003** over the last two batches combined. Additional batches were available up to **50 total configurations**. The best mean macro-F1 gained **+0.000236** across the last two batches, below **0.003**, so we stopped at **41 configurations**. The threshold expresses a practical minimum gain for the tuning budget. Fold SD describes variation across folds. The validation scores guide selection and can be optimistic after a large search.

| Batch | New trials | Total trials | Best in batch | Best so far | Batch gain | Last two batches | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 8 | 25 | 0.6172 | 0.6172 | +0.0052 | Pending | Continue |
| 2 | 8 | 33 | 0.6174 | 0.6174 | +0.0002 | +0.0054 | Continue |
| 3 | 8 | 41 | 0.6167 | 0.6174 | +0.0000 | +0.0002 | Stop below threshold |

## What changed in training and performance

The extra trials retrained a fresh model for each configuration and fold. Encoding and any training weights used the training portion of each fold. The selected configuration changed to **followup_15**, which tested 75% rows, 70% features. Mean macro-F1 changed by **+0.0054** and mean accuracy by **+0.25 percentage points** relative to the 17-trial winner. On folds 1 through 5, the macro-F1 changes were +0.0024, +0.0050, +0.0092, +0.0037, +0.0066. Mean macro-F1 gives equal weight to all 12 positions and determined the final selection, with the earliest configuration retained in an exact tie. The highest-accuracy trial, followup_16 (75.07%), scored 0.6052 on macro-F1. The selected trial scored 0.6174 on macro-F1.

| Setting | After 17 trials | Final |
| --- | --- | --- |
| n_estimators | 300 | 300 |
| learning_rate | 0.05 | 0.05 |
| max_depth | 4 | 4 |
| min_child_weight | 1 | 1 |
| reg_lambda | 1 | 1 |
| subsample | 0.85 | 0.75 |
| colsample_bytree | 0.8 | 0.7 |
| random_state | 42 | 42 |
| Training sample weights | balanced | balanced |

- subsample changes the fraction of training rows sampled for each boosting round.
- colsample_bytree changes the fraction of features available to each tree.

## Wingers and alternative positions

| Selection | LW precision / recall | RW precision / recall | Wingers predicted LM/RM | Primary-label errors matching an alternative |
| --- | ---: | ---: | ---: | ---: |
| After 17 trials | 17.1% / 22.1% | 19.3% / 23.1% | 246 (149 listed) | 1,949/3,579 (54.5%) |
| Final selection | 18.7% / 23.8% | 21.0% / 25.4% | 237 (141 listed) | 1,929/3,545 (54.4%) |

Alternative positions are an error diagnostic joined after predictions. The reported accuracy and macro-F1 use the first listed position. The per-class table includes the change in precision, recall and F1 from the 17-trial winner. The [alternative-position counts](alternative_position_diagnostic.csv) include matches by slot and actual class.

## Evidence for the presentation

- [Search curve](search_progress.png) and [batch decisions](batch_progress.csv) show the improvement that triggered the stopping rule.
- [Leading configurations](leading_configurations.png) and the [full trial table](comparison.csv) show which configurations were competitive.
- [Validation confusion matrix](validation_confusion_matrix.png), [per-class metrics](per_class_metrics.csv), and [out-of-fold predictions](selected_validation_predictions.csv) support the error analysis. Each row of the confusion matrix is normalized by the number of actual players in that position.
- [Feature importance](feature_importance.md) measures the loss in validation macro-F1 after shuffling individual features.
- [Full experiment record](combined_comparison.json) contains fold scores, parameters, and the final choice. The [17-trial report](../extended_search/README.md) preserves the earlier stage.

## Reproduce

Prepare the audited FC 25 snapshot using the repository README and install the dependencies in `requirements-xgboost.txt`. Run from this branch's repository root with Python 3.12.

```powershell
.\.venv\Scripts\python.exe -m models.batched_tree_search --model xgboost
.\.venv\Scripts\python.exe -m models.batched_tree_report --model xgboost
.\.venv\Scripts\python.exe -m models.frozen_tree --model xgboost --feature-importance
```

Run the command below to refit this frozen configuration on the full development set and evaluate the shared holdout. See the [study guide](../../../reports/progress/README.md) for the recorded results. It saves accuracy, macro-F1, per-class results, a confusion matrix and player-level predictions under `results/xgboost/held_out/`.

```powershell
.\.venv\Scripts\python.exe -m models.frozen_tree --model xgboost --held-out
```
