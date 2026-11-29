# Random Forest final tuning and development results

We reused the first 17 results (five initial configurations and 12 follow-ups), then trained **24 new configurations** on the same five stratified development folds. All **41 configurations** represent **205 fold fits** in total, including **120 new fits**. Every fit used the shared 35 inputs and 12 primary FC 25 positions. The 2,425 held-out players provide a separate evaluation after configuration selection.

| Selection stage | Configuration | Mean macro-F1 | Fold SD | Mean accuracy |
| --- | --- | ---: | ---: | ---: |
| Initial 5 | initial_baseline | 0.5796 | 0.0055 | 74.08% |
| After 5 + 12 | features035_balanced | 0.5949 | 0.0035 | 73.48% |
| Final development selection | followup_14 | 0.5993 | 0.0064 | 73.44% |

## Why we extended and where we stopped

The first expansion improved macro-F1. We wanted to check whether more settings around the winner would yield a worthwhile gain. Batch 1 varied tree count, feature fraction, depth and minimum leaf size one at a time relative to the 17-trial winner. Batch 2 tested combinations of tree count, feature fraction and depth, plus class weights computed per bootstrap sample. We saved all candidates, including reserve combinations, before fitting. The [frozen plan](search_plan.json) records their full parameters in execution order.

After the first two batches, we stopped when the best mean validation macro-F1 improved by less than **0.003** over the last two batches combined. Additional batches were available up to **50 total configurations**. The best mean macro-F1 gained **+0.000096** across the last two batches, below **0.003**, so we stopped at **41 configurations**. The threshold expresses a practical minimum gain for the tuning budget. Fold SD describes variation across folds. The validation scores guide selection and can be optimistic after a large search.

| Batch | New trials | Total trials | Best in batch | Best so far | Batch gain | Last two batches | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 8 | 25 | 0.5992 | 0.5992 | +0.0043 | Pending | Continue |
| 2 | 8 | 33 | 0.5993 | 0.5993 | +0.0001 | +0.0044 | Continue |
| 3 | 8 | 41 | 0.5989 | 0.5993 | +0.0000 | +0.0001 | Stop below threshold |

## What changed in training and performance

The extra trials retrained a fresh model for each configuration and fold. Encoding and any training weights used the training portion of each fold. The selected configuration changed to **followup_14**, which tested depth 18, 25% features. Mean macro-F1 changed by **+0.0044** and mean accuracy by **-0.04 percentage points** relative to the 17-trial winner. On folds 1 through 5, the macro-F1 changes were +0.0052, +0.0044, -0.0041, +0.0036, +0.0131. Mean macro-F1 gives equal weight to all 12 positions and determined the final selection, with the earliest configuration retained in an exact tie. The highest-accuracy trial, followup_23 (74.17%), scored 0.5928 on macro-F1. The selected trial scored 0.5993 on macro-F1.

| Setting | After 17 trials | Final |
| --- | --- | --- |
| n_estimators | 200 | 200 |
| max_depth | None | 18 |
| max_features | 0.35 | 0.25 |
| min_samples_leaf | 1 | 1 |
| min_samples_split | 2 | 2 |
| class_weight | balanced | balanced |
| random_state | 42 | 42 |

- max_depth sets the maximum depth of each tree.
- max_features changes the fraction of inputs considered at each split.

## Wingers and alternative positions

| Selection | LW precision / recall | RW precision / recall | Wingers predicted LM/RM | Primary-label errors matching an alternative |
| --- | ---: | ---: | ---: | ---: |
| After 17 trials | 19.6% / 9.3% | 16.7% / 8.3% | 344 (221 listed) | 1,975/3,643 (54.2%) |
| Final selection | 19.4% / 12.1% | 21.1% / 12.9% | 317 (202 listed) | 1,964/3,648 (53.8%) |

Alternative positions are an error diagnostic joined after predictions. The reported accuracy and macro-F1 use the first listed position. The per-class table includes the change in precision, recall and F1 from the 17-trial winner. The [alternative-position counts](alternative_position_diagnostic.csv) include matches by slot and actual class.

## Evidence for the presentation

- [Search curve](search_progress.png) and [batch decisions](batch_progress.csv) show the improvement that triggered the stopping rule.
- [Leading configurations](leading_configurations.png) and the [full trial table](comparison.csv) show which configurations were competitive.
- [Validation confusion matrix](validation_confusion_matrix.png), [per-class metrics](per_class_metrics.csv), and [out-of-fold predictions](selected_validation_predictions.csv) support the error analysis. Each row of the confusion matrix is normalized by the number of actual players in that position.
- [Feature importance](feature_importance.md) measures the loss in validation macro-F1 after shuffling individual features.
- [Full experiment record](combined_comparison.json) contains fold scores, parameters, and the final choice. The [17-trial report](../extended_search/README.md) preserves the earlier stage.

## Reproduce

Prepare the audited FC 25 snapshot using the repository README and install the dependencies in `requirements-eda.txt`. Run from this branch's repository root with Python 3.12.

```powershell
.\.venv\Scripts\python.exe -m models.batched_tree_search --model random_forest
.\.venv\Scripts\python.exe -m models.batched_tree_report --model random_forest
.\.venv\Scripts\python.exe -m models.frozen_tree --model random_forest --feature-importance
```

Run the command below to refit this frozen configuration on the full development set and evaluate the shared holdout. See the [study guide](../../../reports/progress/README.md) for the recorded results. It saves accuracy, macro-F1, per-class results, a confusion matrix and player-level predictions under `results/random_forest/held_out/`.

```powershell
.\.venv\Scripts\python.exe -m models.frozen_tree --model random_forest --held-out
```
