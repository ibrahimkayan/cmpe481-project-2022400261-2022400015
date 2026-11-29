# Random Forest progress results

These are **development cross-validation results**. Each of the 13,736 development players was predicted by a model trained on the other four folds. The same 35 inputs and five folds were used throughout. The 2,425 held-out players are reserved for the final comparison.

All forests used 100 trees and seed 42. We fit preferred-foot encoding inside each training fold and changed one setting per experiment. Mean macro-F1 gives all 12 positions equal weight and was the selection metric.

| Configuration | Mean macro-F1 | Fold SD | Mean accuracy |
| --- | ---: | ---: | ---: |
| Default forest (selected) | 0.5796 | 0.0055 | 74.08% |
| Maximum depth 12 | 0.5707 | 0.0098 | 73.68% |
| Maximum depth 24 | 0.5782 | 0.0094 | 73.77% |
| Minimum leaf size 3 | 0.5753 | 0.0083 | 73.76% |
| Balanced class weights | 0.5773 | 0.0082 | 73.50% |

The most-frequent-class reference scored 0.0255 mean macro-F1 and 18.09% mean accuracy.

## Findings to explain

1. **Default forest had the highest observed mean macro-F1.** The configuration scores are close. The fold standard deviation describes variation across the folds and gives no significance test for differences.
2. **Overall accuracy hides the weakest positions.** The selected forest correctly predicted 9 of 290 left wingers and 10 of 303 right wingers. Of the 593 wingers, 351 were predicted as left or right midfielders. This is consistent with the crossing and dribbling overlap in the [EDA](../../eda/nearby_position_skills.png).
3. **Class weighting had mixed effects.** Right-winger recall rose from 3.3% to 6.3%. Left-winger recall moved from 3.1% to 1.7%. The weighted configuration's mean macro-F1 was 0.5773.

Use the [configuration chart](configuration_comparison.png) for model selection and the [confusion matrix](validation_confusion_matrix.png) for the error analysis. The matrix percentages are normalized within each actual position. Diagonal cells show recall. The [per-class table](per_class_metrics.csv) and [full experiment record](../tuning/comparison.json) give exact values.

## Alternative-position diagnostic

Join the saved development predictions to the source's `Alternative positions` field by player ID. **1,925 of 3,561 primary-position errors (54.1%)** matched a listed alternative. This includes **212 of 351** winger-to-wide-midfielder errors. Of the errors, 3,256 had at least one listed alternative.

| Source list slot | Errors with this slot available | Matches to this slot |
| --- | ---: | ---: |
| First alternative | 3,256 | 1,521 |
| Second alternative | 1,744 | 361 |
| Third alternative | 417 | 43 |

The slot numbers describe the order in the CSV. The source gives no preference ranking, and many players have fewer than three alternatives. Counting the primary and any listed alternative together gives **12,100 of 13,736** development predictions (88.1%). This is a separate diagnostic for role overlap. Exact primary-position macro-F1 and accuracy remain the comparison metrics. See the [per-position diagnostic](alternative_position_diagnostic.csv) for the full counts.

## Reproduce

From the project root, in the Python environment with the prepared dataset:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-eda.txt
.\.venv\Scripts\python.exe -m models.random_forest.classifier
.\.venv\Scripts\python.exe -m models.random_forest.tuning
.\.venv\Scripts\python.exe -m models.random_forest.report
```
