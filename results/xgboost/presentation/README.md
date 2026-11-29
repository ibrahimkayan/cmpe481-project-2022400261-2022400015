# XGBoost progress results

XGBoost grows trees in successive boosting rounds to reduce multiclass prediction loss. We compared a baseline, two depth limits, a lower learning rate with more rounds, and balanced sample weights computed from the training labels in each fold.

The pipeline used the same 35 raw features and five stratified development folds as Random Forest. Preferred foot was one-hot encoded within each training fold. The 12 position labels were mapped to integer indices and converted back to position codes for scoring. Each of the 13,736 development players contributed one validation prediction. The 2,425 held-out players are reserved for the final comparison.

| Configuration | Mean macro-F1 | Fold SD | Mean accuracy |
| --- | ---: | ---: | ---: |
| Baseline | 0.5938 | 0.0121 | 74.02% |
| Maximum depth 4 | 0.5980 | 0.0117 | 74.07% |
| Maximum depth 8 | 0.5981 | 0.0129 | 74.29% |
| Lower rate, 200 rounds | 0.5999 | 0.0090 | 74.53% |
| Balanced training weights | 0.5997 | 0.0118 | 73.84% |

**Selected by mean validation macro-F1:** Lower rate, 200 rounds. It used 200 boosting rounds, a learning rate of 0.1, and maximum depth 6. The configuration scores are close. Fold SD describes variation across the five folds.

## Errors and role overlap

- Left-winger recall was 6.6% and right-winger recall was 7.6%. The row-normalized confusion matrix shows where these predictions went.
- 359 wingers were predicted as wide midfielders. In 213 of those cases, the predicted role was listed as an alternative for the player.
- **1,952 of 3,499 primary-position errors (55.8%)** matched a listed alternative. The [diagnostic table](alternative_position_diagnostic.csv) breaks these down by actual position and order in the source list. It uses alternatives after prediction. The exact primary position defines the main scores.

See the [configuration chart](configuration_comparison.png), [confusion matrix](validation_confusion_matrix.png), and [per-class metrics](per_class_metrics.csv). The [model comparison record](../tuning/comparison.json) contains each configuration's parameters and fold results.

## Reproduce

Prepare FC 25 using the project README. From the project root, install the packages in `requirements-xgboost.txt`, then run the baseline, tuning, and report modules from the project Python environment.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-xgboost.txt
.\.venv\Scripts\python.exe -m models.xgboost_classifier
.\.venv\Scripts\python.exe -m models.xgboost_classifier --tune
.\.venv\Scripts\python.exe -m models.xgboost_report
```
