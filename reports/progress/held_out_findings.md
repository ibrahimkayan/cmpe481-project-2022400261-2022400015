# Tree models on the shared FC 25 holdout

The [six-method evaluation](six_method_evaluation.md) is the project-wide comparison.

We selected each configuration using the five development folds, then refit it once on all **13,736 development players**. Both frozen models predicted the same **2,425 held-out players**. The models used the same 35 inputs and 12 primary labels. We computed the scores from their saved predictions after joining the recorded labels. The test was run for these two frozen methods before the later methods. Later architecture and tuning decisions use development data.

## Primary-position performance

| Method | CV macro-F1 mean | CV fold SD | Test macro-F1 | CV accuracy mean | Test accuracy | Test exact correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 0.5993 | 0.0064 | 0.6138 | 73.44% | 75.09% | 1,821 |
| XGBoost | 0.6174 | 0.0081 | 0.6222 | 74.19% | 75.26% | 1,825 |

XGBoost minus Random Forest was **+0.0084 macro-F1** on this test split. Macro-F1 gives equal weight to each primary class. CV columns summarize five development folds. Test columns summarize one shared held-out split.

## Supplementary any listed position analysis

Each model still makes one prediction per player. We count a hit if that prediction matches the primary position or any recorded alternative. The hit rate uses all 2,425 test players. The alternative-match rate among primary errors uses only the players whose primary position was predicted incorrectly. Both use the same saved predictions, and the official macro-F1 and accuracy use the primary position.

| Method | Primary accuracy | Any listed position hit rate | Any listed hits | Primary errors matching an alternative |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 75.09% | 88.70% | 2,151/2,425 | 330/604 (54.6%) |
| XGBoost | 75.26% | 89.44% | 2,169/2,425 | 344/600 (57.3%) |

| Method | Primary position | Test players | Exact primary hits (recall) | Primary errors matching an alternative | Any listed hits (rate) |
| --- | --- | ---: | ---: | ---: | ---: |
| Random Forest | LW | 51 | 6 (11.8%) | 26 | 32 (62.7%) |
| Random Forest | RW | 54 | 7 (13.0%) | 23 | 30 (55.6%) |
| XGBoost | LW | 51 | 9 (17.6%) | 17 | 26 (51.0%) |
| XGBoost | RW | 54 | 11 (20.4%) | 21 | 32 (59.3%) |

- Random Forest predicted 59 true wingers as LM or RM. The predicted wide-midfield role was a recorded alternative in 38 of those cases.
- XGBoost predicted 44 true wingers as LM or RM. The predicted wide-midfield role was a recorded alternative in 22 of those cases.

These counts show where the recorded positions overlap. Players with more listed positions have more ways to register a hit. The analysis measures how the existing single predictions agree with a broader label set.

## Evidence and reproduction

- [Comparison CSV](held_out_comparison.csv)
- Random Forest [test metrics](../../results/random_forest/held_out/metrics.json), [predictions](../../results/random_forest/held_out/predictions.csv), [per-position scores](../../results/random_forest/held_out/per_class_metrics.csv), [confusion matrix](../../results/random_forest/held_out/confusion_matrix.png), and [listed-position counts](../../results/random_forest/held_out/alternative_position_diagnostic.csv)
- XGBoost [test metrics](../../results/xgboost/held_out/metrics.json), [predictions](../../results/xgboost/held_out/predictions.csv), [per-position scores](../../results/xgboost/held_out/per_class_metrics.csv), [confusion matrix](../../results/xgboost/held_out/confusion_matrix.png), and [listed-position counts](../../results/xgboost/held_out/alternative_position_diagnostic.csv)

Regenerate the figures and tables from the saved predictions with `python -m models.held_out_tree_report` in the project environment.
