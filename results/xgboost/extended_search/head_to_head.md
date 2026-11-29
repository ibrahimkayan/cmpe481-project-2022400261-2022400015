# Expanded Random Forest and XGBoost comparison

These results replace the **initial comparison for the progress presentation**. Both methods retain all five original configurations and add 12 planned trials, for 17 configurations and 85 fits per method. The selected models use the highest mean development macro-F1. Both methods used identical prepared inputs, all 12 primary labels, and the same folds.

| Method | Initial macro-F1 | Expanded macro-F1 ± fold SD | Initial accuracy | Expanded accuracy |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 0.5796 | 0.5949 ± 0.0035 | 74.08% | 73.48% |
| XGBoost | 0.5999 | 0.6121 ± 0.0068 | 74.53% | 73.94% |

Both selections gained macro-F1 with slightly lower accuracy than their initial winners. The selected Random Forest uses balanced class weights, 200 trees, and considers 35% of encoded input features at each split. The selected XGBoost uses balanced training sample weights, 300 rounds, a 0.05 learning rate, depth 4, 85% row sampling, and 80% feature sampling. These configurations change several settings together. The full experiment records preserve the individual trials.

## Paired development results

Each pair of predictions was joined by player ID, validation fold, and actual position. One pair exists for each of the 13,736 development players.

| Validation fold | Random Forest macro-F1 | XGBoost macro-F1 | XGBoost minus RF |
| --- | ---: | ---: | ---: |
| 1 | 0.5896 | 0.6008 | +0.0112 |
| 2 | 0.5933 | 0.6131 | +0.0198 |
| 3 | 0.5970 | 0.6114 | +0.0144 |
| 4 | 0.5985 | 0.6184 | +0.0199 |
| 5 | 0.5958 | 0.6165 | +0.0207 |

On the 12,192 actual outfield players, pooled macro-F1 across the 11 outfield classes is **0.5585** for Random Forest and **0.5769** for XGBoost. This is a supplementary metric based on pooled predictions. A goalkeeper prediction for an actual outfield player would still count as an error.

| Position | Players | RF precision | XGBoost precision | RF recall | XGBoost recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| LW | 290 | 19.6% | 17.1% | 9.3% | 22.1% |
| RW | 303 | 16.7% | 19.3% | 8.3% | 23.1% |
| LM | 823 | 32.4% | 33.4% | 35.6% | 23.7% |
| RM | 762 | 32.3% | 32.2% | 26.9% | 26.0% |

XGBoost identified **134 of 593** wingers as their exact primary position. Random Forest identified **52 of 593**. Precision remains low. Use the confusion matrices to show which neighboring positions are confused.

## Alternative-position diagnostic

| Method | Errors matching a listed alternative / all exact-position errors | Share |
| --- | ---: | ---: |
| Random Forest | 1,975 / 3,643 | 54.2% |
| XGBoost | 1,949 / 3,579 | 54.5% |

The alternative list was joined after prediction. Its matches reveal overlap between recorded roles. The main results still score the exact primary position. Since the five development folds guided selection, the held-out test remains the final comparison after all six models are fixed.

## Sources

- [XGBoost expanded report](README.md), [configuration record](combined_comparison.json), and [validation predictions](selected_validation_predictions.csv).
- Random Forest commit 1454de34cf44f8731ea42781feebc7ecf0126a74. On the Random Forest branch, the corresponding files are in results/random_forest/extended_search/.
