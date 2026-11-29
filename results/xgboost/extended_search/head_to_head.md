# Expanded Random Forest and XGBoost comparison

These results replace the **initial comparison for the progress presentation**. Both methods retain all five original configurations and add 12 planned trials, for 17 configurations and 85 fits per method. The selected models use the highest mean development macro-F1. Both methods used identical prepared inputs, all 12 primary labels, and the same folds.

| Method | Initial macro-F1 | Expanded macro-F1 ± fold SD | Initial accuracy | Expanded accuracy |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 0.5796 | 0.5949 ± 0.0035 | 74.08% | 73.48% |
| XGBoost | 0.5999 | 0.6121 ± 0.0068 | 74.53% | 73.94% |

Both selections gained macro-F1 with slightly lower accuracy than their initial winners. The selected Random Forest uses balanced class weights, 200 trees, and considers 35% of encoded input features at each split. The selected XGBoost uses balanced training sample weights, 300 rounds, a 0.05 learning rate, depth 4, 85% row sampling, and 80% feature sampling. These configurations change several settings together. The full experiment records preserve the individual trials.

## How to explain the 5 + 12 search

1. **Initial search.** We ran one baseline and four targeted variants per method to establish the first comparison.
2. **Expanded search.** After reviewing those five runs, we fixed 12 additional configurations per method before fitting them. The Random Forest search expanded tree count, features considered per split, and combinations with class weighting. The XGBoost search expanded learning-rate and round-count pairs, depth, regularization, and sampling.
3. **Selection.** Each configuration used the same five development folds. We selected the highest mean macro-F1 across **all 17** for each method. Accuracy, class-level precision and recall, and the confusion matrices describe the trade-offs. We reserve the test set for the final comparison.

> We first evaluated five configurations per method, then planned twelve more based on what we learned. Every configuration used the same validation players and the same selection metric. We selected the highest mean macro-F1 because it averages performance equally across the twelve positions.

The expanded search covers the tested settings. It gives no guarantee of a global optimum. Fold standard deviation describes variation across folds, and the held-out test will provide the final comparison.

![Initial and expanded macro-F1 and winger recall for both models](expanded_search_comparison.png)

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

## Connect the results to the EDA

The development EDA showed overlap in crossing and dribbling ratings between wide midfielders and wingers. The confusion matrices show this pattern in both models. The expanded models identify more wingers, but their low winger precision shows how often they assign those labels to players with other primary positions. The alternative-position diagnostic adds context for some mistakes without changing the target or the main metrics. These checks describe the observed errors; the results do not isolate the causal effect of an individual skill rating.

## Reproduction note

The expanded search reads the committed initial score records and predictions. To rerun those initial fits, use a separate checkout, since the fit times in regenerated records change the archive checksum. To regenerate the paired figure from this checkout, run `python -m models.paired_tree_figure` in the project environment. It reads both 17-trial records from the results directories.

## Sources

- [XGBoost expanded report](README.md), [configuration record](combined_comparison.json), and [validation predictions](selected_validation_predictions.csv).
- [Random Forest expanded report](../../random_forest/extended_search/README.md), [configuration record](../../random_forest/extended_search/combined_comparison.json), and [validation predictions](../../random_forest/extended_search/selected_validation_predictions.csv). These results came from commit 1454de34cf44f8731ea42781feebc7ecf0126a74.
