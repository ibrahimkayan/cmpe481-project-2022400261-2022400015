# XGBoost and Random Forest comparison

Both sets of out-of-fold predictions cover the same 13,736 development players, folds, and primary labels. The two data checksums match. The 2,425 test players are reserved for final evaluation.

| Fold | Random Forest macro-F1 | XGBoost macro-F1 | XGBoost minus Random Forest |
| --- | ---: | ---: | ---: |
| 1 | 0.5761 | 0.5934 | +0.0173 |
| 2 | 0.5732 | 0.5917 | +0.0185 |
| 3 | 0.5813 | 0.5962 | +0.0149 |
| 4 | 0.5877 | 0.6131 | +0.0254 |
| 5 | 0.5796 | 0.6049 | +0.0253 |
| **Mean** | **0.5796** | **0.5999** | **+0.0203** |

Mean fold accuracy was **74.08%** for Random Forest and **74.53%** for XGBoost. XGBoost was correct on 698 players that Random Forest missed, and Random Forest was correct on 636 that XGBoost missed.

### Position-level trade-offs

| Actual position | RF precision | XGBoost precision | RF recall | XGBoost recall |
| --- | ---: | ---: | ---: | ---: |
| LW | 30.0% | 19.0% | 3.1% | 6.6% |
| RW | 22.2% | 21.5% | 3.3% | 7.6% |
| LM | 34.0% | 35.1% | 36.5% | 37.2% |
| RM | 30.6% | 34.0% | 21.3% | 30.4% |
| GK | 100.0% | 100.0% | 100.0% | 100.0% |

Both models correctly identified all development goalkeepers. On the **12,192 actual outfield players** alone, pooled macro-F1 across the 11 outfield classes was **0.5414** for Random Forest and **0.5635** for XGBoost. A goalkeeper prediction for an outfield player still counts as an error. This supplemental pooled calculation has a different set of classes and should be reported separately from the five-fold headline scores.

### How to explain the result

Random Forest averages predictions from trees trained on samples of the training data with randomized feature choices. XGBoost adds trees in successive rounds to reduce multiclass prediction loss. Both used identical raw features and training/validation assignments here. [Random Forest documentation](https://scikit-learn.org/stable/modules/ensemble.html#random-forests) and [boosted trees documentation](https://xgboost.readthedocs.io/en/stable/tutorials/model.html).

The slower XGBoost configuration had the highest mean macro-F1 of the five tested settings, **0.5999** versus **0.5997** for the balanced configuration. Depth, the paired learning-rate/round-count change, and sample weights were tested. The learning-rate and round changes were made together, so their individual effects remain unresolved. The balanced configuration had higher right-winger recall (12.5% versus 7.6%) and lower overall accuracy. Selection used mean macro-F1 across all 12 labels.

The EDA showed overlapping crossing and dribbling distributions for wide midfielders and wingers. Their confusion persists in both models. In a post-prediction check, **1,925** Random Forest errors and **1,952** XGBoost errors matched an alternative listed for the player. The exact primary position still defines the main score. Comparing these development results identifies where performance differs under the shared protocol. The held-out test will provide the final model comparison.

Source files are the [XGBoost experiment record](../tuning/comparison.json) and [selected validation predictions](../tuning/selected_validation_predictions.csv), plus the [Random Forest baseline and predictions at commit 7c8f19e](https://github.com/ibrahimkayan/cmpe481-project-2022400261-2022400015/tree/7c8f19e59768c78b38099a42e76aa29df4cb199b/results/random_forest).
