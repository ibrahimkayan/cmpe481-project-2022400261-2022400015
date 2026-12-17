# Feature importance in the final presentation

Slides 12 and 13 use the six classifiers from the progress comparison. Tabular ResNet was added later. The tables below preserve the aggregate values from the PowerPoint slide notes and the precision recorded there. [Final presentation PDF](../../../CMPE481_Final_Presentation.pdf)

## How the drops were measured

On each of the five development folds, the trained classifier scores the original validation rows and then scores the same rows after shuffling the values of one input across players. The recorded labels and other inputs stay fixed. Subtract the shuffled F1 from the original F1, then average three shuffles per input within each fold and average across folds. Shuffling acts on raw columns before preprocessing and uses seed 481 plus the fold number, drawing permutations in the canonical feature order. The six inputs came from the tree permutation results and the exploratory analysis of wide roles.

The Random Forest and XGBoost rows match their saved development permutation records. Logistic Regression, RBF SVM, MLP, and FT-Transformer were refit with the selected settings on the training partition of each development fold. FT-Transformer reused the chosen epoch saved for each fold. The per-position averages also combine the six models with equal weight. [Canonical development folds](../../Dataset/splits.csv) · [Random Forest permutations](../../results/random_forest/final_search/feature_importance.csv) · [XGBoost permutations](../../results/xgboost/final_search/feature_importance.csv)

## Mean validation macro-F1 drop by model

The values are absolute changes on the 0–1 F1 scale.

| Model | Crossing | Preferred foot | Defensive awareness | Heading accuracy | Dribbling | Skill moves |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.133875 | 0.080937 | 0.060886 | 0.039170 | 0.037460 | 0.010645 |
| RBF SVM | 0.118675 | 0.083081 | 0.048960 | 0.022844 | 0.028896 | 0.006485 |
| Random Forest | 0.078841 | 0.083965 | 0.020387 | 0.020116 | 0.006972 | 0.017973 |
| XGBoost | 0.100999 | 0.081417 | 0.050515 | 0.021055 | 0.005376 | 0.064655 |
| MLP | 0.135935 | 0.088321 | 0.035567 | 0.016258 | 0.027031 | 0.010245 |
| FT-Transformer | 0.118020 | 0.083069 | 0.024826 | 0.011561 | 0.021632 | 0.008816 |

## Mean validation F1 drop by primary position

The values are F1 points on a 0–100 scale. A negative value means F1 rose after shuffling. Averaging a feature column across its 12 positions and dividing by 100 recovers the average macro-F1 drop across the six models, up to rounding.

| Position | Crossing | Preferred foot | Defensive awareness | Heading accuracy | Dribbling | Skill moves |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GK | 1.7536 | 0.0018 | 0.0991 | 0.0072 | 0.0342 | 7.6371 |
| LB | 19.5488 | 55.9419 | 4.0546 | 2.2681 | 0.8296 | 0.8735 |
| CB | 7.5589 | 0.0296 | 5.5609 | 6.1037 | 1.7739 | 0.6282 |
| RB | 31.1949 | 28.2639 | 4.7904 | 2.2073 | 1.9377 | 1.1275 |
| CDM | 15.1602 | 1.0177 | 16.4016 | 4.9911 | 2.4546 | 0.6305 |
| CM | 8.8844 | 0.4493 | 7.3654 | 0.6872 | 2.1310 | 1.3833 |
| CAM | 10.4912 | 0.3266 | 3.0307 | 1.5734 | 3.0194 | 3.5587 |
| LM | 9.7735 | 1.9683 | -1.6220 | 1.1741 | 3.1718 | 2.8740 |
| RM | 8.8123 | 2.5477 | -2.1080 | 0.5079 | 1.2320 | 2.7427 |
| LW | 5.9989 | 3.4209 | 3.0267 | 1.7506 | 3.2862 | 0.6664 |
| RW | 8.8318 | 6.1118 | 4.7457 | 1.4520 | 2.8012 | 0.6228 |
| ST | 9.2605 | 0.0786 | 2.8831 | 3.4783 | 2.8021 | 1.0187 |

The largest crossing drop was for right backs at **31.2 F1 points**. The largest preferred-foot drop was for left backs at **55.9 F1 points**. The drops measure the fitted models' sensitivity to shuffling these inputs on development data. Correlated features can affect how large a drop appears.
