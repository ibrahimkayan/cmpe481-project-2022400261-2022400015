# Six-method study notes

## The prediction task

Each row describes one FC 25 player. The model predicts one of **12 recorded primary positions** from **35 inputs**. The source snapshot has **16,161 players**. This is the FC 25 experiment that followed the initial FC 22 proposal. The feature list excludes player IDs, recorded positions, alternative roles, aggregate ratings, and goalkeeper-specific inputs. Player IDs join the split and prediction records. Alternative roles are used to analyze predictions after evaluation. [Dataset and features](../../README.md#dataset-and-target)

The EDA shows that class sizes differ and that the crossing and dribbling distributions overlap for wingers and wide midfielders. That makes a reasonable basis for checking whether the same roles are confused on the holdout. [Class balance](../../results/eda/class_balance.png) · [Overlapping skills](../../results/eda/nearby_position_skills.png)

## One evaluation protocol

The shared split has **13,736 development players** and **2,425 test players**. Each candidate is scored on five stratified development folds. In each fold, model fitting and preprocessing use that fold's training portion. Mean macro-F1 gives each position equal weight in the selection score. Accuracy gives each player equal weight. The majority-class baseline reached **0.0255 macro-F1** and **18.09% accuracy** on the development folds. [Shared split](../../README.md#shared-split-and-evaluation) · [Majority baseline](../../results/random_forest/baseline/summary.json)

Logistic regression, RBF SVM and MLP standardize the numeric inputs and encode preferred foot within the applicable training partition. Random Forest and XGBoost use the unscaled numeric features with a categorical encoding for preferred foot. FT-Transformer standardizes the numeric features before learning numeric tokens and a separate preferred-foot embedding. [Shared linear and MLP preprocessing](../../models/preprocessing.py) · [FT-Transformer development report](../../results/ft_transformer/final_search/README.md)

## How the six methods differ

| Method | How it predicts | What the tuning checked |
| --- | --- | --- |
| Logistic Regression | A regularized multinomial model combines standardized features into a score for each position. | Five C values with balanced weights and five without. The selected setting is C=10 with balanced weights. |
| RBF SVM | A radial kernel models nonlinear boundaries, with pairwise position classifiers contributing votes. | A 30-setting C and gamma grid. The selected setting is C=100 and gamma=0.001 with balanced weights. |
| Random Forest | Independently trained trees combine their predictions. The winner uses 200 trees, a depth limit of 18 and 25% of features as candidates per split. | 41 configurations covering tree count, depth, feature sampling and weights. |
| XGBoost | Each boosting round adds trees that improve the current ensemble. The winner uses 300 rounds, depth 4, 75% row sampling and 70% feature sampling per tree. | 41 configurations covering depth, regularization, weighting and sampling. |
| MLP | Dense layers learn nonlinear combinations of the input features. | 44 configurations; the selected search_24 uses layers of 128 and 64 units, dropout 0.2, L2 regularization and balanced weights. |
| FT-Transformer | Learned feature tokens attend within each player row. A classification token feeds the 12-position output. | 20 configurations; the winner uses width 32, one attention block, four heads and balanced weights. |

The tree-model searches stopped after 41 configurations when the gain over the last two batches fell below **0.003 macro-F1**. The MLP stopped at 44 with **zero** improvement across its last two batches. The FT-Transformer reached its planned 20-configuration cap and added **0.0018** over its last two batches. Logistic regression and SVM completed their predefined grids. [Tuning and recorded gains](six_method_evaluation.md#tuning)

MLP and FT-Transformer both determine when to stop using development data. MLP fits weights on 90% of the supplied development training rows and uses the other 10% for early stopping. FT-Transformer selects epochs on an inner subset, then refits on the full outer training portion. Its final refit runs **18 epochs**, the median selected on the five development folds. [MLP training code](../../models/mlp/classifier.py) · [FT-Transformer learning curves](../../results/ft_transformer/final_search/learning_curves.png)

## How to read the test results

Use the [six-method evaluation](six_method_evaluation.md) for the paired test table. A prediction of LM for a primary LW counts as a primary error. If LM is recorded as an alternative for the same player, it counts as a hit in the supplementary analysis. The two rates therefore answer different questions about one saved prediction.

Read winger recall and precision together. There are **51 primary LWs** and **54 primary RWs** on the holdout. FT-Transformer recovered **21 of 51** left wingers (**41.2% recall**) and had **17.4% precision** for its left-winger predictions. That gives the presentation a concrete example of the difference between finding more of a rare position and making reliable predictions of that position. [Winger metrics for all six](six_method_evaluation.md#winger-performance)

Crossing and preferred foot ranked highest in the Random Forest and XGBoost permutation analyses. Logistic regression has a separate coefficient analysis that shows how standardized inputs contribute to its class scores. Each analysis describes a particular fitted method. [Random Forest importance](../../results/random_forest/final_search/feature_importance.md) · [XGBoost importance](../../results/xgboost/final_search/feature_importance.md) · [Logistic Regression coefficients](../../results/logistic_regression/coefficients/coefficients.png)

The six methods measure agreement with FC 25's recorded roles on one fixed split. Logistic regression, SVM and MLP were replayed to obtain saved per-player predictions. Use the matching primary and any-listed scores in each comparison row. The [original-results table](six_method_evaluation.md#original-published-results-and-replay-provenance) preserves the first scores and documents the replay differences. [Earlier study notes](earlier_method_notes.md)
