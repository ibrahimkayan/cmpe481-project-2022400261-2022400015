# Progress presentation study notes

## What we predict

The task is to predict a player's recorded primary EA Sports FC 25 position from 35 input features. We use all 12 primary position labels, including left and right variants such as LB/RB and LW/RW. The final snapshot contains 16,161 players. The progress setup uses FC 25 and 12 classes, replacing the FC 22 and four-class starting point in the proposal. [Dataset and target](../../README.md#dataset-and-target)

We excluded the player ID, the position label, alternative positions, aggregate ratings and goalkeeper-specific columns from the inputs. The ID joins each player to a saved partition. Preferred foot is a categorical input and is one-hot encoded using each training fold. The other 34 inputs go directly to the tree models. [Preparation and features](../../README.md#prepared-features)

## How we trained and selected

We reserved 2,425 players for final evaluation. We split the other 13,736 into five stratified development folds. Each configuration was trained five times, using four folds to train and the remaining fold to validate each time. This produced one validation prediction per development player for each candidate. We used the same folds for both models. [Shared split and evaluation](../../README.md#shared-split-and-evaluation)

- **Random Forest** trains trees on bootstrap samples, considering a random subset of features at each split. The trees contribute to the combined prediction. The winner uses 200 trees, depth at most 18, a feature fraction of 0.25 at each split, and balanced class weights. [Random Forest report](../../results/random_forest/final_search/README.md)
- **XGBoost** adds trees sequentially to improve the current ensemble. The winner uses 300 boosting rounds, depth at most 4, a learning rate of 0.05, 75% row sampling, 70% feature sampling per tree, and balanced training sample weights. [XGBoost report](../../results/xgboost/final_search/README.md)

A majority-class predictor gave **0.0255 macro-F1 and 18.09% accuracy** on the same development folds. We chose candidates by mean macro-F1 because each of the 12 classes gets equal weight in that metric. Accuracy gives each player equal weight, so more common positions contribute more. Fold standard deviation shows how the scores varied across the five folds. [Majority baseline](../../results/random_forest/baseline/summary.json)

### Why we stopped at 41 configurations

Each method used five initial configurations, twelve follow-ups and three further batches of eight. We set a 0.003 macro-F1 gain threshold over the most recent two batches and a cap of 50 total configurations. At 33 configurations both models still cleared the threshold. The third new batch produced no higher score for either model, bringing the two-batch gains down to 0.000096 for Random Forest and 0.000236 for XGBoost. Both searches then stopped at 41. The threshold set the tuning budget in terms of practical gains. [Random Forest tuning curve](../../results/random_forest/final_search/search_progress.png) · [XGBoost tuning curve](../../results/xgboost/final_search/search_progress.png)

## Results to show

| Method | Mean validation macro-F1 | Fold SD | Mean validation accuracy |
| --- | ---: | ---: | ---: |
| Random Forest | 0.5993 | 0.0064 | 73.44% |
| XGBoost | 0.6174 | 0.0081 | 74.19% |

XGBoost scored 0.0181 higher in mean macro-F1 and led on all five shared folds. It also led when we averaged pooled per-class F1 across the 11 outfield positions (0.5827 versus 0.5632). These comparisons describe performance on the development data used for selection. Use the [held-out report](held_out_findings.md) for the test results. [Paired comparison](../../results/xgboost/final_search/head_to_head.md)

### Why winger errors matter

By pooling development predictions, Random Forest recalled **12.1% of left wingers and 12.9% of right wingers**, and XGBoost recalled **23.8% and 25.4%**. Recall is the share of actual players in a position that the model correctly predicts. In a row-normalized confusion matrix, these are the values on the diagonal. [Random Forest confusion matrix](../../results/random_forest/final_search/validation_confusion_matrix.png) · [XGBoost confusion matrix](../../results/xgboost/final_search/validation_confusion_matrix.png)

When Random Forest predicted a winger as LM or RM, **202 of 317** predictions matched a listed alternative for that player. For XGBoost, the count was **141 of 237**. This is evidence that some errors involve plausible adjacent roles. All metrics use the primary position. [Random Forest alternative counts](../../results/random_forest/final_search/alternative_position_diagnostic.csv) · [XGBoost alternative counts](../../results/xgboost/final_search/alternative_position_diagnostic.csv)

### Which inputs the models relied on

We shuffled one validation input at a time and measured the macro-F1 drop, repeating the shuffle three times per fold. Crossing and preferred foot were the top two features for both models. Random Forest lost 0.0840 macro-F1 when preferred foot was shuffled and 0.0788 for crossing. XGBoost lost 0.1010 for crossing and 0.0814 for preferred foot. The rankings describe how these fitted models use the FC 25 inputs. Correlated features can share information. [Random Forest rankings](../../results/random_forest/final_search/feature_importance.md) · [XGBoost rankings](../../results/xgboost/final_search/feature_importance.md)

## First study pass

1. Follow a single player's path from the prepared table to a training or validation fold.
2. Explain how a forest combines trees and how boosting adds them, then connect each final setting to how the model fits.
3. Read the tuning curves at 17, 25, 33 and 41 trials and explain why both searches stopped.
4. Read a winger row in one confusion matrix and explain recall, the alternative-position check, and what the feature importance figure adds.

## FT-Transformer comparison

The FT-Transformer learns a token for each feature and uses attention within a player row. A 12-class head reads the classification token. Each candidate first used an inner validation subset to choose the number of epochs, then retrained on the full outer training portion before scoring the shared validation fold. The 20 configurations used 100 scored fold refits. The last two batches added **0.0018** mean macro-F1 and the search reached its 20-trial cap. [Development report](../../results/ft_transformer/final_search/README.md) · [Learning curves](../../results/ft_transformer/final_search/learning_curves.png)

The selected compact model scored **0.5936** mean validation macro-F1. We fixed **18 epochs** from development and refit on all 13,736 development players. Its held-out macro-F1 was **0.6091**, its primary accuracy was **73.86%**, and accepting listed alternatives yielded **88.41%**. [FT-Transformer held-out report](../../results/ft_transformer/held_out/README.md) · [Three-method table](three_method_comparison.csv)

Look at the winger rows with both recall and precision in view. The proportion of actual wingers recovered and the reliability of a winger prediction answer different questions. [FT-Transformer test class metrics](../../results/ft_transformer/held_out/per_class_metrics.csv)
