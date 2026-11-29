# XGBoost feature importance

We shuffled one input at a time on each development validation fold using the frozen model for that fold. Training inputs and model settings stayed fixed. We measured the drop in macro-F1 from the original predictions, averaging 3 shuffles within each fold and then taking the mean across the five folds. The same shuffle seeds were used for both tree models. All 35 inputs were tested before encoding, including preferred foot as a single feature.

| Feature | Mean macro-F1 drop | Fold SD |
| --- | ---: | ---: |
| crossing | +0.1010 | 0.0063 |
| preferred foot | +0.0814 | 0.0056 |
| skill moves | +0.0647 | 0.0101 |
| def awareness | +0.0505 | 0.0016 |
| long passing | +0.0385 | 0.0021 |
| sliding tackle | +0.0370 | 0.0040 |
| vision | +0.0265 | 0.0039 |
| interceptions | +0.0248 | 0.0063 |

A larger positive drop means the chosen model relied more on that input in this dataset. Correlated skills can substitute for each other, and shuffling may create unusual skill combinations. These scores describe the model's reliance on features and can vary by dataset and classifier.

See the [full ranking](feature_importance.csv) and the [presentation figure](feature_importance.png). This analysis took place after selection and did not feed into tuning.
