# Random Forest feature importance

We shuffled one input at a time on each development validation fold using the frozen model for that fold. Training inputs and model settings stayed fixed. We measured the drop in macro-F1 from the original predictions, averaging 3 shuffles within each fold and then taking the mean across the five folds. The same shuffle seeds were used for both tree models. All 35 inputs were tested before encoding, including preferred foot as a single feature.

| Feature | Mean macro-F1 drop | Fold SD |
| --- | ---: | ---: |
| preferred foot | +0.0840 | 0.0051 |
| crossing | +0.0788 | 0.0069 |
| def awareness | +0.0204 | 0.0067 |
| heading accuracy | +0.0201 | 0.0067 |
| skill moves | +0.0180 | 0.0035 |
| sliding tackle | +0.0179 | 0.0050 |
| sprint speed | +0.0178 | 0.0039 |
| long passing | +0.0167 | 0.0063 |

A larger positive drop means the chosen model relied more on that input in this dataset. Correlated skills can substitute for each other, and shuffling may create unusual skill combinations. These scores describe the model's reliance on features and can vary by dataset and classifier.

See the [full ranking](feature_importance.csv) and the [presentation figure](feature_importance.png). This analysis took place after selection and did not feed into tuning.
