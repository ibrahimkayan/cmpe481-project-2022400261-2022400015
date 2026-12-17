# Dataset attribution

The source is Davis Nyagami's Kaggle dataset **EA SPORTS FC 25 DATABASE, RATINGS AND STATS**. The upstream data are EA Sports FC 25 player ratings. Kaggle identifies the dataset license as Apache 2.0. [Kaggle dataset and license](https://www.kaggle.com/datasets/nyagami/ea-sports-fc-25-database-ratings-and-stats) · [License text](LICENSE.txt)

- [Source CSV](nyagami-male_players.csv) is the unchanged men's file from the audited snapshot. The source URL and SHA-256 are recorded in the [dataset audit](nyagami_source_and_audit.json).
- [Prepared CSV](../prepared/fc25_players.csv) was produced by the project. It extracts the numeric player ID, retains the recorded primary position, selects 35 features, and converts height and weight to numeric units. [Preparation script](../../scripts/prepare_data.py)
- [Split assignments](../splits.csv) record the project's holdout and five development folds by player ID.
