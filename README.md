# CMPE 481 · Football player position classification

Term project by İbrahim Kayan and Muhammet Sami Çakmak. The task is to predict a player's recorded **primary position in EA Sports FC 25** from their skill ratings and profile. The project uses 12 fixed position labels and one shared set of player assignments for every classifier.

## Quick start

Clone the private repository after accepting the GitHub invitation. On Windows, run the following commands in PowerShell.

```powershell
git clone https://github.com/ibrahimkayan/cmpe481-project-2022400261-2022400015.git
cd cmpe481-project-2022400261-2022400015
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts\download_data.py
.\.venv\Scripts\python.exe scripts\prepare_data.py
.\.venv\Scripts\python.exe -m project_data
```

If the Windows launcher cannot find an already installed Python 3.12, create the environment using the full path to its `python.exe`. For a standard per-user installation, that is `& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv`. In VS Code, select the interpreter in `.venv`. The requirements file pins the tested data and evaluation packages.

## Dataset and target

The source is Davis Nyagami's [EA SPORTS FC 25 Database, Ratings and Stats](https://www.kaggle.com/datasets/nyagami/ea-sports-fc-25-database-ratings-and-stats), an export from EA's public ratings site. Use the men's file, [`male_players.csv`](https://www.kaggle.com/api/v1/datasets/download/nyagami/ea-sports-fc-25-database-ratings-and-stats/male_players.csv). The download script saves it locally as `Dataset/FIFA25/nyagami-male_players.csv` and verifies its SHA-256. If Kaggle prompts for sign-in, download the same file from the listing, save it at that path, and rerun the download script to verify it.

The [dataset audit](Dataset/FIFA25/nyagami_source_and_audit.json) records the publisher, original URL, SHA-256, allowed source features, and class counts. The verified snapshot has **16,161 unique players and 58 raw columns**. The `Position` column supplies the exact primary role for each player. Secondary positions are omitted from both the target and the inputs. The task measures agreement with EA's in-game labels and ratings.

| Code | Primary position | Players | Held-out test |
| --- | --- | ---: | ---: |
| CAM | Central attacking midfielder | 961 | 144 |
| CB | Center back | 2,924 | 439 |
| CDM | Central defensive midfielder | 1,330 | 200 |
| CM | Central midfielder | 1,890 | 284 |
| GK | Goalkeeper | 1,816 | 272 |
| LB | Left back | 1,214 | 182 |
| LM | Left midfielder | 968 | 145 |
| LW | Left winger | 341 | 51 |
| RB | Right back | 1,281 | 192 |
| RM | Right midfielder | 896 | 134 |
| RW | Right winger | 357 | 54 |
| ST | Striker | 2,183 | 328 |
| | **Total** | **16,161** | **2,425** |

### Prepared features

[`prepare_data.py`](scripts/prepare_data.py) verifies the original checksum and writes `Dataset/prepared/fc25_players.csv`. It extracts the EA player ID from the profile URL, preserves the primary position, parses height and weight in centimeters and kilograms, and validates the class counts. The result has **35 complete inputs**, plus `player_id` for joins and `position` for the labels.

| Input group | Prepared columns |
| --- | --- |
| Movement | `acceleration`, `sprint_speed`, `agility`, `balance`, `reactions` |
| Scoring and attack | `attacking_positioning`, `finishing`, `shot_power`, `long_shots`, `volleys`, `penalties`, `heading_accuracy` |
| Passing and ball control | `vision`, `crossing`, `free_kick_accuracy`, `short_passing`, `long_passing`, `curve`, `dribbling`, `ball_control`, `composure` |
| Defense and physical skills | `interceptions`, `def_awareness`, `standing_tackle`, `sliding_tackle`, `jumping`, `stamina`, `strength`, `aggression` |
| Player profile | `age`, `height_cm`, `weight_kg`, `preferred_foot`, `weak_foot`, `skill_moves` |

The 29 skill ratings are numeric. `preferred_foot` is the only categorical input; `weak_foot` and `skill_moves` are ordinal ratings from 1 to 5. The source column `Positioning` is a numeric attacking skill rating and is saved as `attacking_positioning` to distinguish it from the target. The feature allowlist excludes names, URLs, ranks, overall and aggregate ratings, club and national information, alternate positions, and the five goalkeeper-specific ratings, which are missing for outfield players.

## Shared split and evaluation

[`Dataset/splits.csv`](Dataset/splits.csv) assigns each player to one partition. The shuffled, stratified 15% test split and five shuffled development folds use seed `42`. Files are sorted by ID so they are easy to compare. The assignments are joined by ID.

| Partition | Players | Use |
| --- | ---: | --- |
| Development | 13,736 | Five-fold training and validation |
| Test | 2,425 | Final comparison after settings are fixed |

For fold `k`, use the development players with `cv_fold=k` for validation and the remaining development players for training. The five validation sizes are 2,748, 2,747, 2,747, 2,747, and 2,747. Test rows have a blank fold number. Every partition contains every position.

Use the helpers from the project folder so all methods see the same features and labels.

```python
from evaluation import evaluate_predictions
from project_data import CATEGORICAL_FEATURES, POSITION_LABELS, load_fold

train, validation = load_fold(1)
# Fit your preprocessing and model on train.X and train.y.
# Predict on validation.X in row order, then call:
# scores = evaluate_predictions(validation.y, predictions)
```

For a neural network, use `POSITION_LABELS` to encode class indices and convert predictions back to position codes before scoring. Fit scaling, category encoding, or class weighting using the training rows of each fold. Run all five folds and report mean and standard deviation of **macro-F1**, along with accuracy and per-class results. The shared evaluator uses the same label order for the confusion matrix, with actual classes on rows and predicted classes on columns.

Use `load_development()` to fit with all development players once settings are fixed. Use `load_test()` for the final evaluation. Reuse the tracked split in normal development. To verify the split can be reproduced, run `.\.venv\Scripts\python.exe scripts\create_splits.py`. The script checks an existing assignment file against its regenerated result.

## Exploratory data analysis

The [shared EDA notebook](notebooks/exploratory_data_analysis.ipynb) examines class balance, preferred foot and skill overlap using the development players. Complete the quick start, then install the [optional EDA dependencies](requirements-eda.txt).

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-eda.txt
```

Open the notebook with the `.venv` interpreter in VS Code and run all cells to generate the figures in `results/eda/`.

## Working together

The shared branch contains all seven model implementations, development records, and held-out evaluations. The raw download, prepared input table, and Python environment are local. The tracked evaluation predictions, experiment settings, and dependency files document how to reproduce the results.

## Final results and presentation materials

- [Final presentation (PDF)](reports/final/CMPE481_Final_Presentation.pdf)
- [Seven-method evaluation](reports/final/seven_method_evaluation.md) and [comparison CSV](reports/final/seven_method_comparison.csv)
- [Feature-importance tables and methodology from slides 12–13](reports/final/feature_importance.md)

After the dataset quick start, install the reporting dependencies and regenerate the seven-method evaluation from the saved predictions.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-eda.txt
.\.venv\Scripts\python.exe -m models.project_evaluation_report --final
```

Tabular ResNet's [classifier](models/resnet/classifier.py), [frozen search plan](results/resnet/final_search/search_plan.json),
[validation results](results/resnet/final_search/comparison.json), and [test predictions](results/resnet/held_out/predictions.csv)
document the seventh run. The [ResNet and activation notes](reports/progress/resnet_and_activations.md) describe the architecture and search.

## Progress presentation results

The [six-method evaluation](reports/progress/six_method_evaluation.md) compares the shared development and held-out results. Each test row matches its primary-position and any-listed-position metrics to the same saved predictions. The report also preserves the original published scores and explains where a frozen replay differed. The [comparison CSV](reports/progress/six_method_comparison.csv) contains the full-precision values.

Start with the [study guide](reports/progress/README.md) and the [six-method study notes](reports/progress/findings.md). They link to each implementation, tuning record, per-class report, and figure, as well as earlier analyses.

Install the optional dependencies for the methods you want to run.

- [Logistic Regression](requirements-logistic-regression.txt) and [RBF SVM](requirements-svm.txt)
- [Random Forest reporting](requirements-eda.txt) and [XGBoost](requirements-xgboost.txt)
- [MLP](requirements-mlp.txt), [FT-Transformer](requirements-ft-transformer.txt), and [Tabular ResNet](requirements-resnet.txt)

With the reporting dependencies installed, regenerate the six-method progress comparison from the saved test records with `python -m models.project_evaluation_report` in the project environment after preparing the audited dataset.
