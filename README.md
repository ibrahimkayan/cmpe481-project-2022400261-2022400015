# CMPE 481 final submission

Football player position classification

Muhammet Sami Çakmak (2022400015) and İbrahim Kayan (2022400261)

Open the [final presentation PDF](CMPE481_Final_Presentation.pdf) first. It covers the data, seven classifiers, evaluation and findings. The source and data in this package reproduce the reported comparison from saved predictions.

## What is included

- **Source code** · [Training and evaluation](models/) for all seven models, [dataset scripts](scripts/), [shared loader](project_data.py), [scoring functions](evaluation.py), pinned dependencies, and the [exploratory notebook](notebooks/exploratory_data_analysis.ipynb).
- **Data** · [Exact FC 25 source snapshot](Dataset/FIFA25/nyagami-male_players.csv), [prepared player table](Dataset/prepared/fc25_players.csv), and [shared split assignments](Dataset/splits.csv). The 16,161 rows have 35 selected input features and one of 12 recorded primary positions. The test split has 2,425 players. [Dataset attribution and license](Dataset/FIFA25/NOTICE.md)
- **Result evidence** · [Seven-method evaluation](reports/final/seven_method_evaluation.md), [comparison CSV](reports/final/seven_method_comparison.csv), and [feature-importance summary](reports/final/feature_importance.md). The evaluation links each model's tuning record, test predictions, per-position metrics, and confusion matrix.

## Reproduce the comparison

Run these commands from the extracted project folder on Windows with Python 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-eda.txt -r requirements-xgboost.txt -r requirements-resnet.txt
.\.venv\Scripts\python.exe scripts\download_data.py
.\.venv\Scripts\python.exe scripts\prepare_data.py
.\.venv\Scripts\python.exe scripts\create_splits.py
.\.venv\Scripts\python.exe -m models.project_evaluation_report --final
```

The download script verifies the included source CSV by checksum. Preparation regenerates the model inputs, and the split script checks the included assignments against the canonical split. The final command recomputes metrics on the shared test players from the included prediction files and regenerates the two seven-method tables. Use the [model source](models/) and each model's recorded validation settings to review how the original training was run.

The [full project history](https://github.com/ibrahimkayan/cmpe481-project-2022400261-2022400015/tree/894bd3c7e28dd570624a56f08ace7b73c8270a41) contains the earlier development experiments and figures.
