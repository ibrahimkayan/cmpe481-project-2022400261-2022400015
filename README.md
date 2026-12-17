# CMPE 481 final submission

**Football player position classification**

Muhammet Sami Çakmak (2022400015) and İbrahim Kayan (2022400261)

The submission consists of the [final presentation PDF](CMPE481_Final_Presentation.pdf) and one [runnable project folder](project/).

## Inside the project folder

- **Source code** · [Seven model implementations](project/models/), [data preparation](project/scripts/), [shared scoring](project/evaluation.py), the [EDA notebook](project/notebooks/exploratory_data_analysis.ipynb), and [one pinned requirements file](project/requirements/requirements.txt).
- **Data** · [Source CSV](project/Dataset/FIFA25/nyagami-male_players.csv), [prepared model inputs](project/Dataset/prepared/fc25_players.csv), and [fixed split assignments](project/Dataset/splits.csv). The prepared table has 16,161 players, 35 inputs, and one recorded primary position per player. [Source attribution and license](project/Dataset/FIFA25/NOTICE.md)
- **Results** · [Seven-model evaluation](project/reports/final/seven_method_evaluation.md), [comparison CSV](project/reports/final/seven_method_comparison.csv), and [feature-importance tables](project/reports/final/feature_importance.md). The evaluation links the frozen tuning records, saved test predictions, per-position scores, and confusion matrices used to verify the findings.

## Verify the reported results

Run from the extracted submission folder on Windows with Python 3.12.

```powershell
cd project
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements\requirements.txt
.\.venv\Scripts\python.exe scripts\download_data.py
.\.venv\Scripts\python.exe scripts\prepare_data.py
.\.venv\Scripts\python.exe scripts\create_splits.py
.\.venv\Scripts\python.exe -m models.project_evaluation_report --final
```

These commands verify the bundled source CSV, rebuild the inputs, check the split, and regenerate the seven-model comparison from the saved test predictions. [Full development history](https://github.com/ibrahimkayan/cmpe481-project-2022400261-2022400015/tree/894bd3c7e28dd570624a56f08ace7b73c8270a41)
