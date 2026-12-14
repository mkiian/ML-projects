# Project Overview 
The goal of this project is to predict whether diabetic patients of a hospital will be readmitted within the next 30 days after discharge.


# Dataset
- The source of the dataset is [Diabetes 130-US Hospitals for Years 1999–2008](https://www.kaggle.com/datasets/brandao/diabetes) (kaggle).
- The dataset contains 101,766 rows (instances) with 50 features.
- Target variable is the `readmitted` column containing values below:
  - 'NO'  = no readmission,
  - '>30'  = readmitted more than 30 days after discharge,
  - '<30'  = readmitted less than 30 days after discharge. 
# Data Preprocessing & Challenges 
- Converted the `readmitted` column into a binary target (`1` for `<30` days readmission, `0` otherwise).
- Mapped categorical values which were represented with numerical variables back to their original version.
- Different types of missing values first made uniform by turning into `NaN` and then NumPy `Na` for categorical variables and the median for numerical variables.
- Addressed class imbalance between `<30` and `Not readmitted` via `.value_counts(normalize=True)`.
- Multiple instances of one person in some of the patients → splitting the dataset with `GroupShuffleSplit` to make sure rows with duplicated `patient_id` are in the same dataset.

# Models & Training 

Dataset splitted by `GroupShuffleSplit` and a sanity check for stratifying due to class imbalance has been done. 

- Logistic regression (baseline & tuning)
- Decision tree (baseline)
- RandomForest (baseline)
- XGBoost (baseline, Tuning & Final model)

# Results & Evaluation 

| Model | ROC-AUC | PR-AUC |
| :--- | :---: | :---: |
| logistic regression | 0.655 | 0.221 |
| Decision tree | 0.641 | 0.191 |
| Random forest | 0.650 | 0.204 |
| XGBoost | 0.671 | 0.227 |

- Due to class imbalance `accuracy_score()` is misleading , a `DummyClassifier` is tested to make sure.
