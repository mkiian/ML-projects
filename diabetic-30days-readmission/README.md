# Predicting 30-Day Hospital Readmission for Diabetic Patients

## Project Overview
The goal of this project is to predict whether a diabetic patient will be readmitted to hospital
within 30 days of discharge. Early identification of high-risk patients can help hospitals target
follow-up care and reduce avoidable readmissions.

## Dataset
- Source: [Diabetes 130-US Hospitals for Years 1999–2008](https://www.kaggle.com/datasets/brandao/diabetes) (Kaggle / UCI).
- 101,766 hospital encounters with 50 features (demographics, admission details, diagnoses, lab results, medications).
- Target: `readmitted`, converted to binary: `1` = readmitted within 30 days, `0` = otherwise.
- The positive class makes up ~11% of the data, so the problem is imbalanced.

## Data Preprocessing
- Mapped numerically coded categorical features (admission type, discharge disposition, admission source) to their descriptive labels.
- Unified the different missing-value markers (`?`, `NULL`) and filled missing categorical values with an explicit `'Na'` category. Numerical features had no missing values; median imputation (fit on training data) is kept as a safeguard.
- Removed encounters of patients who died or were discharged to hospice, since readmission is impossible or not expected for them and their label does not reflect readmission risk.
- Grouped the ~700 ICD-9 diagnosis codes per diagnosis column into 9 disease categories, following Strack et al. (2014).

## Validation Strategy
- Many patients have multiple encounters. To prevent data leakage, the data was split with `GroupShuffleSplit` by patient ID, so all encounters of a patient fall into the same set (train 60% / validation 20% / test 20%).
- The class ratio is similar across all splits, so stratification was not needed.
- Accuracy is misleading on this dataset (a model that always predicts "no readmission" scores ~89%), so models were evaluated with ROC-AUC and PR-AUC.

## Models
- Logistic Regression (baseline, tuned `C`)
- Decision Tree (baseline)
- Random Forest (baseline)
- XGBoost (baseline, tuned one parameter at a time, final model)

Feature engineering (medications and lab procedures per hospital day, dropping low-information features) was tested on both Logistic Regression and XGBoost but did not improve performance, so it was not used in the final model.

## Results

| Model | Set | ROC-AUC | PR-AUC |
| :--- | :--- | :---: | :---: |
| Logistic Regression (baseline) | Validation | 0.670 | 0.221 |
| Decision Tree (baseline) | Validation | 0.654 | 0.194 |
| Random Forest (baseline) | Validation | 0.653 | 0.213 |
| XGBoost (baseline) | Validation | 0.673 | 0.226 |
| **XGBoost (tuned)** | Validation | **0.688** | **0.239** |
| **XGBoost (final)** | **Test** | **0.676** | **0.237** |

The no-skill baseline for PR-AUC equals the positive class rate (~0.11).

For context, published studies on this dataset report ROC-AUC values of roughly 0.63–0.69
(e.g., Emi-Johnson & Nkrumah, 2025: XGBoost 0.667), so this model's performance is in line with prior work.
Much higher reported scores typically result from data leakage, such as oversampling before splitting
or the same patient appearing in both training and test sets.

## Key Findings
- The number of prior inpatient visits is the strongest predictor of 30-day readmission.
- Performance is likely limited by the available features: the dataset only captures information from the
  hospital stay, while many drivers of readmission occur after discharge (medication adherence, diet,
  follow-up care, social support) and are not recorded.

## Possible Next Steps
- Probability calibration
- Threshold selection for a target recall
- Cross-validation instead of a single validation split

## How to Run
1. Download `diabetic_data.csv` from the Kaggle link above and place it in this folder.
2. Install the dependencies:
   pip install -r requirements.txt
3. Open and run `diabetic_patients_readmission.ipynb`.

## Tools
Python, pandas, NumPy, scikit-learn, XGBoost, Matplotlib

## References
- Strack, B. et al. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records.* BioMed Research International.
- Emi-Johnson, O. G. & Nkrumah, K. J. (2025). *Predicting 30-Day Hospital Readmission in Patients With Diabetes Using Machine Learning on Electronic Health Record Data.* Cureus.
