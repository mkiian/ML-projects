# ECG Age: predicting a patient's age from ECG measurements

How old is your heart? This project predicts a person's age from 12-lead ECG measurements such as wave heights, durations and intervals.

**Result:** the final XGBoost model is off by **8.1 years on average** (MAE) on unseen patients. Always guessing the average age gives an error of 13.8 years.

## Data

Two public PhysioNet datasets that describe the same 21,799 ECGs:

- **PTB-XL:** https://physionet.org/content/ptb-xl/1.0.3/
- **PTB-XL+:** https://physionet.org/content/ptb-xl-plus/1.0.1/

| File | From | Used for |
|---|---|---|
| `ptbxl_database.csv` | PTB-XL | age (target), sex, data split |
| `12sl_features.csv` | PTB-XL+ | ECG measurements (inputs) |
| `feature_description.csv` | PTB-XL+ | meaning of each column |

The raw signals were not used, because they are better suited to deep learning. The other feature files measure the same ECGs with different software.

## Data cleaning

- **Fake ages:** 293 ECGs have an age of 300. The publisher stores ages above 89 this way for privacy, so they were removed.
- **Children:** 133 ECGs from patients under 18 were removed. The model covers ages 18 to 89.
- **Mixed units:** 12,072 T wave amplitudes were in µV instead of mV and were corrected.
- **Hidden categories:** 24 columns are codes for wave shape (1 positive, -1 negative, 2 and -2 biphasic), as described in `feature_description.csv`. An ECG with no P wave may also get -1, but `p_found_global` tells them apart.
- **Missing values:** almost all belong to ECGs where no P wave was found. These come from older patients (70.5 vs 58.4 years on average), so the rows were kept and filled with the training median.

## Models

The split recommended by the PTB-XL authors was used: folds 1-8 for training, 9 for validation, 10 for testing. No patient appears in more than one fold.

| Model | Validation MAE | R² |
|---|---|---|
| Dummy (average age) | 13.78 | - |
| Decision tree | 12.56 | 0.063 |
| Random forest | 9.28 | 0.528 |
| Ridge regression | 8.72 | 0.571 |
| XGBoost, default | 8.69 | 0.577 |
| **XGBoost, tuned** | **8.01** | **0.644** |

**Final test result: MAE 8.11, RMSE 10.23, R² 0.638**

For a rough comparison, a 2024 study using deep learning on about 510,000 ECGs from another dataset reached an MAE of 8.06 [1].

## What the model uses

![Feature importance](images/feature_importance.png)

The top features fall into three groups: flatter T waves, a left shift of the heart's axis, and P wave / PR changes. These are also known signs of normal aging [2].

## Limitations

- Best at ages 50-69 (error about 6.4 years), weaker for the youngest (11.3) and oldest (10.4)
- Tested on one dataset only
- For learning purposes, not for medical use

**Next step:** train a neural network on the raw ECG signals and compare.

## How to run

Download the files above into the notebook's folder, then (Python 3.12+):

```
pip install pandas numpy matplotlib seaborn scikit-learn xgboost jupyter
```

Open `01-ecg.ipynb` and run all cells.

## References

1. Barros A, et al. Age prediction from 12-lead electrocardiograms using deep learning. *Physiol Meas*, 2024. [Link](https://pmc.ncbi.nlm.nih.gov/articles/PMC11334242/)
2. Normal age-associated changes in resting ECG measurements (Table 3). *Heart Fail Clin*, 2012. [Link](https://pmc.ncbi.nlm.nih.gov/articles/PMC3223374/table/T3)
