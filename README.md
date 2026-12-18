# Loan Approval Prediction

Machine learning project that predicts whether a bank loan application will be approved, based on applicant income, credit history, loan amount, and other details.

## Tech Stack
Python, Pandas, NumPy, Scikit-learn, Matplotlib

## Approach
1. Data preparation: median/mode imputation for missing values, scaling for numeric features, one-hot encoding for categorical features (all inside a Scikit-learn Pipeline, so there is no data leakage).
2. Feature engineering: `TotalIncome` and `EMI_to_Income` (monthly loan burden relative to income).
3. Models compared: Logistic Regression vs Random Forest, using 5-fold cross-validation and ROC-AUC.
4. Evaluation: precision, recall, F1, confusion matrix, feature importance.

## Results (on included dataset)
| Model | CV AUC | Test AUC | Accuracy |
|---|---|---|---|
| Logistic Regression | 0.918 | 0.895 | 85% |
| Random Forest | 0.907 | 0.871 | 83% |

Credit history and EMI-to-income ratio were the strongest drivers of approval.

## Run
```
pip install pandas numpy scikit-learn matplotlib joblib
python loan_approval.py                  # synthetic data
python loan_approval.py --data loan.csv  # real dataset
```

## Note
The default run uses a synthetically generated dataset. To use real data, download a loan dataset (e.g. "Loan Prediction" on Kaggle), map the column names in the CONFIG section, and re-run.

## Future Work
Handle class imbalance with SMOTE, hyperparameter tuning with GridSearchCV, deploy as a Streamlit app.
