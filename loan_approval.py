"""Loan Approval Prediction
Trains and compares ML models to predict whether a bank loan gets approved.

Usage:
    python loan_approval.py                  # uses synthetic data (auto-generated)
    python loan_approval.py --data loan.csv  # uses a real dataset (e.g. Kaggle)

For a real CSV, edit TARGET and column lists in the CONFIG section below.
"""
import argparse
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             roc_auc_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------- CONFIG ----------------
TARGET = "Loan_Status"  # 1 = approved, 0 = rejected
NUMERIC = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount",
           "Loan_Amount_Term", "Credit_History"]
CATEGORICAL = ["Gender", "Married", "Education", "Self_Employed", "Property_Area"]
SEED = 42
# ----------------------------------------


def make_synthetic_data(n=1500, seed=SEED):
    """Creates a realistic-looking loan dataset (use a real one for final resume)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "Gender": rng.choice(["Male", "Female"], n, p=[0.8, 0.2]),
        "Married": rng.choice(["Yes", "No"], n, p=[0.65, 0.35]),
        "Education": rng.choice(["Graduate", "Not Graduate"], n, p=[0.78, 0.22]),
        "Self_Employed": rng.choice(["Yes", "No"], n, p=[0.14, 0.86]),
        "Property_Area": rng.choice(["Urban", "Semiurban", "Rural"], n),
        "ApplicantIncome": rng.lognormal(8.5, 0.55, n).round(),
        "CoapplicantIncome": np.where(rng.random(n) < 0.4, 0,
                                      rng.lognormal(7.6, 0.7, n)).round(),
        "LoanAmount": rng.lognormal(4.9, 0.5, n).round(),
        "Loan_Amount_Term": rng.choice([120, 180, 240, 360], n, p=[.05, .1, .1, .75]),
        "Credit_History": rng.choice([1.0, 0.0], n, p=[0.84, 0.16]),
    })
    total_income = df.ApplicantIncome + df.CoapplicantIncome
    burden = df.LoanAmount * 1000 / df.Loan_Amount_Term / total_income  # EMI / income
    score = (3.0 * df.Credit_History
             - 6.0 * burden
             + 0.4 * (df.Education == "Graduate")
             + 0.3 * (df.Property_Area == "Semiurban")
             + rng.normal(0, 0.6, n) - 1.2)
    df[TARGET] = (score > 0.9).astype(int)
    # add some missing values like real data
    for col in ["Gender", "Self_Employed", "LoanAmount", "Credit_History"]:
        df.loc[rng.random(n) < 0.04, col] = np.nan
    return df


def build_pipeline(model):
    num = Pipeline([("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(handle_unknown="ignore"))])
    pre = ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)])
    return Pipeline([("pre", pre), ("model", model)])


def main(data_path):
    df = pd.read_csv(data_path) if data_path else make_synthetic_data()
    print(f"Dataset: {df.shape[0]} rows | approval rate: {df[TARGET].mean():.1%}")

    # Feature engineering: loan burden relative to income
    df["TotalIncome"] = df.ApplicantIncome + df.CoapplicantIncome
    df["EMI_to_Income"] = df.LoanAmount * 1000 / df.Loan_Amount_Term / df.TotalIncome
    NUMERIC.extend(["TotalIncome", "EMI_to_Income"])

    X, y = df[NUMERIC + CATEGORICAL], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, class_weight="balanced",
            random_state=SEED),
    }
    results = {}
    for name, m in models.items():
        pipe = build_pipeline(m)
        cv = cross_val_score(pipe, X_tr, y_tr, cv=5, scoring="roc_auc").mean()
        pipe.fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_te)[:, 1]
        auc = roc_auc_score(y_te, proba)
        results[name] = (pipe, cv, auc)
        print(f"\n=== {name} ===  CV AUC: {cv:.3f} | Test AUC: {auc:.3f}")
        print(classification_report(y_te, pipe.predict(X_te),
                                    target_names=["Rejected", "Approved"]))

    best_name = max(results, key=lambda k: results[k][2])
    best = results[best_name][0]
    print(f"Best model: {best_name}")

    # Confusion matrix
    ConfusionMatrixDisplay.from_estimator(
        best, X_te, y_te, display_labels=["Rejected", "Approved"], cmap="Blues")
    plt.title(f"Confusion Matrix - {best_name}")
    plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Feature importance (Random Forest)
    rf_pipe = results["Random Forest"][0]
    names = rf_pipe.named_steps["pre"].get_feature_names_out()
    imp = pd.Series(rf_pipe.named_steps["model"].feature_importances_,
                    index=names).sort_values().tail(10)
    imp.plot(kind="barh", figsize=(7, 5), color="#1f77b4")
    plt.title("Top 10 Feature Importances (Random Forest)")
    plt.savefig("feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("\nTop drivers of approval:\n", imp.tail(5).round(3).to_string())

    joblib.dump(best, "loan_model.joblib")

    # Demo prediction
    applicant = pd.DataFrame([{
        "Gender": "Female", "Married": "Yes", "Education": "Graduate",
        "Self_Employed": "No", "Property_Area": "Semiurban",
        "ApplicantIncome": 6000, "CoapplicantIncome": 2000, "LoanAmount": 120,
        "Loan_Amount_Term": 360, "Credit_History": 1.0}])
    applicant["TotalIncome"] = applicant.ApplicantIncome + applicant.CoapplicantIncome
    applicant["EMI_to_Income"] = (applicant.LoanAmount * 1000
                                  / applicant.Loan_Amount_Term / applicant.TotalIncome)
    p = best.predict_proba(applicant[NUMERIC + CATEGORICAL])[0, 1]
    print(f"\nDemo applicant approval probability: {p:.1%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="path to a real loan CSV (optional)")
    main(ap.parse_args().data)
