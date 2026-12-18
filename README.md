# Machine Failure Early Warning

A machine learning project that predicts whether a machine is at risk of failure from sensor readings, and explains each prediction with SHAP.

## Problem
Unexpected machine failures cause downtime and repair costs. This app helps maintenance teams spot risky machines early and see which sensor readings drive the risk.

## Dataset
- **AI4I 2020 Predictive Maintenance Dataset**, UCI Machine Learning Repository (id 601)
- Link: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
- 10,000 rows, synthetic data, license CC BY 4.0
- Loaded in the notebook with the `ucimlrepo` package

## Project files
| File | Purpose |
|---|---|
| `Project26_Machine_Failure.ipynb` | Full workflow: cleaning, EDA, models, evaluation, SHAP |
| `app.py` | Streamlit app |
| `features.py` | Feature engineering used inside the model pipeline |
| `model.joblib` | Saved fitted pipeline (features + preprocessing + model) |
| `requirements.txt` | Python dependencies |

## Workflow summary
- **Cleaning:** no missing values or duplicates. Outliers kept because they are real readings. Identifier columns and failure-cause columns (TWF, HDF, PWF, OSF, RNF) were removed to avoid target leakage.
- **Features created:** `temp_diff`, `power`, `wear_torque`.
- **Models compared:** Logistic Regression, Random Forest, XGBoost (default vs. tuned, 5-fold stratified cross-validation).
- **Selected model:** RandomForest
- **Test results:** Recall 0.82, Precision 0.89, F1 0.85, ROC-AUC 0.98
- **Explainability:** SHAP global and local explanations.

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in the project folder and run:

```
pip install -r requirements.txt
python -m streamlit run app.py
```

3. Open http://localhost:8501 in your browser.

## Live app
[https://machine-failure-app-fswwveq83nd5tkkguapptwr.streamlit.app/]

## Limitations
- The data is synthetic, so results do not prove real-world performance.
- The output is a risk score, not a calibrated probability.
- This is a decision-support prototype, not an automated maintenance decision-maker.
