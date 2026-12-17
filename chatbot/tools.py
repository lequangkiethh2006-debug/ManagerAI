from pathlib import Path
import json
import pandas as pd
import joblib
from analytics.sales_analysis import analyze_sales
from analytics.profit_analysis import analyze_profit
from analytics.customer_analysis import analyze_customers

ROOT = Path(__file__).resolve().parents[1]


def get_dataset_summary(dataset: str = "data/SampleSuperstore.csv") -> dict:
    path = (ROOT / dataset).resolve()
    if ROOT not in path.parents:
        raise PermissionError("Dataset access is restricted to the project.")
    df = pd.read_csv(path)
    return {"rows": int(len(df)), "columns": list(map(str, df.columns)), "missing_cells": int(df.isna().sum().sum())}


def analyze_churn() -> dict:
    return analyze_customers("data/telecom_churn.csv")


def predict_sales() -> dict:
    model_path = ROOT / "models" / "saved" / "sales_regression.joblib"
    if not model_path.exists():
        return {"status": "not_trained"}
    model = joblib.load(model_path)
    return {"status": "available", "model": "LinearRegression", "requires_features": ["Sales_quantity", "Average_cost", "Annual payroll"]}


def classify_customer() -> dict:
    model_path = ROOT / "models" / "saved" / "telecom_churn_classifier.joblib"
    if not model_path.exists():
        return {"status": "not_trained"}
    return {"status": "available", "model": "LogisticRegression", "target": "Churn"}


def segment_customers() -> dict:
    segment_path = ROOT / "outputs" / "model_results" / "customer_segments.csv"
    if not segment_path.exists():
        return {"status": "not_trained"}
    df = pd.read_csv(segment_path)
    summary = df.groupby("Cluster").agg(
        customers=("Cluster", "count"),
        average_age=("Age", "mean"),
        average_income=("Annual Income (k$)", "mean"),
        average_spending=("Spending Score (1-100)", "mean"),
    ).round(2).to_dict(orient="index")
    return {"status": "ok", "segments": summary}


def compare_regions() -> dict:
    sales = analyze_sales()
    return {"status": sales["status"], "regional_sales": sales.get("regional_sales", {})}


def generate_business_report() -> dict:
    return {
        "sales": analyze_sales(),
        "profit": analyze_profit(),
        "customers": analyze_churn(),
    }
