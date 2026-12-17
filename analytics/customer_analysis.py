from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def analyze_customers(dataset: str = "data/telecom_churn.csv") -> dict:
    df = pd.read_csv(PROJECT_ROOT / dataset)
    if "Churn" not in df.columns:
        return {"status": "missing_columns", "required": ["Churn"]}
    counts = df["Churn"].value_counts().to_dict()
    return {
        "status": "ok",
        "total_customers": int(len(df)),
        "churn_counts": {str(k): int(v) for k, v in counts.items()},
        "churn_rate": float(df["Churn"].mean()),
    }
