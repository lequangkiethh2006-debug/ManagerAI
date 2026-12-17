from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def analyze_sales(dataset: str = "data/SampleSuperstore.csv") -> dict:
    df = pd.read_csv(PROJECT_ROOT / dataset)
    if "Sales" not in df.columns:
        return {"status": "missing_columns", "required": ["Sales"], "message": "Sales column is not available."}
    result = {
        "status": "ok",
        "total_sales": float(df["Sales"].sum()),
        "average_order_value": float(df["Sales"].mean()),
        "row_count": int(len(df)),
    }
    if "Category" in df.columns:
        result["top_categories"] = df.groupby("Category")["Sales"].sum().sort_values(ascending=False).head(5).to_dict()
    if "Region" in df.columns:
        result["regional_sales"] = df.groupby("Region")["Sales"].sum().sort_values(ascending=False).to_dict()
    return result
