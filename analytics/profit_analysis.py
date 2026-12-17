from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def analyze_profit(dataset: str = "data/SampleSuperstore.csv") -> dict:
    df = pd.read_csv(PROJECT_ROOT / dataset)
    if not {"Sales", "Profit"}.issubset(df.columns):
        return {"status": "missing_columns", "required": ["Sales", "Profit"]}
    total_profit = float(df["Profit"].sum())
    total_sales = float(df["Sales"].sum())
    result = {
        "status": "ok",
        "total_profit": total_profit,
        "profit_margin": total_profit / total_sales if total_sales else 0.0,
        "loss_making_rows": int((df["Profit"] < 0).sum()),
    }
    if "Category" in df.columns:
        result["category_profit"] = df.groupby("Category")["Profit"].sum().sort_values(ascending=False).to_dict()
    if "Sub-Category" in df.columns:
        result["top_products"] = df.groupby("Sub-Category")["Profit"].sum().sort_values(ascending=False).head(5).to_dict()
    return result
