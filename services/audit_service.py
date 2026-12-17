from pathlib import Path
import json
import pandas as pd
from services.dataset_registry import discover_datasets, read_dataset

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "data_audit"


def _categorical_summary(series: pd.Series) -> dict:
    return {str(k): int(v) for k, v in series.value_counts(dropna=False).head(10).items()}


def run_audit() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    inventory_rows = []
    quality_rows = []
    audit = {}

    for path in discover_datasets():
        try:
            df = read_dataset(path)
        except Exception as exc:
            inventory_rows.append({
                "filename": path.name, "format": path.suffix.lower(), "rows": None,
                "columns": None, "column_names": "", "error": str(exc),
            })
            continue

        missing = df.isna().sum()
        inventory_rows.append({
            "filename": path.name,
            "format": path.suffix.lower(),
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": " | ".join(map(str, df.columns)),
            "data_types": " | ".join(f"{c}:{df[c].dtype}" for c in df.columns),
        })
        quality_rows.append({
            "filename": path.name,
            "missing_cells": int(missing.sum()),
            "missing_percent": round(float(missing.sum()) / max(df.size, 1) * 100, 4),
            "duplicate_rows": int(df.duplicated().sum()),
            "numeric_columns": int(len(df.select_dtypes(include="number").columns)),
            "categorical_columns": int(len(df.select_dtypes(include=["object", "string"]).columns)),
        })

        descriptive = df.select_dtypes(include="number").describe().to_dict()
        categoricals = {
            str(column): _categorical_summary(df[column])
            for column in df.select_dtypes(include=["object", "string", "bool"]).columns
        }
        lower_names = {str(c).lower(): str(c) for c in df.columns}
        target_names = [c for c in df.columns if str(c).lower() in {
            "churn", "revenue", "profit", "sales", "response", "target", "label", "purchase"
        }]
        audit[path.name] = {
            "filename": path.name,
            "format": path.suffix.lower(),
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "column_names": list(map(str, df.columns)),
            "data_types": {str(c): str(t) for c, t in df.dtypes.items()},
            "missing_value_counts": {str(c): int(v) for c, v in missing.items()},
            "missing_percentages": {str(c): round(float(v) / len(df) * 100, 4) if len(df) else 0.0 for c, v in missing.items()},
            "duplicate_rows": int(df.duplicated().sum()),
            "unique_value_counts": {str(c): int(df[c].nunique(dropna=True)) for c in df.columns},
            "numerical_descriptive_statistics": descriptive,
            "categorical_distributions": categoricals,
            "potential_targets": target_names,
            "potential_tasks": [
                "classification" if target_names else "descriptive analysis",
                "clustering" if len(df.select_dtypes(include="number").columns) >= 2 else "not applicable",
            ],
            "quality_issues": [
                "missing_values" if missing.sum() else "no_missing_values",
                "duplicate_rows" if df.duplicated().any() else "no_duplicate_rows",
            ],
            "data_access": "raw file read-only",
        }

    inventory = pd.DataFrame(inventory_rows)
    quality = pd.DataFrame(quality_rows)
    inventory.to_csv(OUT / "dataset_inventory.csv", index=False)
    quality.to_csv(OUT / "dataset_quality_report.csv", index=False)
    (OUT / "dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    (OUT / "dataset_registry.json").write_text(
        json.dumps([
            {"filename": r["filename"], "format": r["format"], "rows": r["rows"], "columns": r["columns"]}
            for r in inventory_rows
        ], indent=2),
        encoding="utf-8",
    )
    return inventory, quality, audit
