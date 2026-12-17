from __future__ import annotations

from pathlib import Path
import json
from typing import Iterable

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"


def discover_datasets() -> list[Path]:
    if not DATA_ROOT.exists():
        return []
    return sorted(
        p for p in DATA_ROOT.rglob("*")
        if p.is_file() and p.suffix.lower() in {".csv", ".xlsx", ".xls"}
    )


def read_dataset(path: Path | str, sample_rows: int | None = None) -> pd.DataFrame:
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if path.suffix.lower() == ".csv":
        try:
            df = pd.read_csv(path, sep=",", encoding="utf-8")
            if len(df.columns) == 1 and "\t" in str(df.columns[0]):
                df = pd.read_csv(path, sep="\t", encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv(path, sep=",", encoding="latin1")
    elif path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        raise ValueError("Unsupported dataset format")
    if sample_rows is not None:
        df = df.head(sample_rows).copy()
    return df


def build_registry() -> list[dict]:
    registry: list[dict] = []
    for path in discover_datasets():
        try:
            df = read_dataset(path)
            registry.append({
                "filename": path.name,
                "relative_path": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "format": path.suffix.lower().lstrip("."),
                "rows": int(len(df)),
                "columns": int(len(df.columns)),
                "column_names": list(map(str, df.columns)),
            })
        except Exception as exc:
            registry.append({
                "filename": path.name,
                "relative_path": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "format": path.suffix.lower().lstrip("."),
                "rows": None,
                "columns": None,
                "column_names": [],
                "error": str(exc),
            })
    return registry


def save_registry(path: Path | None = None) -> list[dict]:
    path = path or PROJECT_ROOT / "outputs" / "data_audit" / "dataset_registry.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    registry = build_registry()
    path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    return registry
