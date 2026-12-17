from pathlib import Path
import pandas as pd
from services.dataset_registry import read_dataset


def ingest_dataset(path: Path | str, sample_rows: int | None = None) -> pd.DataFrame:
    return read_dataset(path, sample_rows=sample_rows)
