from pathlib import Path
import json
import pandas as pd

from pipeline.ingestion import ingest_dataset
from pipeline.validation import quality_snapshot
from pipeline.cleaning import clean_dataset


def run_pipeline(dataset_path: Path | str, output_name: str | None = None) -> dict:
    dataset_path = Path(dataset_path)
    stages = []
    stages.append({"stage": "RAW DATA", "details": str(dataset_path)})

    df = ingest_dataset(dataset_path)
    stages.append({"stage": "DATA INGESTION", "details": f"Read {len(df)} rows"})

    before = quality_snapshot(df)
    stages.append({"stage": "DATA VALIDATION", "details": before})
    stages.append({"stage": "MISSING VALUE ANALYSIS", "details": int(df.isna().sum().sum())})
    stages.append({"stage": "DUPLICATE DETECTION", "details": int(df.duplicated().sum())})

    cleaned = clean_dataset(df)
    after = quality_snapshot(cleaned)
    stages.append({"stage": "DATA CLEANING", "details": {"before": before, "after": after}})

    project = Path(__file__).resolve().parents[1]
    output_dir = project / "outputs" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = output_name or (dataset_path.stem + "_processed.csv")
    cleaned.to_csv(output_dir / filename, index=False)
    stages.append({"stage": "PROCESSED DATA EXPORT", "details": str(output_dir / filename)})

    log = project / "outputs" / "pipeline_log.json"
    log.write_text(json.dumps({"stages": stages}, indent=2), encoding="utf-8")
    return {"before": before, "after": after, "stages": stages, "output": str(output_dir / filename)}
