from pathlib import Path
import json

from services.audit_service import run_audit
from pipeline.pipeline_runner import run_pipeline
from models.training import (
    train_sales_regression,
    train_churn_classification,
    train_shopper_classification,
    train_customer_segmentation,
)

ROOT = Path(__file__).resolve().parents[1]


def main():
    inventory, quality, audit = run_audit()
    pipeline_result = run_pipeline(ROOT / "data" / "SampleSuperstore.csv")
    results = {
        "sales_regression": train_sales_regression(),
        "telecom_churn": train_churn_classification(),
        "shopper_intention": train_shopper_classification(),
        "customer_segmentation": train_customer_segmentation(),
        "pipeline": pipeline_result,
        "datasets_audited": len(audit),
    }
    (ROOT / "outputs" / "model_results").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs" / "model_results" / "training_history.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "datasets_audited": len(audit),
        "pipeline_output": pipeline_result["output"],
        "model_results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
