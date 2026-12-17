from pathlib import Path
import pandas as pd

from pipeline.cleaning import clean_dataset
from pipeline.validation import quality_snapshot
from pipeline.feature_engineering import add_date_features
from pipeline.pipeline_runner import run_pipeline
from models.training import train_sales_regression, train_churn_classification
from analytics.sales_analysis import analyze_sales
from analytics.profit_analysis import analyze_profit
from analytics.customer_analysis import analyze_customers
from chatbot.chat_engine import ChatEngine
from services.dataset_registry import discover_datasets

ROOT = Path(__file__).resolve().parents[1]


def test_dataset_discovery_finds_csv_files():
    assert len(discover_datasets()) >= 16


def test_cleaning_removes_duplicates_and_missing_numeric_values():
    df = pd.DataFrame({"A": [1.0, 1.0, None], "B": ["x", "x", ""]})
    cleaned = clean_dataset(df)
    assert cleaned["A"].isna().sum() == 0
    assert cleaned["B"].isna().sum() == 0
    assert cleaned.duplicated().sum() == 0


def test_quality_snapshot():
    snapshot = quality_snapshot(pd.DataFrame({"a": [1, None]}))
    assert snapshot["rows"] == 2
    assert snapshot["missing_cells"] == 1


def test_date_feature_engineering():
    df = pd.DataFrame({"date": ["2024-01-01", "2024-02-03"]})
    result = add_date_features(df, "date")
    assert {"_year", "_month", "_day", "_dayofweek"}.issubset(result.columns)


def test_pipeline_export():
    result = run_pipeline(ROOT / "data" / "SampleSuperstore.csv")
    assert Path(result["output"]).exists()
    assert result["after"]["duplicate_rows"] == 0


def test_sales_regression_training():
    metrics = train_sales_regression()
    assert {"MAE", "RMSE", "R2"} <= metrics.keys()
    assert metrics["test_rows"] > 0


def test_churn_training():
    metrics = train_churn_classification()
    assert metrics["accuracy"] > 0.5
    assert metrics["test_rows"] > 0


def test_analytics():
    assert analyze_sales()["status"] == "ok"
    assert analyze_profit()["status"] == "ok"
    assert analyze_customers()["status"] == "ok"


def test_chat_approved_tool_execution():
    engine = ChatEngine()
    result = engine.execute_approved_tool("analyze_sales")
    assert result["status"] == "ok"


def test_chat_rejects_unknown_tool():
    engine = ChatEngine()
    try:
        engine.execute_approved_tool("run_shell")
        raise AssertionError("Unknown tool was accepted")
    except PermissionError:
        pass


def test_chat_rejects_unexpected_arguments():
    engine = ChatEngine()
    try:
        engine.execute_approved_tool("analyze_sales", {"command": "delete"})
        raise AssertionError("Unexpected arguments were accepted")
    except ValueError:
        pass


def test_chat_formats_tool_result_for_offline_fallback():
    engine = ChatEngine()
    result = engine.execute_approved_tool("analyze_profit")
    answer = engine.format_result("analyze_profit", result)
    assert "Total profit" in answer
    assert "profit margin" in answer


def test_chat_selects_multiple_fallback_tools():
    engine = ChatEngine()
    tools = engine.select_fallback_tools("Compare sales and profit by region")
    assert "analyze_sales" in tools
    assert "analyze_profit" in tools
    assert "compare_regions" in tools


def test_chat_formats_multi_tool_answer_consistently():
    engine = ChatEngine()
    sales = engine.execute_approved_tool("analyze_sales")
    profit = engine.execute_approved_tool("analyze_profit")
    answer = engine.format_results([
        ("analyze_sales", sales),
        ("analyze_profit", profit),
    ])
    assert "combined analysis" in answer.lower()
    assert "Total sales" in answer
    assert "Total profit" in answer


def test_chat_builds_gemini_history_with_previous_turns():
    from google.genai import types

    engine = ChatEngine()
    engine.history = [
        {"role": "user", "content": "My address is 163 Le Dinh Ly"},
        {"role": "assistant", "content": "I saved that address."},
    ]
    contents = engine.build_gemini_history(types)

    assert len(contents) == 2
    assert contents[0].role == "user"
    assert contents[1].role == "model"
    assert "163 Le Dinh Ly" in contents[0].parts[0].text


def test_chat_remembers_last_approved_tools():
    engine = ChatEngine()
    engine.execute_approved_tool("analyze_sales")
    engine.execute_approved_tool("analyze_profit")

    assert engine.last_tool_names == ["analyze_sales", "analyze_profit"]


def test_project_paths_remain_restricted():
    engine = ChatEngine()
    try:
        engine.execute_approved_tool("get_dataset_summary", {"dataset": "../../outside.csv"})
        raise AssertionError("Outside path was accepted")
    except (PermissionError, ValueError):
        pass
