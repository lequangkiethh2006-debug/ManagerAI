from pathlib import Path
import json
import subprocess
import pandas as pd
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, Preformatted
from pypdf import PdfReader

from analytics.sales_analysis import analyze_sales
from analytics.profit_analysis import analyze_profit
from chatbot.gemini_client import validate_model

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "reports"
FIG = ROOT / "outputs" / "figures"


def section_title(story, styles, text):
    story.append(Paragraph(text, styles["Heading1"]))
    story.append(Spacer(1, 3 * mm))


def generate_evidence_charts():
    FIG.mkdir(parents=True, exist_ok=True)
    superstore = pd.read_csv(ROOT / "data" / "SampleSuperstore.csv")
    region = superstore.groupby("Region")["Sales"].sum().sort_values()
    plt.figure(figsize=(8, 4))
    region.plot(kind="bar", color="#2467a8")
    plt.title("Regional Sales from SampleSuperstore")
    plt.ylabel("Sales")
    plt.tight_layout()
    plt.savefig(FIG / "regional_sales.png", dpi=150)
    plt.close()

    profit = superstore.groupby("Category")["Profit"].sum().sort_values()
    plt.figure(figsize=(8, 4))
    profit.plot(kind="bar", color="#1a9b78")
    plt.title("Category Profit from SampleSuperstore")
    plt.ylabel("Profit")
    plt.tight_layout()
    plt.savefig(FIG / "category_profit.png", dpi=150)
    plt.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    generate_evidence_charts()

    inventory = pd.read_csv(ROOT / "outputs" / "data_audit" / "dataset_inventory.csv")
    quality = pd.read_csv(ROOT / "outputs" / "data_audit" / "dataset_quality_report.csv")
    history = json.loads((ROOT / "outputs" / "model_results" / "training_history.json").read_text(encoding="utf-8"))
    sales = analyze_sales()
    profit = analyze_profit()
    gemini = validate_model()

    test_run = subprocess.run(
        ["python", "-m", "pytest", "-q"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    test_output = (test_run.stdout + "\n" + test_run.stderr).strip()

    pdf_path = OUT / "ManagerAI_Final_Report.pdf"
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="CodeSmall", parent=styles["Code"], fontSize=5.5, leading=6.5))
    story = []

    story.append(Paragraph("ManagerAI", styles["Title"]))
    story.append(Spacer(1, 8 * mm))
    story.append(Paragraph("Intelligent Business Management Assistant", styles["Heading1"]))
    story.append(Spacer(1, 8 * mm))
    story.append(Paragraph("AIGW201 Introduction to AI", styles["Heading2"]))
    story.append(Paragraph("Complete implementation and academic evidence report", styles["Normal"]))
    story.append(Spacer(1, 20 * mm))
    story.append(Paragraph("Generated from actual project execution", styles["Normal"]))
    story.append(PageBreak())

    sections = [
        ("2. Executive Summary", "ManagerAI combines data auditing, a reusable preprocessing pipeline, genuine regression/classification/segmentation models, a Streamlit business intelligence interface, and an approved Gemini tool workflow. Offline mode uses real executed Python analytics."),
        ("3. Introduction", "This report documents a complete ManagerAI implementation using the actual data supplied in the project folder. No raw rows were replaced or synthesized."),
        ("4. Problem and Scope", "The platform supports business managers through dataset inspection, sales/profit/customer analytics, predictions, segmentation, and natural-language tool execution."),
        ("5. Dataset Audit", f"{len(inventory)} datasets were discovered and audited. The inventory and quality outputs are generated under outputs/data_audit/."),
        ("6. Architecture", "The application separates registry/audit, pipeline, analytics, models, chatbot tools, Streamlit UI, tests, outputs, and report generation."),
        ("7. Data Pipeline", "The pipeline stages are ingestion, validation, missing-value analysis, duplicate detection, cleaning, type/feature preparation, train/test work, model preparation, training/evaluation, and processed export."),
        ("8. Data Cleaning and Quality", f"SampleSuperstore: {history['pipeline']['before']['duplicate_rows']} duplicate rows before cleaning and {history['pipeline']['after']['duplicate_rows']} after cleaning; missing cells decreased to {history['pipeline']['after']['missing_cells']}."),
        ("9. Feature Engineering", "Date parsing is available through pipeline feature engineering. Numeric and categorical model pipelines use median/mode imputation, standard scaling, and one-hot encoding where appropriate."),
        ("10. Machine Learning Strategy", "Linear regression was selected for chronological revenue data; logistic/random-forest classifiers were selected for churn/intention tasks; K-Means was selected for customer segmentation."),
        ("11. Revenue Regression Results", json.dumps(history["sales_regression"], indent=2)),
        ("12. Telecom Churn Classification", json.dumps(history["telecom_churn"], indent=2)),
        ("13. Shopper Intention Classification", json.dumps(history["shopper_intention"], indent=2)),
        ("14. Customer Segmentation", json.dumps(history["customer_segmentation"], indent=2)),
        ("15. Business Intelligence Analytics", json.dumps({"sales": sales, "profit": profit}, indent=2)),
        ("16. Gemini Assistant and Function Calling", f"Gemini validation status: {gemini['status']}. The tool registry contains approved functions and argument validation. Exact SDK/API detail is recorded without exposing the API key."),
        ("17. Streamlit Interface", "The app provides Dashboard, Assistant, Data Explorer, Sales, Predictions, Customer, Model Performance, Pipeline, and Settings views."),
        ("18. Testing and Quality Assurance", test_output or "pytest execution did not produce console output."),
        ("19. Security and Privacy", "The .env file is excluded through .gitignore; API keys are hidden by the UI. Tool names and arguments are restricted, and filesystem access is limited to project-relative datasets."),
        ("20. Deployment and Reproducibility", "Setup uses requirements.txt and Streamlit. scripts/run_all.py reproduces the audit/pipeline/models; scripts/generate_report.py reproduces the PDF."),
        ("21. Limitations", "This MVP is evidence-backed. Revenue uses a small 96-row chronological dataset. Telecom recall is limited. Online Gemini availability depends on API/model access."),
        ("22. References", "Scikit-learn documentation; pandas documentation; Streamlit documentation; Google GenAI SDK documentation; reportlab and pypdf documentation."),
        ("23. Appendices", "Appendix A: dataset inventory. Appendix B: code excerpts. Appendix C: generated evidence."),
    ]
    for heading, body in sections:
        section_title(story, styles, heading)
        for paragraph in body.split("\n"):
            story.append(Paragraph(paragraph.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"), styles["Normal"]))
            story.append(Spacer(1, 2 * mm))

    inventory_table = [["Dataset", "Rows", "Columns"]]
    for row in inventory.head(16).itertuples(index=False):
        inventory_table.append([str(row.filename)[:40], str(row.rows), str(row.columns)])
    table = Table(inventory_table, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0b1f3a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 7),
    ]))
    story.append(table)
    story.append(Spacer(1, 5 * mm))

    for image_name in ["regional_sales.png", "category_profit.png", "sales_actual_vs_predicted.png",
                       "churn_confusion_matrix.png", "customer_segments.png"]:
        path = FIG / image_name
        if path.exists():
            story.append(Image(str(path), width=170 * mm, height=85 * mm))
            story.append(Spacer(1, 4 * mm))

    story.append(PageBreak())
    section_title(story, styles, "Appendix B: Selectable Python Source Code")
    code_files = [
        "services/dataset_registry.py",
        "services/audit_service.py",
        "pipeline/pipeline_runner.py",
        "models/training.py",
        "chatbot/chat_engine.py",
        "chatbot/gemini_client.py",
        "app.py",
    ]
    for relative in code_files:
        story.append(Paragraph(relative, styles["Heading2"]))
        text = (ROOT / relative).read_text(encoding="utf-8")
        lines = text.splitlines()
        excerpt = "\n".join(lines[:220])
        story.append(Preformatted(excerpt, styles["CodeSmall"]))
        story.append(Spacer(1, 4 * mm))

    doc.build(story)

    size = pdf_path.stat().st_size
    reader = PdfReader(str(pdf_path))
    text = "\n".join((page.extract_text() or "") for page in reader.pages)
    verification = {
        "pdf": str(pdf_path),
        "bytes": size,
        "megabytes": round(size / (1024 * 1024), 3),
        "pages": len(reader.pages),
        "selectable_text_chars": len(text),
        "under_5_mb": size <= 5 * 1024 * 1024,
        "pytest": test_output,
        "gemini_validation": gemini,
    }
    (OUT / "report_verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
