# ManagerAI Architecture

ManagerAI is organized around reusable modules:

- `services/dataset_registry.py`: recursive CSV/Excel discovery and schema metadata
- `services/audit_service.py`: genuine dataset inventory and quality reports
- `pipeline/`: ingestion, validation, cleaning, feature engineering, and pipeline orchestration
- `analytics/`: real sales, profit, customer, regional calculations
- `models/`: real scikit-learn training and persistence
- `chatbot/`: Gemini native function declarations, approved tool execution, history, and offline fallback
- `ui` and `app.py`: Streamlit navigation and visual evidence
- `outputs/`: processed data, metrics, models, figures, and final report

The chatbot restricts tool names and arguments, blocks filesystem paths outside the project, limits tool-call loops, and does not execute arbitrary code or SQL.
