from pathlib import Path
import json

import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import joblib

from services.dataset_registry import discover_datasets, read_dataset
from chatbot.chat_engine import ChatEngine
from chatbot.gemini_client import validate_model
from analytics.sales_analysis import analyze_sales
from analytics.profit_analysis import analyze_profit
from analytics.customer_analysis import analyze_customers

ROOT = Path(__file__).resolve().parent
st.set_page_config(
    page_title="ManagerAI - Business intelligence",
    page_icon=":material/analytics:",
    layout="wide",
)

st.sidebar.title("ManagerAI")
page = st.sidebar.radio(
    "Main navigation",
    ["Executive Dashboard", "AI Assistant", "Data Explorer", "Sales Intelligence",
     "ML Predictions", "Customer Intelligence", "Model Performance",
     "Data Pipeline", "System Settings"],
)
st.sidebar.caption("Business intelligence workspace")

if "chat_engine" not in st.session_state:
    st.session_state.chat_engine = ChatEngine()

@st.cache_data
def load_superstore() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "SampleSuperstore.csv")


superstore = load_superstore()

if page == "Executive Dashboard":
    st.title("Executive dashboard", icon=":material/dashboard:")
    sales = analyze_sales()
    profit = analyze_profit()
    c1, c2, c3, c4 = st.columns(4, border=True)
    c1.metric("Total sales", f"${sales['total_sales']:,.0f}", border=True)
    c2.metric("Total profit", f"${profit['total_profit']:,.0f}", border=True)
    c3.metric("Profit margin", f"{profit['profit_margin']:.2%}", border=True)
    c4.metric("Orders", f"{sales['row_count']:,.0f}", border=True)
    left, right = st.columns(2)
    with left:
        category = superstore.groupby("Category")[["Sales", "Profit"]].sum().reset_index()
        with st.container(border=True):
            st.subheader("Sales and profit by category")
            st.echarts_chart(
                {
                    "legend": {},
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": category},
                    "xAxis": {"type": "category"},
                    "yAxis": {},
                    "series": [{"type": "bar", "encode": {"x": "Category", "y": "Sales"}},
                               {"type": "bar", "encode": {"x": "Category", "y": "Profit"}}],
                },
                height=320,
                alt="Category sales and profit, comparing performance across product categories",
            )
    with right:
        region = superstore.groupby("Region")["Sales"].sum().reset_index()
        with st.container(border=True):
            st.subheader("Sales by region")
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                    "dataset": {"source": region},
                    "xAxis": {"type": "category"},
                    "yAxis": {},
                    "series": [{"type": "bar", "encode": {"x": "Region", "y": "Sales"}, "barMaxWidth": 54}],
                },
                height=320,
                alt="Regional sales, with the West region generally leading the dataset",
            )
    with st.container(border=True):
        st.subheader("Key insights")
        st.markdown("- " + max(sales["regional_sales"], key=sales["regional_sales"].get) + " is the highest-sales region.")
        st.markdown("- " + str(profit["loss_making_rows"]) + " orders have negative profit.")
        st.caption("Profit margin is calculated from actual Sales and Profit columns.")

elif page == "AI Assistant":
    st.title("AI assistant", icon=":material/chat:")
    status = validate_model()
    badge_color = "green" if status["status"] == "online" else ("orange" if status["status"] == "offline" else "red")
    st.badge(
        f"{status['status'].title()} · {status['model'] or 'No model configured'}",
        icon=":material/circle:",
        color=badge_color,
    )
    chat_history = st.session_state.chat_engine.history[-10:]
    for message in chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])
    prompt = st.chat_input(
        "Ask about sales, profit, customers, regions, or segments",
        submit_mode="disable",
    )
    if not chat_history:
        selected_suggestion = st.pills(
            "Try a question",
            ["Analyze sales", "Review profit", "Analyze customer churn", "Compare regions"],
            label_visibility="collapsed",
            key="ai_suggestions",
        )
        if selected_suggestion:
            prompt = selected_suggestion
    if prompt:
        with st.chat_message("user"):
            st.write(prompt)
        response = st.session_state.chat_engine.answer(prompt)
        with st.chat_message("assistant"):
            st.markdown(
                response.get("answer")
                or response.get("result", {}).get("answer")
                or "The analysis is complete."
            )
        st.caption("Tool: " + str(response["tool"]) + " · " + response["mode"])
        st.rerun()

elif page == "Data Explorer":
    st.title("Data explorer", icon=":material/database:")
    files = discover_datasets()
    names = [p.name for p in files]
    selected = st.selectbox("Dataset", names)
    df = read_dataset(next(p for p in files if p.name == selected))
    st.caption(f"{len(df):,} rows x {len(df.columns)} columns")
    with st.container(border=True):
        st.dataframe(df, hide_index=True, alt=f"{selected} data preview")
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("Missing values")
            st.dataframe(
                df.isna().sum().rename("missing").loc[lambda s: s > 0],
                alt=f"Missing values in {selected}",
            )
    with c2:
        with st.container(border=True):
            st.subheader("Numerical summary")
            st.dataframe(
                df.select_dtypes(include="number").describe(),
                alt=f"Numerical summary for {selected}",
            )
    st.download_button("Export preview CSV", df.head(500).to_csv(index=False), "preview.csv")

elif page == "Sales Intelligence":
    st.title("Sales intelligence", icon=":material/query_stats:")
    region = st.selectbox("Region", ["All"] + sorted(superstore["Region"].unique().tolist()), key="sales_region")
    category = st.selectbox("Category", ["All"] + sorted(superstore["Category"].unique().tolist()), key="sales_category")
    filtered = superstore.copy()
    if region != "All":
        filtered = filtered[filtered["Region"] == region]
    if category != "All":
        filtered = filtered[filtered["Category"] == category]
    c1, c2, c3 = st.columns(3)
    c1.metric("Sales", f"${filtered['Sales'].sum():,.0f}", border=True)
    c2.metric("Profit", f"${filtered['Profit'].sum():,.0f}", border=True)
    c3.metric("Margin", f"{filtered['Profit'].sum() / filtered['Sales'].sum():.2%}" if filtered["Sales"].sum() else "0%", border=True)
    subcategory = filtered.groupby("Sub-Category")["Sales"].sum().sort_values().reset_index()
    with st.container(border=True):
        st.subheader("Sales by sub-category")
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                "dataset": {"source": subcategory},
                "xAxis": {"type": "value"},
                "yAxis": {"type": "category"},
                "series": [{"type": "bar", "encode": {"x": "Sales", "y": "Sub-Category"}}],
            },
            height=max(300, 22 * len(subcategory)),
            alt="Sales by sub-category for the selected region and category",
        )

elif page == "ML Predictions":
    st.title("ML predictions", icon=":material/model_training:")
    model_choice = st.selectbox("Model", ["Sales Revenue Regression", "Telecom Churn Classification"])
    if model_choice == "Sales Revenue Regression":
        st.write("Enter features used by the trained linear regression model.")
        sales_quantity = st.number_input("Sales quantity", value=12000.0)
        average_cost = st.number_input("Average cost", value=1300.0)
        payroll = st.number_input("Regional annual payroll", value=30000000.0)
        if st.button("Predict revenue"):
            path = ROOT / "models" / "saved" / "sales_regression.joblib"
            model = joblib.load(path)
            prediction = model.predict([[sales_quantity, average_cost, payroll]])[0]
            st.metric("Predicted Revenue", f"${prediction:,.2f}")
    else:
        st.write("Enter numerical telecom customer features.")
        account_weeks = st.number_input("Account weeks", value=100)
        contract = st.selectbox("Contract renewal", [0, 1])
        data_plan = st.selectbox("Data plan", [0, 1])
        data_usage = st.number_input("Data usage", value=2.5)
        calls = st.number_input("Customer service calls", value=1)
        if st.button("Classify customer"):
            df = pd.read_csv(ROOT / "data" / "telecom_churn.csv")
            features = [c for c in df.columns if c != "Churn"]
            defaults = df.drop(columns=["Churn"]).median(numeric_only=True)
            values = defaults.copy()
            values["AccountWeeks"] = account_weeks
            values["ContractRenewal"] = contract
            values["DataPlan"] = data_plan
            values["DataUsage"] = data_usage
            values["CustServCalls"] = calls
            model = joblib.load(ROOT / "models" / "saved" / "telecom_churn_classifier.joblib")
            prediction = int(model.predict(pd.DataFrame([values[features].to_dict()])[features][0:1])[0])
            st.metric("Churn prediction", "Churn" if prediction else "No churn")

elif page == "Customer Intelligence":
    st.title("Customer intelligence", icon=":material/group:")
    tab1, tab2 = st.tabs(["Churn", "Segmentation"])
    with tab1:
        st.json(analyze_customers("data/telecom_churn.csv"))
    with tab2:
        segment_path = ROOT / "outputs" / "model_results" / "customer_segments.csv"
        if segment_path.exists():
            segments = pd.read_csv(segment_path)
            st.scatter_chart(
                segments,
                x="Annual Income (k$)",
                y="Spending Score (1-100)",
                color="Cluster",
                alt="Customer segments by annual income and spending score",
            )

elif page == "Model Performance":
    st.title("Model performance", icon=":material/monitoring:")
    history_path = ROOT / "outputs" / "model_results" / "training_history.json"
    if history_path.exists():
        st.json(json.loads(history_path.read_text(encoding="utf-8")))
    fig_dir = ROOT / "outputs" / "figures"
    for image in sorted(fig_dir.glob("*.png")):
        st.image(str(image), width="stretch", alt=f"{image.stem.replace('_', ' ')} visualization")

elif page == "Data Pipeline":
    st.title("Data pipeline", icon=":material/account_tree:")
    log_path = ROOT / "outputs" / "pipeline_log.json"
    if log_path.exists():
        st.json(json.loads(log_path.read_text(encoding="utf-8")))
    if st.button("Run pipeline on SampleSuperstore"):
        from pipeline.pipeline_runner import run_pipeline
        result = run_pipeline(ROOT / "data" / "SampleSuperstore.csv")
        st.success("Pipeline completed")
        st.json(result)

elif page == "System Settings":
    st.title("System settings", icon=":material/settings:")
    status = validate_model()
    st.write("Gemini status:", status["status"])
    st.write("Configured model:", status["model"])
    st.write("API key: hidden")
    st.write("Dataset root:", str(ROOT / "data"))
