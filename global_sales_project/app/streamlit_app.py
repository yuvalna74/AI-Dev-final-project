"""
Global Sales Project — Streamlit Dashboard
Run: streamlit run app/streamlit_app.py
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    CLEAN_DATA_PATH, FEATURES_PATH, EDA_REPORT_PATH,
    INSIGHTS_PATH, CONTRACT_PATH, EVAL_REPORT_PATH,
    MODEL_CARD_PATH, TRAINING_RESULTS_PATH, MODEL_PATH,
)

st.set_page_config(
    page_title="Global Sales AI Dashboard",
    page_icon="📊",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@st.cache_data
def load_clean_data():
    if not CLEAN_DATA_PATH.exists():
        return None
    return pd.read_csv(CLEAN_DATA_PATH)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def read_file(path: Path, fallback: str = "") -> str:
    if path.exists():
        return path.read_text(encoding="utf-8")
    return fallback


def artefact_badge(path: Path) -> str:
    return "✅" if path.exists() else "❌ not yet generated"


# ---------------------------------------------------------------------------
# Sidebar — pipeline status
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("📊 Global Sales Project")
    st.caption("CrewAI · scikit-learn · Streamlit")
    st.divider()
    st.subheader("Pipeline Artefacts")

    artefacts = {
        "clean_data.csv": CLEAN_DATA_PATH,
        "eda_report.html": EDA_REPORT_PATH,
        "insights.md": INSIGHTS_PATH,
        "dataset_contract.json": CONTRACT_PATH,
        "features.csv": FEATURES_PATH,
        "model.joblib": MODEL_PATH,
        "evaluation_report.md": EVAL_REPORT_PATH,
        "model_card.md": MODEL_CARD_PATH,
    }

    for name, path in artefacts.items():
        icon = "✅" if path.exists() else "⬜"
        st.write(f"{icon} `{name}`")

    st.divider()
    st.caption("Run `python flow/main_flow.py` to generate all artefacts.")

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_overview, tab_eda, tab_model, tab_predict = st.tabs([
    "📈 Overview", "🔍 EDA Report", "🤖 Model Results", "🎯 Predict Profit"
])

# ---- Tab 1: Overview -------------------------------------------------------
with tab_overview:
    st.header("Business Overview")
    df = load_clean_data()

    if df is None:
        st.warning("clean_data.csv not found. Run the pipeline first.")
    else:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Sales", f"${df['Sales'].sum():,.0f}")
        col2.metric("Total Profit", f"${df['Profit'].sum():,.0f}")
        col3.metric(
            "Profit Margin",
            f"{df['Profit'].sum() / df['Sales'].sum() * 100:.1f}%",
        )
        col4.metric("Unique Orders", f"{df['Order ID'].nunique():,}")

        col5, col6, col7, col8 = st.columns(4)
        col5.metric("Customers", f"{df['Customer ID'].nunique():,}")
        col6.metric("Countries", f"{df['Country'].nunique()}")
        col7.metric("Avg Shipping Days", f"{df['Shipping Days'].mean():.1f}")
        col8.metric("Order Lines", f"{len(df):,}")

        st.divider()

        col_a, col_b = st.columns(2)

        with col_a:
            st.subheader("Sales by Category")
            cat_data = df.groupby("Category")["Sales"].sum().reset_index()
            st.bar_chart(cat_data.set_index("Category"))

        with col_b:
            st.subheader("Profit by Segment")
            seg_data = df.groupby("Segment")["Profit"].sum().reset_index()
            st.bar_chart(seg_data.set_index("Segment"))

        st.subheader("Annual Sales Trend")
        yearly = df.groupby("Order Year")["Sales"].sum().reset_index()
        st.line_chart(yearly.set_index("Order Year"))

        st.subheader("Profit by Region")
        region_data = (
            df.groupby("Region")["Profit"].sum()
            .sort_values(ascending=False)
            .reset_index()
        )
        st.bar_chart(region_data.set_index("Region"))

# ---- Tab 2: EDA Report -----------------------------------------------------
with tab_eda:
    st.header("Exploratory Data Analysis Report")

    if not EDA_REPORT_PATH.exists():
        st.warning("eda_report.html not yet generated. Run the pipeline first.")
    else:
        html_content = EDA_REPORT_PATH.read_text(encoding="utf-8")
        st.components.v1.html(html_content, height=900, scrolling=True)

    st.divider()
    st.subheader("Business Insights")
    insights_text = read_file(INSIGHTS_PATH, "_insights.md not yet generated._")
    st.markdown(insights_text)

# ---- Tab 3: Model Results ---------------------------------------------------
with tab_model:
    st.header("Model Evaluation")

    if TRAINING_RESULTS_PATH.exists():
        results = json.loads(TRAINING_RESULTS_PATH.read_text(encoding="utf-8"))
        models = results["models"]
        best = results["best_model"]

        st.success(f"Best model: **{best}**")

        metrics_df = pd.DataFrame(models).T.rename_axis("Model").reset_index()
        st.dataframe(metrics_df, use_container_width=True)

        col_a, col_b, col_c = st.columns(3)
        col_a.metric("LR — R²", f"{models['LinearRegression']['r2']:.4f}")
        col_b.metric("RF — R²", f"{models['RandomForest']['r2']:.4f}")
        col_c.metric("Best Model", best)
    else:
        st.info("Training results not yet available. Run the pipeline first.")

    st.divider()

    col_ev, col_mc = st.columns(2)
    with col_ev:
        st.subheader("Evaluation Report")
        eval_text = read_file(EVAL_REPORT_PATH, "_evaluation_report.md not yet generated._")
        st.markdown(eval_text)

    with col_mc:
        st.subheader("Model Card")
        card_text = read_file(MODEL_CARD_PATH, "_model_card.md not yet generated._")
        st.markdown(card_text)

# ---- Tab 4: Predict Profit --------------------------------------------------
with tab_predict:
    st.header("Predict Profit for a New Order")

    model = load_model()
    df_ref = load_clean_data()

    if model is None or df_ref is None:
        st.warning("Model or dataset not available. Run the full pipeline first.")
    else:
        st.info(
            "Enter order details below. The model will estimate the expected profit "
            "based on patterns learned from historical orders."
        )

        with st.form("prediction_form"):
            col1, col2, col3 = st.columns(3)

            with col1:
                sales = st.number_input("Sales ($)", min_value=0.0, value=500.0, step=10.0)
                quantity = st.number_input("Quantity", min_value=1, value=2, step=1)
                discount = st.slider("Discount", 0.0, 0.8, 0.1, step=0.05)
                shipping_cost = st.number_input("Shipping Cost ($)", min_value=0.0, value=15.0)
                shipping_days = st.number_input("Shipping Days", min_value=0, value=3, step=1)

            with col2:
                order_year = st.selectbox("Order Year", sorted(df_ref["Order Year"].dropna().unique().astype(int).tolist()), index=0)
                order_month = st.selectbox("Order Month", list(range(1, 13)), index=5)
                order_quarter = st.selectbox("Order Quarter", [1, 2, 3, 4], index=1)
                ship_mode = st.selectbox("Ship Mode", sorted(df_ref["Ship Mode"].dropna().unique().tolist()))
                segment = st.selectbox("Segment", sorted(df_ref["Segment"].dropna().unique().tolist()))

            with col3:
                market = st.selectbox("Market", sorted(df_ref["Market"].dropna().unique().tolist()))
                region = st.selectbox("Region", sorted(df_ref["Region"].dropna().unique().tolist()))
                category = st.selectbox("Category", sorted(df_ref["Category"].dropna().unique().tolist()))
                sub_category = st.selectbox("Sub-Category", sorted(df_ref["Sub-Category"].dropna().unique().tolist()))
                order_priority = st.selectbox("Order Priority", sorted(df_ref["Order Priority"].dropna().unique().tolist()))

            submitted = st.form_submit_button("Predict Profit", type="primary", use_container_width=True)

        if submitted:
            profit_margin_est = (sales * (1 - discount) - shipping_cost) / max(sales, 1)
            sales_per_unit = sales / max(quantity, 1)
            discount_impact = sales * discount

            input_data = pd.DataFrame([{
                "Sales": sales,
                "Quantity": quantity,
                "Discount": discount,
                "Shipping Cost": shipping_cost,
                "Shipping Days": shipping_days,
                "Order Year": order_year,
                "Order Month": order_month,
                "Order Quarter": order_quarter,
                "Profit Margin": profit_margin_est,
                "Sales Per Unit": sales_per_unit,
                "Discount Impact": discount_impact,
                "Ship Mode": ship_mode,
                "Segment": segment,
                "Market": market,
                "Region": region,
                "Category": category,
                "Sub-Category": sub_category,
                "Order Priority": order_priority,
            }])

            try:
                prediction = model.predict(input_data)[0]
                margin_pct = prediction / sales * 100 if sales > 0 else 0

                st.divider()
                res_col1, res_col2, res_col3 = st.columns(3)
                res_col1.metric("Predicted Profit", f"${prediction:,.2f}")
                res_col2.metric("Predicted Margin", f"{margin_pct:.1f}%")
                res_col3.metric(
                    "Signal",
                    "Profitable ✅" if prediction > 0 else "Loss-making ⚠️",
                )

                if prediction < 0:
                    st.warning(
                        "This combination of discount and shipping cost is predicted to result "
                        "in a loss. Consider reducing the discount or adjusting pricing."
                    )
                elif margin_pct > 20:
                    st.success("Strong margin. This order configuration looks healthy.")
                else:
                    st.info("Positive but thin margin. Monitor costs carefully.")

            except Exception as e:
                st.error(f"Prediction failed: {e}")
