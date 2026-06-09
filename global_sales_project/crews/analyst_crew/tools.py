import json
import base64
import io
import sys
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from crewai.tools import tool

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import (
    RAW_DATA_PATH, CLEAN_DATA_PATH, PROCESSED_DIR, ARTIFACTS_DIR,
    EDA_REPORT_PATH, INSIGHTS_PATH, CONTRACT_PATH, COLS_TO_DROP,
)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return encoded


# ---------------------------------------------------------------------------
# Tool 1 — Data Ingestion & Cleaning
# ---------------------------------------------------------------------------

@tool("Data Ingestion and Cleaning Tool")
def ingest_and_clean_data(trigger: str = "run") -> str:
    """
    Loads the raw global_superstore.csv, drops unnecessary columns (Row ID,
    Customer Name, Product Name, Postal Code), parses dates, engineers
    Order Year / Month / Quarter and Shipping Days features, handles missing
    values, removes duplicates, and saves data/processed/clean_data.csv.
    Call this tool with trigger='run' to execute the full ingestion pipeline.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    if not RAW_DATA_PATH.exists():
        return f"ERROR: Raw data file not found at {RAW_DATA_PATH}"

    df = pd.read_csv(RAW_DATA_PATH, encoding="latin-1")
    df.columns = df.columns.str.strip()
    for col in df.select_dtypes("object").columns:
        df[col] = df[col].str.strip()

    initial_shape = df.shape

    # Drop unnecessary columns
    dropped = [c for c in COLS_TO_DROP if c in df.columns]
    df = df.drop(columns=dropped)

    # Parse dates (format DD-MM-YYYY)
    for date_col in ["Order Date", "Ship Date"]:
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col], format="%d-%m-%Y", errors="coerce")

    # Engineer date features
    if "Order Date" in df.columns:
        df["Order Year"] = df["Order Date"].dt.year
        df["Order Month"] = df["Order Date"].dt.month
        df["Order Quarter"] = df["Order Date"].dt.quarter

    # Derive shipping days then drop Ship Date
    if "Ship Date" in df.columns and "Order Date" in df.columns:
        df["Shipping Days"] = (df["Ship Date"] - df["Order Date"]).dt.days.clip(lower=0)
        df = df.drop(columns=["Ship Date"])

    # Handle missing values
    missing_before = int(df.isnull().sum().sum())
    for col in df.select_dtypes(include="number").columns:
        df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].fillna("Unknown")
    missing_after = int(df.isnull().sum().sum())

    # Remove duplicates
    dups = int(df.duplicated().sum())
    df = df.drop_duplicates()

    df.to_csv(CLEAN_DATA_PATH, index=False)

    return (
        f"Data ingestion complete.\n"
        f"  Raw shape        : {initial_shape}\n"
        f"  Clean shape      : {df.shape}\n"
        f"  Columns dropped  : {dropped}\n"
        f"  Columns added    : Order Year, Order Month, Order Quarter, Shipping Days\n"
        f"  Missing filled   : {missing_before} → {missing_after}\n"
        f"  Duplicates removed: {dups}\n"
        f"  Saved to         : {CLEAN_DATA_PATH}"
    )


# ---------------------------------------------------------------------------
# Tool 2 — EDA Report Generator
# ---------------------------------------------------------------------------

@tool("EDA Report Generator Tool")
def generate_eda_report(trigger: str = "run") -> str:
    """
    Reads data/processed/clean_data.csv and generates a self-contained HTML EDA
    report with KPIs, descriptive statistics, and 6 embedded charts.
    Saves the report to artifacts/eda_report.html.
    Call this tool with trigger='run' to generate the report.
    """
    if not CLEAN_DATA_PATH.exists():
        return f"ERROR: clean_data.csv not found. Run the ingestion tool first."

    df = pd.read_csv(CLEAN_DATA_PATH)
    df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce")

    charts = []

    # 1. Sales by Category
    fig, ax = plt.subplots(figsize=(7, 4))
    cat_sales = df.groupby("Category")["Sales"].sum().sort_values(ascending=False)
    sns.barplot(x=cat_sales.index, y=cat_sales.values, hue=cat_sales.index,
                palette="Blues_d", legend=False, ax=ax)
    ax.set_title("Total Sales by Category", fontsize=13)
    ax.set_ylabel("Total Sales ($)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    charts.append(("Sales by Category", _fig_to_base64(fig)))

    # 2. Profit by Region
    fig, ax = plt.subplots(figsize=(10, 4))
    reg_profit = df.groupby("Region")["Profit"].sum().sort_values(ascending=False)
    colors = ["#27ae60" if v > 0 else "#e74c3c" for v in reg_profit.values]
    ax.bar(reg_profit.index, reg_profit.values, color=colors)
    ax.set_title("Total Profit by Region", fontsize=13)
    ax.set_ylabel("Total Profit ($)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    charts.append(("Profit by Region", _fig_to_base64(fig)))

    # 3. Monthly Sales Trend
    fig, ax = plt.subplots(figsize=(11, 4))
    monthly = (
        df.groupby(["Order Year", "Order Month"])["Sales"]
        .sum()
        .reset_index()
    )
    monthly["Period"] = pd.to_datetime(
        monthly[["Order Year", "Order Month"]].rename(
            columns={"Order Year": "year", "Order Month": "month"}
        ).assign(day=1)
    )
    ax.plot(monthly["Period"], monthly["Sales"], marker="o", linewidth=1.8, color="#2980b9")
    ax.set_title("Monthly Sales Trend", fontsize=13)
    ax.set_ylabel("Total Sales ($)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    plt.xticks(rotation=45)
    plt.tight_layout()
    charts.append(("Monthly Sales Trend", _fig_to_base64(fig)))

    # 4. Sales vs Profit scatter
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(df["Sales"], df["Profit"], alpha=0.25, s=8, color="#8e44ad")
    ax.axhline(0, color="#e74c3c", linestyle="--", linewidth=0.9)
    ax.set_title("Sales vs Profit (per order line)", fontsize=13)
    ax.set_xlabel("Sales ($)")
    ax.set_ylabel("Profit ($)")
    plt.tight_layout()
    charts.append(("Sales vs Profit", _fig_to_base64(fig)))

    # 5. Customer Segment pie
    fig, ax = plt.subplots(figsize=(6, 5))
    seg = df["Segment"].value_counts()
    ax.pie(seg.values, labels=seg.index, autopct="%1.1f%%", startangle=90,
           colors=["#3498db", "#e67e22", "#2ecc71"])
    ax.set_title("Orders by Customer Segment", fontsize=13)
    charts.append(("Customer Segment Distribution", _fig_to_base64(fig)))

    # 6. Discount vs Profit
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(df["Discount"], df["Profit"], alpha=0.25, s=8, color="#e67e22")
    ax.axhline(0, color="#e74c3c", linestyle="--", linewidth=0.9)
    ax.set_title("Discount Rate vs Profit", fontsize=13)
    ax.set_xlabel("Discount Rate")
    ax.set_ylabel("Profit ($)")
    plt.tight_layout()
    charts.append(("Discount vs Profit", _fig_to_base64(fig)))

    # Build HTML
    desc_html = df.describe().round(2).to_html(classes="table", border=0)

    charts_html = "\n".join(
        f'<div class="chart-card"><h3>{title}</h3>'
        f'<img src="data:image/png;base64,{b64}" alt="{title}"/></div>'
        for title, b64 in charts
    )

    total_sales = df["Sales"].sum()
    total_profit = df["Profit"].sum()

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<title>Global Superstore — EDA Report</title>
<style>
  body{{font-family:Arial,sans-serif;background:#f5f6fa;color:#2d3436;margin:0;padding:24px}}
  .container{{max-width:1200px;margin:0 auto}}
  h1{{color:#2c3e50;border-bottom:3px solid #3498db;padding-bottom:10px}}
  h2{{color:#34495e;margin-top:40px}}
  h3{{color:#555;margin-bottom:8px}}
  .meta{{color:#888;font-size:.9em;margin-bottom:30px}}
  .kpi-row{{display:flex;gap:16px;flex-wrap:wrap;margin:20px 0}}
  .kpi{{background:#fff;padding:18px 24px;border-radius:10px;box-shadow:0 2px 8px rgba(0,0,0,.08);min-width:140px;text-align:center}}
  .kpi-val{{font-size:1.7em;font-weight:700;color:#3498db}}
  .kpi-lbl{{color:#777;font-size:.8em;margin-top:4px}}
  .stats-box{{background:#fff;padding:20px;border-radius:10px;box-shadow:0 2px 8px rgba(0,0,0,.08);overflow-x:auto;margin:20px 0}}
  .table{{border-collapse:collapse;width:100%;font-size:.83em}}
  .table th{{background:#3498db;color:#fff;padding:8px 12px;text-align:right}}
  .table td{{padding:6px 12px;border-bottom:1px solid #eee;text-align:right}}
  .table tr:nth-child(even){{background:#f8f9fa}}
  .charts-grid{{display:flex;flex-wrap:wrap;gap:20px;margin:20px 0}}
  .chart-card{{background:#fff;padding:18px;border-radius:10px;box-shadow:0 2px 8px rgba(0,0,0,.08);flex:1 1 46%}}
  .chart-card img{{max-width:100%;height:auto}}
</style>
</head>
<body>
<div class="container">
  <h1>Global Superstore — EDA Report</h1>
  <p class="meta">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} &nbsp;|&nbsp;
     Rows: {len(df):,} &nbsp;|&nbsp; Columns: {len(df.columns)}</p>

  <h2>Key Performance Indicators</h2>
  <div class="kpi-row">
    <div class="kpi"><div class="kpi-val">${total_sales:,.0f}</div><div class="kpi-lbl">Total Sales</div></div>
    <div class="kpi"><div class="kpi-val">${total_profit:,.0f}</div><div class="kpi-lbl">Total Profit</div></div>
    <div class="kpi"><div class="kpi-val">{total_profit/total_sales*100:.1f}%</div><div class="kpi-lbl">Profit Margin</div></div>
    <div class="kpi"><div class="kpi-val">{df['Order ID'].nunique():,}</div><div class="kpi-lbl">Unique Orders</div></div>
    <div class="kpi"><div class="kpi-val">{df['Customer ID'].nunique():,}</div><div class="kpi-lbl">Customers</div></div>
    <div class="kpi"><div class="kpi-val">{df['Country'].nunique()}</div><div class="kpi-lbl">Countries</div></div>
    <div class="kpi"><div class="kpi-val">{int(df['Shipping Days'].mean())}</div><div class="kpi-lbl">Avg Shipping Days</div></div>
  </div>

  <h2>Descriptive Statistics</h2>
  <div class="stats-box">{desc_html}</div>

  <h2>Visual Analysis</h2>
  <div class="charts-grid">{charts_html}</div>
</div>
</body>
</html>"""

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    EDA_REPORT_PATH.write_text(html, encoding="utf-8")

    return (
        f"EDA report generated.\n"
        f"  Charts created : {len(charts)}\n"
        f"  Saved to       : {EDA_REPORT_PATH}"
    )


# ---------------------------------------------------------------------------
# Tool 3 — Business Insights & Dataset Contract
# ---------------------------------------------------------------------------

@tool("Business Insights and Contract Generator Tool")
def generate_insights_and_contract(trigger: str = "run") -> str:
    """
    Reads data/processed/clean_data.csv, derives key business insights, writes
    artifacts/insights.md with executive-level findings and recommendations,
    and writes artifacts/dataset_contract.json with the full schema contract
    for the Data Scientist crew.
    Call this tool with trigger='run' to generate both files.
    """
    if not CLEAN_DATA_PATH.exists():
        return "ERROR: clean_data.csv not found. Run the ingestion tool first."

    df = pd.read_csv(CLEAN_DATA_PATH)
    df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce")

    total_sales = df["Sales"].sum()
    total_profit = df["Profit"].sum()
    margin = total_profit / total_sales * 100

    years = sorted(df["Order Year"].dropna().unique().astype(int).tolist())
    yearly_sales = df.groupby("Order Year")["Sales"].sum()
    yoy_lines = "\n".join(f"  - {int(y)}: ${yearly_sales[y]:,.0f}" for y in years)

    top_cat_sales = df.groupby("Category")["Sales"].sum().idxmax()
    worst_cat_profit = df.groupby("Category")["Profit"].sum().idxmin()
    top_region = df.groupby("Region")["Profit"].sum().idxmax()
    worst_region = df.groupby("Region")["Profit"].sum().idxmin()
    top_segment = df.groupby("Segment")["Sales"].sum().idxmax()

    top5_sub = df.groupby("Sub-Category")["Profit"].sum().sort_values(ascending=False).head(5)
    worst5_sub = df.groupby("Sub-Category")["Profit"].sum().sort_values().head(5)

    heavy_discount_profit = df[df["Discount"] > 0.3]["Profit"].sum()
    avg_ship_days = df["Shipping Days"].mean()

    top5_lines = "\n".join(f"  - {k}: ${v:,.0f}" for k, v in top5_sub.items())
    worst5_lines = "\n".join(f"  - {k}: ${v:,.0f}" for k, v in worst5_sub.items())

    insights_md = f"""# Global Superstore — Business Insights
*Generated: {datetime.now().strftime('%Y-%m-%d')}*

## Executive Summary
The Global Superstore dataset captures **{df['Order ID'].nunique():,} orders** from
**{df['Customer ID'].nunique():,} customers** across **{df['Country'].nunique()} countries**,
spanning {years[0]}–{years[-1]}.

| Metric | Value |
|--------|-------|
| Total Sales | ${total_sales:,.0f} |
| Total Profit | ${total_profit:,.0f} |
| Overall Profit Margin | {margin:.1f}% |
| Total Order Lines | {len(df):,} |
| Avg Shipping Days | {avg_ship_days:.1f} |

## Annual Sales Trends
{yoy_lines}

## Category Performance
- **Highest-Revenue Category**: {top_cat_sales}
- **Least Profitable Category**: {worst_cat_profit} — requires pricing or discount policy review

## Regional Performance
- **Most Profitable Region**: {top_region}
- **Least Profitable Region**: {worst_region} — investigate operational costs or returns

## Customer Segments
- **Highest-Sales Segment**: {top_segment}

## Top 5 Sub-Categories by Profit
{top5_lines}

## Bottom 5 Sub-Categories by Profit (Loss Leaders)
{worst5_lines}

## Discount Impact Analysis
Orders with discount > 30% generated cumulative profit of **${heavy_discount_profit:,.0f}**,
confirming that aggressive discounting significantly erodes margins.

## Recommendations
1. Re-evaluate discount policies for {worst_cat_profit} — apply a discount ceiling of 20%.
2. Investigate the **{worst_region}** region for fulfilment inefficiencies or excessive returns.
3. Prioritise growth investment in **{top_region}** and **{top_segment}** — highest ROI.
4. Review loss-leader sub-categories for discontinuation or re-pricing opportunities.
5. Optimise shipping routes to reduce average shipping days (currently {avg_ship_days:.1f} days).
"""

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    INSIGHTS_PATH.write_text(insights_md, encoding="utf-8")

    # --- Dataset Contract ---
    schema = {}
    for col in df.columns:
        col_info: dict = {
            "dtype": str(df[col].dtype),
            "nullable": bool(df[col].isnull().any()),
            "unique_count": int(df[col].nunique()),
        }
        if df[col].dtype in ["float64", "int64"]:
            col_info["min"] = float(df[col].min())
            col_info["max"] = float(df[col].max())
            col_info["mean"] = round(float(df[col].mean()), 4)
            col_info["median"] = float(df[col].median())
        else:
            col_info["sample_values"] = df[col].dropna().unique()[:5].tolist()
        schema[col] = col_info

    contract = {
        "version": "1.0",
        "created_at": datetime.now().isoformat(),
        "dataset": {
            "name": "global_superstore_clean",
            "source": "global_superstore.csv",
            "rows": int(len(df)),
            "columns": list(df.columns),
            "column_count": int(len(df.columns)),
        },
        "target_variable": "Profit",
        "schema": schema,
        "constraints": [
            "Sales >= 0",
            "Quantity >= 1",
            "Shipping Days >= 0",
            "0.0 <= Discount <= 1.0",
            "Order Date must be a valid date",
        ],
        "assumptions": [
            "Profit can be negative (loss-making orders are valid data)",
            "Each row is one order line item; one Order ID may span multiple rows",
            "Dataset covers global retail sales across 2011–2014",
            "Shipping Days = 0 means same-day fulfilment",
        ],
        "dropped_columns": COLS_TO_DROP,
        "engineered_columns": ["Order Year", "Order Month", "Order Quarter", "Shipping Days"],
    }

    CONTRACT_PATH.write_text(json.dumps(contract, indent=2, default=str), encoding="utf-8")

    return (
        f"Insights and contract generated.\n"
        f"  insights.md          : {INSIGHTS_PATH}\n"
        f"  dataset_contract.json: {CONTRACT_PATH}\n"
        f"  Total Sales          : ${total_sales:,.0f}\n"
        f"  Total Profit         : ${total_profit:,.0f}\n"
        f"  Margin               : {margin:.1f}%"
    )
