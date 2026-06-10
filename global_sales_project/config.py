import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).parent
load_dotenv(PROJECT_ROOT / ".env")
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "global_superstore.csv"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

CLEAN_DATA_PATH = PROCESSED_DIR / "clean_data.csv"
FEATURES_PATH = PROCESSED_DIR / "features.csv"

EDA_REPORT_PATH = ARTIFACTS_DIR / "eda_report.html"
INSIGHTS_PATH = ARTIFACTS_DIR / "insights.md"
CONTRACT_PATH = ARTIFACTS_DIR / "dataset_contract.json"
TRAINING_RESULTS_PATH = ARTIFACTS_DIR / "training_results.json"
MODEL_LR_PATH = ARTIFACTS_DIR / "model_lr.joblib"
MODEL_RF_PATH = ARTIFACTS_DIR / "model_rf.joblib"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
EVAL_REPORT_PATH = ARTIFACTS_DIR / "evaluation_report.md"
MODEL_CARD_PATH = ARTIFACTS_DIR / "model_card.md"

# Columns dropped during ingestion (decided by Data Ingestion agent)
COLS_TO_DROP = [
    "Row ID",        # sequential counter, zero business value
    "Customer Name", # duplicates Customer ID as a free-text string
    "Product Name",  # ~10k unique values; Category + Sub-Category cover product grouping
    "Postal Code",   # redundant — City, State, Country, Region, Market already cover geography
]


def get_llm():
    from crewai import LLM
    if os.getenv("ANTHROPIC_API_KEY"):
        return LLM(model="anthropic/claude-sonnet-4-6")
    elif os.getenv("OPENAI_API_KEY"):
        return LLM(model="gpt-4o-mini")
    raise EnvironmentError(
        "No LLM API key found. Set ANTHROPIC_API_KEY or OPENAI_API_KEY in your .env file."
    )
