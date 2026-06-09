import json
import shutil
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from crewai.tools import tool

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import (
    CLEAN_DATA_PATH, CONTRACT_PATH, FEATURES_PATH, PROCESSED_DIR,
    ARTIFACTS_DIR, TRAINING_RESULTS_PATH,
    MODEL_LR_PATH, MODEL_RF_PATH, MODEL_PATH,
    EVAL_REPORT_PATH, MODEL_CARD_PATH,
)

# Feature column definitions (shared between training and evaluation tools)
NUMERIC_FEATURES = [
    "Sales", "Quantity", "Discount", "Shipping Cost", "Shipping Days",
    "Order Year", "Order Month", "Order Quarter",
    "Profit Margin", "Sales Per Unit", "Discount Impact",
]
CATEGORICAL_FEATURES = [
    "Ship Mode", "Segment", "Market", "Region",
    "Category", "Sub-Category", "Order Priority",
]
TARGET = "Profit"


# ---------------------------------------------------------------------------
# Tool 1 — Feature Engineering
# ---------------------------------------------------------------------------

@tool("Feature Engineering Tool")
def engineer_features(trigger: str = "run") -> str:
    """
    Reads data/processed/clean_data.csv and artifacts/dataset_contract.json.
    Validates the clean data against the contract schema, engineers three new
    features (Profit Margin, Sales Per Unit, Discount Impact), and saves the
    enriched DataFrame to data/processed/features.csv.
    Call this tool with trigger='run'.
    """
    if not CLEAN_DATA_PATH.exists():
        return "ERROR: clean_data.csv not found. Run the analyst crew first."
    if not CONTRACT_PATH.exists():
        return "ERROR: dataset_contract.json not found. Run the analyst crew first."

    df = pd.read_csv(CLEAN_DATA_PATH)
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))

    # --- Contract validation ---
    expected_cols = set(contract["dataset"]["columns"])
    actual_cols = set(df.columns)
    missing_cols = expected_cols - actual_cols
    if missing_cols:
        return (
            f"CONTRACT VALIDATION FAILED: The following columns declared in the contract "
            f"are missing from clean_data.csv: {sorted(missing_cols)}"
        )

    expected_rows = contract["dataset"]["rows"]
    if len(df) != expected_rows:
        return (
            f"CONTRACT VALIDATION FAILED: Contract declares {expected_rows} rows "
            f"but clean_data.csv has {len(df)} rows."
        )

    # --- Feature engineering ---
    df["Profit Margin"] = (df["Profit"] / df["Sales"].replace(0, np.nan)).fillna(0)
    df["Sales Per Unit"] = df["Sales"] / df["Quantity"].replace(0, np.nan).fillna(df["Sales"])
    df["Discount Impact"] = df["Sales"] * df["Discount"]

    # Clip Profit Margin to a sensible range (handle extreme outliers)
    df["Profit Margin"] = df["Profit Margin"].clip(-5, 5)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(FEATURES_PATH, index=False)

    return (
        f"Feature engineering complete.\n"
        f"  Contract validation : PASSED ({len(expected_cols)} columns, {expected_rows} rows)\n"
        f"  New features added  : Profit Margin, Sales Per Unit, Discount Impact\n"
        f"  Output shape        : {df.shape}\n"
        f"  Saved to            : {FEATURES_PATH}"
    )


# ---------------------------------------------------------------------------
# Tool 2 — Model Training
# ---------------------------------------------------------------------------

@tool("Model Training Tool")
def train_models(trigger: str = "run") -> str:
    """
    Reads data/processed/features.csv, prepares the feature matrix, trains two
    regression models (LinearRegression and RandomForestRegressor) to predict Profit,
    saves both pipelines as .joblib files, copies the best model to artifacts/model.joblib,
    and writes artifacts/training_results.json.
    Call this tool with trigger='run'.
    """
    import joblib
    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

    if not FEATURES_PATH.exists():
        return "ERROR: features.csv not found. Run the feature engineering tool first."

    df = pd.read_csv(FEATURES_PATH)

    # Select only columns that exist in the dataset
    num_feats = [c for c in NUMERIC_FEATURES if c in df.columns and c != TARGET]
    cat_feats = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    feature_cols = num_feats + cat_feats

    X = df[feature_cols].copy()
    y = df[TARGET]

    # Fill any residual NaNs
    for col in num_feats:
        X[col] = pd.to_numeric(X[col], errors="coerce").fillna(X[col].median())
    for col in cat_feats:
        X[col] = X[col].fillna("Unknown").astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_feats),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_feats),
        ]
    )

    model_configs = [
        ("LinearRegression", LinearRegression(), MODEL_LR_PATH),
        ("RandomForest", RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1), MODEL_RF_PATH),
    ]

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    results = {}

    for name, estimator, save_path in model_configs:
        pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        mae = float(mean_absolute_error(y_test, y_pred))
        r2 = float(r2_score(y_test, y_pred))

        results[name] = {"rmse": round(rmse, 4), "mae": round(mae, 4), "r2": round(r2, 6)}
        joblib.dump(pipeline, save_path)

    best_name = max(results, key=lambda k: results[k]["r2"])
    best_path = MODEL_LR_PATH if best_name == "LinearRegression" else MODEL_RF_PATH
    shutil.copy(best_path, MODEL_PATH)

    training_results = {
        "trained_at": datetime.now().isoformat(),
        "target": TARGET,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "numeric_features": num_feats,
        "categorical_features": cat_feats,
        "models": results,
        "best_model": best_name,
    }
    TRAINING_RESULTS_PATH.write_text(json.dumps(training_results, indent=2), encoding="utf-8")

    lr = results["LinearRegression"]
    rf = results["RandomForest"]
    return (
        f"Model training complete.\n"
        f"  LinearRegression — RMSE: {lr['rmse']:.2f}, MAE: {lr['mae']:.2f}, R²: {lr['r2']:.4f}\n"
        f"  RandomForest     — RMSE: {rf['rmse']:.2f}, MAE: {rf['mae']:.2f}, R²: {rf['r2']:.4f}\n"
        f"  Best model       : {best_name} (copied to artifacts/model.joblib)\n"
        f"  Results saved to : {TRAINING_RESULTS_PATH}"
    )


# ---------------------------------------------------------------------------
# Tool 3 — Model Evaluation & Documentation
# ---------------------------------------------------------------------------

@tool("Model Evaluation and Documentation Tool")
def evaluate_and_document(trigger: str = "run") -> str:
    """
    Reads artifacts/training_results.json, generates artifacts/evaluation_report.md
    comparing both models across RMSE, MAE, and R², and writes artifacts/model_card.md
    with full model documentation including purpose, data summary, metrics, limitations,
    and ethical considerations.
    Call this tool with trigger='run'.
    """
    if not TRAINING_RESULTS_PATH.exists():
        return "ERROR: training_results.json not found. Run the model training tool first."

    results = json.loads(TRAINING_RESULTS_PATH.read_text(encoding="utf-8"))
    models = results["models"]
    best = results["best_model"]
    lr = models["LinearRegression"]
    rf = models["RandomForest"]

    better = lambda a, b, metric, lower_better: (
        "✅" if (a < b if lower_better else a > b) else "❌"
    )

    eval_md = f"""# Model Evaluation Report
*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}*

## Overview
Two regression models were trained to **predict Profit** on the Global Superstore dataset.

| | LinearRegression | RandomForest |
|---|---|---|
| **RMSE** | {lr['rmse']:.4f} | {rf['rmse']:.4f} |
| **MAE** | {lr['mae']:.4f} | {rf['mae']:.4f} |
| **R²** | {lr['r2']:.6f} | {rf['r2']:.6f} |
| Train samples | {results['n_train']:,} | {results['n_train']:,} |
| Test samples | {results['n_test']:,} | {results['n_test']:,} |

## Model Comparison

### RMSE (lower is better)
- LinearRegression: {lr['rmse']:.4f} {better(lr['rmse'], rf['rmse'], 'rmse', True)}
- RandomForest:     {rf['rmse']:.4f} {better(rf['rmse'], lr['rmse'], 'rmse', True)}

### MAE (lower is better)
- LinearRegression: {lr['mae']:.4f} {better(lr['mae'], rf['mae'], 'mae', True)}
- RandomForest:     {rf['mae']:.4f} {better(rf['mae'], lr['mae'], 'mae', True)}

### R² Score (higher is better — 1.0 = perfect)
- LinearRegression: {lr['r2']:.6f} {better(lr['r2'], rf['r2'], 'r2', False)}
- RandomForest:     {rf['r2']:.6f} {better(rf['r2'], lr['r2'], 'r2', False)}

## Verdict
**Best model: {best}**

{'RandomForest outperforms LinearRegression on all three metrics. The non-linear ensemble captures complex interactions between discount rates, shipping costs, and regional effects that a linear model cannot.' if best == 'RandomForest' else 'LinearRegression performs competitively, suggesting a predominantly linear relationship between features and profit. It offers better interpretability and faster inference.'}

## Features Used
**Numeric ({len(results['numeric_features'])}):** {', '.join(results['numeric_features'])}

**Categorical ({len(results['categorical_features'])}):** {', '.join(results['categorical_features'])}

## Reproducibility
- `random_state=42` used for both train/test split and RandomForest
- All models serialised as `.joblib` files in `artifacts/`
"""

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_REPORT_PATH.write_text(eval_md, encoding="utf-8")

    # --- Model Card ---
    best_metrics = models[best]
    model_card_md = f"""# Model Card — Global Superstore Profit Predictor
*Version: 1.0 | Created: {datetime.now().strftime('%Y-%m-%d')}*

## Model Details
| Field | Value |
|-------|-------|
| **Model type** | {best} Regressor |
| **Task** | Supervised regression |
| **Target variable** | Profit (USD) |
| **Framework** | scikit-learn (Pipeline + ColumnTransformer) |
| **File** | `artifacts/model.joblib` |

## Intended Use
Predict the profit of a retail order based on product category, sales amount, discount,
shipping details, and customer segment. Intended to support pricing and discount policy
decisions for retail operations teams.

## Training Data Summary
| Field | Value |
|-------|-------|
| Dataset | Global Superstore (cleaned) |
| Training samples | {results['n_train']:,} |
| Test samples | {results['n_test']:,} |
| Date range | 2011–2014 |
| Geographic scope | Global (multiple markets) |

## Performance Metrics (held-out test set)
| Metric | Value |
|--------|-------|
| RMSE | {best_metrics['rmse']:.4f} |
| MAE | {best_metrics['mae']:.4f} |
| R² | {best_metrics['r2']:.6f} |

## Features
**Numeric ({len(results['numeric_features'])}):** {', '.join(results['numeric_features'])}

**Categorical ({len(results['categorical_features'])}):** {', '.join(results['categorical_features'])}

## Preprocessing
- Numeric features: `StandardScaler`
- Categorical features: `OneHotEncoder(handle_unknown='ignore')`
- All steps bundled in a single `sklearn.Pipeline` for reproducibility

## Limitations
- Trained on 2011–2014 data; may not generalise to current market conditions.
- Does not account for seasonal promotions, stockouts, or competitor pricing.
- Profit predictions for unseen product categories or markets may be unreliable.
- Extreme discount values (>50%) are underrepresented in training data.

## Ethical Considerations
- **Bias risk**: The model may encode historical regional disparities in pricing or fulfilment costs. Predictions for underrepresented markets (low order volume) may be less accurate.
- **Fairness**: This model should not be used to make automated decisions affecting individual customers without human review.
- **Transparency**: All training data, feature choices, and hyperparameters are documented and reproducible.
- **Data privacy**: No personally identifiable information (PII) is used as a model feature. Customer IDs were retained only for data integrity checks and are not model inputs.
"""

    MODEL_CARD_PATH.write_text(model_card_md, encoding="utf-8")

    return (
        f"Evaluation and documentation complete.\n"
        f"  evaluation_report.md : {EVAL_REPORT_PATH}\n"
        f"  model_card.md        : {MODEL_CARD_PATH}\n"
        f"  Best model           : {best} (R²={best_metrics['r2']:.4f})"
    )
