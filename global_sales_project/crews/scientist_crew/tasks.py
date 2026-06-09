from crewai import Task, Agent


def create_feature_engineering_task(agent: Agent) -> Task:
    return Task(
        description=(
            "Read data/processed/clean_data.csv and artifacts/dataset_contract.json.\n\n"
            "Your responsibilities:\n"
            "1. VALIDATE the clean dataset against the contract:\n"
            "   - All columns declared in the contract must be present.\n"
            "   - Row count must match the contract's declared row count.\n"
            "   - If validation fails, raise a clear error and stop.\n"
            "2. Engineer three new predictive features:\n"
            "   - 'Profit Margin'  = Profit / Sales  (clipped to [-5, 5])\n"
            "   - 'Sales Per Unit' = Sales / Quantity\n"
            "   - 'Discount Impact' = Sales × Discount\n"
            "3. Save the enriched DataFrame to data/processed/features.csv.\n\n"
            "Use the 'Feature Engineering Tool' with trigger='run'."
        ),
        expected_output=(
            "Confirmation that:\n"
            "- Contract validation PASSED (column count and row count match)\n"
            "- Three new features were added\n"
            "- features.csv was saved with the correct shape"
        ),
        agent=agent,
    )


def create_model_training_task(agent: Agent, context_tasks: list) -> Task:
    return Task(
        description=(
            "Read data/processed/features.csv and train two regression models to predict Profit.\n\n"
            "Your responsibilities:\n"
            "1. Select numeric features: Sales, Quantity, Discount, Shipping Cost, Shipping Days, "
            "Order Year, Order Month, Order Quarter, Profit Margin, Sales Per Unit, Discount Impact.\n"
            "2. Select categorical features: Ship Mode, Segment, Market, Region, Category, "
            "Sub-Category, Order Priority.\n"
            "3. Build a sklearn Pipeline for each model with StandardScaler (numeric) + "
            "OneHotEncoder (categorical) preprocessing.\n"
            "4. Train Model A: LinearRegression\n"
            "5. Train Model B: RandomForestRegressor (n_estimators=150, random_state=42)\n"
            "6. Use an 80/20 train/test split with random_state=42.\n"
            "7. Evaluate each model with RMSE, MAE, and R² on the test set.\n"
            "8. Save both pipelines: artifacts/model_lr.joblib and artifacts/model_rf.joblib.\n"
            "9. Copy the best model (highest R²) to artifacts/model.joblib.\n"
            "10. Save all metrics to artifacts/training_results.json.\n\n"
            "Use the 'Model Training Tool' with trigger='run'."
        ),
        expected_output=(
            "A summary table showing RMSE, MAE, and R² for both models, "
            "identifying the best-performing model and confirming all files were saved."
        ),
        agent=agent,
        context=context_tasks,
    )


def create_evaluation_task(agent: Agent, context_tasks: list) -> Task:
    return Task(
        description=(
            "Read artifacts/training_results.json and produce two documentation artefacts:\n\n"
            "1. artifacts/evaluation_report.md — Detailed comparison of both models:\n"
            "   - Results table (RMSE, MAE, R² for each model)\n"
            "   - Side-by-side metric comparisons with ✅/❌ indicators\n"
            "   - A clear verdict on which model wins and why\n"
            "   - List of features used\n"
            "   - Reproducibility notes\n\n"
            "2. artifacts/model_card.md — Full model card for the winning model:\n"
            "   - Model details (type, task, target, framework, file)\n"
            "   - Intended use\n"
            "   - Training data summary\n"
            "   - Performance metrics\n"
            "   - Feature list and preprocessing steps\n"
            "   - Limitations\n"
            "   - Ethical considerations (bias risk, fairness, transparency, privacy)\n\n"
            "Use the 'Model Evaluation and Documentation Tool' with trigger='run'."
        ),
        expected_output=(
            "Confirmation that two files were saved:\n"
            "- artifacts/evaluation_report.md with model comparison and verdict\n"
            "- artifacts/model_card.md with full documentation for the best model"
        ),
        agent=agent,
        context=context_tasks,
    )
