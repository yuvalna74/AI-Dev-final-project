from crewai import Task
from crewai import Agent


def create_ingestion_task(agent: Agent) -> Task:
    return Task(
        description=(
            "Load the raw dataset from data/raw/global_superstore.csv.\n\n"
            "Your responsibilities:\n"
            "1. Strip whitespace from column names and string values.\n"
            "2. DROP the following columns that add no modelling value:\n"
            "   - 'Row ID'        — pure sequential counter, zero business meaning\n"
            "   - 'Customer Name' — duplicates Customer ID as a free-text string\n"
            "   - 'Product Name'  — ~10,000 unique values; Category + Sub-Category capture product type\n"
            "   - 'Postal Code'   — redundant with City, State, Country, Region, Market\n"
            "3. Parse 'Order Date' and 'Ship Date' (format DD-MM-YYYY) as proper datetime objects.\n"
            "4. Engineer new features: Order Year, Order Month, Order Quarter.\n"
            "5. Calculate Shipping Days = Ship Date − Order Date (clipped to ≥ 0), then drop Ship Date.\n"
            "6. Fill missing numeric values with column median; missing categoricals with 'Unknown'.\n"
            "7. Remove duplicate rows.\n"
            "8. Save the result to data/processed/clean_data.csv.\n\n"
            "Use the 'Data Ingestion and Cleaning Tool' with trigger='run'."
        ),
        expected_output=(
            "A concise summary confirming:\n"
            "- Original shape vs cleaned shape\n"
            "- Which columns were dropped and which were added\n"
            "- Number of missing values before and after\n"
            "- Number of duplicates removed\n"
            "- Confirmation that clean_data.csv was saved"
        ),
        agent=agent,
    )


def create_eda_task(agent: Agent, context_tasks: list) -> Task:
    return Task(
        description=(
            "Perform exploratory data analysis on data/processed/clean_data.csv.\n\n"
            "Your responsibilities:\n"
            "1. Compute key KPIs: total sales, total profit, profit margin, unique orders, "
            "unique customers, number of countries, average shipping days.\n"
            "2. Compute descriptive statistics for all numeric columns.\n"
            "3. Generate 6 charts:\n"
            "   - Total Sales by Category (bar chart)\n"
            "   - Total Profit by Region (bar chart, green/red for positive/negative)\n"
            "   - Monthly Sales Trend (line chart)\n"
            "   - Sales vs Profit scatter plot\n"
            "   - Customer Segment distribution (pie chart)\n"
            "   - Discount Rate vs Profit scatter plot\n"
            "4. Combine KPIs, stats table, and charts into a polished self-contained HTML file.\n"
            "5. Save to artifacts/eda_report.html.\n\n"
            "Use the 'EDA Report Generator Tool' with trigger='run'."
        ),
        expected_output=(
            "Confirmation that artifacts/eda_report.html was created, listing:\n"
            "- The 7 KPIs computed\n"
            "- The 6 charts included\n"
            "- File save path"
        ),
        agent=agent,
        context=context_tasks,
    )


def create_insights_task(agent: Agent, context_tasks: list) -> Task:
    return Task(
        description=(
            "Analyse data/processed/clean_data.csv and produce two governance artefacts:\n\n"
            "1. artifacts/insights.md — Business insights including:\n"
            "   - Executive summary table (sales, profit, margin, orders, avg shipping days)\n"
            "   - Annual sales trend\n"
            "   - Category, region, and segment performance\n"
            "   - Top 5 and bottom 5 sub-categories by profit\n"
            "   - Discount impact analysis\n"
            "   - At least 5 actionable recommendations\n\n"
            "2. artifacts/dataset_contract.json — Schema contract for the Data Scientist crew:\n"
            "   - Dataset metadata (rows, columns, source)\n"
            "   - Per-column schema (dtype, nullable, unique count, min/max/mean for numerics, "
            "sample values for categoricals)\n"
            "   - Data constraints and assumptions\n"
            "   - Target variable declaration (Profit)\n"
            "   - Lists of dropped and engineered columns\n\n"
            "Use the 'Business Insights and Contract Generator Tool' with trigger='run'."
        ),
        expected_output=(
            "Confirmation that both files were saved:\n"
            "- artifacts/insights.md with executive summary and recommendations\n"
            "- artifacts/dataset_contract.json with full schema and constraints"
        ),
        agent=agent,
        context=context_tasks,
    )
