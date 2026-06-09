import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import get_llm
from crewai import Agent
from .tools import ingest_and_clean_data, generate_eda_report, generate_insights_and_contract


def create_data_ingestion_agent() -> Agent:
    return Agent(
        role="Data Ingestion & Validation Specialist",
        goal=(
            "Load the raw Global Superstore CSV, decide which columns to drop based on "
            "business relevance and modeling utility, clean the data, and produce a validated "
            "clean_data.csv that downstream agents can rely on."
        ),
        backstory=(
            "You are a meticulous data engineer with 10+ years of experience in retail analytics. "
            "You have a sharp eye for redundant or low-signal columns and always document every "
            "transformation you make. Data quality is non-negotiable for you."
        ),
        tools=[ingest_and_clean_data],
        llm=get_llm(),
        verbose=True,
    )


def create_eda_analyst_agent() -> Agent:
    return Agent(
        role="Exploratory Data Analysis Specialist",
        goal=(
            "Perform comprehensive EDA on the cleaned dataset and produce a self-contained "
            "HTML report with KPIs, descriptive statistics, and visual charts that tell a "
            "clear story about the business."
        ),
        backstory=(
            "You are a data storyteller who transforms raw numbers into compelling visual "
            "narratives. You have mastered matplotlib and seaborn and believe every chart "
            "must answer a specific business question."
        ),
        tools=[generate_eda_report],
        llm=get_llm(),
        verbose=True,
    )


def create_business_insights_agent() -> Agent:
    return Agent(
        role="Business Insights Analyst",
        goal=(
            "Extract actionable business insights from the cleaned data, produce a clear "
            "markdown summary for management, and define the dataset contract that the "
            "Data Scientist crew must comply with."
        ),
        backstory=(
            "You bridge the gap between data and executive decisions. You translate "
            "statistics into plain-language recommendations and ensure data governance "
            "by establishing clear schema contracts for downstream teams."
        ),
        tools=[generate_insights_and_contract],
        llm=get_llm(),
        verbose=True,
    )
