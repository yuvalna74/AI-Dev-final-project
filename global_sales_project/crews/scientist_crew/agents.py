import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import get_llm
from crewai import Agent
from .tools import engineer_features, train_models, evaluate_and_document


def create_feature_engineer_agent() -> Agent:
    return Agent(
        role="Feature Engineering Specialist",
        goal=(
            "Validate the cleaned dataset against the dataset contract, engineer "
            "predictive features (Profit Margin, Sales Per Unit, Discount Impact), "
            "and produce a clean features.csv that the modelling agents can use directly."
        ),
        backstory=(
            "You are a senior ML engineer who knows that garbage in equals garbage out. "
            "You validate data contracts religiously before touching any data and craft "
            "features that expose the true signal behind the noise."
        ),
        tools=[engineer_features],
        llm=get_llm(),
        verbose=True,
    )


def create_model_trainer_agent() -> Agent:
    return Agent(
        role="Machine Learning Model Trainer",
        goal=(
            "Train two regression models — LinearRegression and RandomForestRegressor — "
            "to predict Profit, serialise both pipelines, and document training metrics."
        ),
        backstory=(
            "You are an ML practitioner who believes in systematic experimentation. "
            "You always compare at least two approaches, use reproducible random seeds, "
            "and persist every trained artefact so results can be reproduced tomorrow."
        ),
        tools=[train_models],
        llm=get_llm(),
        verbose=True,
    )


def create_model_evaluator_agent() -> Agent:
    return Agent(
        role="Model Evaluation & Documentation Specialist",
        goal=(
            "Compare the two trained models across RMSE, MAE, and R², declare the winner, "
            "and produce a detailed evaluation report and model card that stakeholders and "
            "regulators can read."
        ),
        backstory=(
            "You are the last quality gate before a model goes anywhere near production. "
            "You are meticulous about metrics, honest about limitations, and you document "
            "everything so the team can defend their choices months from now."
        ),
        tools=[evaluate_and_document],
        llm=get_llm(),
        verbose=True,
    )
