from crewai import Crew, Process
from .agents import (
    create_data_ingestion_agent,
    create_eda_analyst_agent,
    create_business_insights_agent,
)
from .tasks import create_ingestion_task, create_eda_task, create_insights_task


class AnalystCrew:
    """Data Analyst Crew: ingests, cleans, analyses, and documents the dataset."""

    def run(self):
        ingestion_agent = create_data_ingestion_agent()
        eda_agent = create_eda_analyst_agent()
        insights_agent = create_business_insights_agent()

        ingestion_task = create_ingestion_task(ingestion_agent)
        eda_task = create_eda_task(eda_agent, [ingestion_task])
        insights_task = create_insights_task(insights_agent, [ingestion_task, eda_task])

        crew = Crew(
            agents=[ingestion_agent, eda_agent, insights_agent],
            tasks=[ingestion_task, eda_task, insights_task],
            process=Process.sequential,
            verbose=True,
        )
        return crew.kickoff()
