from crewai import Crew, Process
from .agents import (
    create_feature_engineer_agent,
    create_model_trainer_agent,
    create_model_evaluator_agent,
)
from .tasks import (
    create_feature_engineering_task,
    create_model_training_task,
    create_evaluation_task,
)


class ScientistCrew:
    """Data Scientist Crew: engineers features, trains models, and documents results."""

    def run(self):
        feat_agent = create_feature_engineer_agent()
        trainer_agent = create_model_trainer_agent()
        evaluator_agent = create_model_evaluator_agent()

        feat_task = create_feature_engineering_task(feat_agent)
        training_task = create_model_training_task(trainer_agent, [feat_task])
        eval_task = create_evaluation_task(evaluator_agent, [training_task])

        crew = Crew(
            agents=[feat_agent, trainer_agent, evaluator_agent],
            tasks=[feat_task, training_task, eval_task],
            process=Process.sequential,
            verbose=True,
        )
        return crew.kickoff()
