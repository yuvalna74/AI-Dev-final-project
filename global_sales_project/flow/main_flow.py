"""
GlobalSalesFlow — CrewAI Flow orchestrating the full pipeline:

  1. run_analyst_crew   — Data Analyst Crew cleans data, runs EDA, writes contract
  2. validate_handoff   — Checks that required artefacts exist and contract is consistent
  3. run_scientist_crew — Data Scientist Crew engineers features, trains & evaluates models
  4. finalize           — Logs a completion summary
"""

import json
import logging
import sys
from pathlib import Path

from crewai.flow.flow import Flow, start, listen

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    CLEAN_DATA_PATH, CONTRACT_PATH, EDA_REPORT_PATH,
    INSIGHTS_PATH, FEATURES_PATH, MODEL_PATH,
    EVAL_REPORT_PATH, MODEL_CARD_PATH,
)
from crews.analyst_crew.crew import AnalystCrew
from crews.scientist_crew.crew import ScientistCrew

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("GlobalSalesFlow")


class GlobalSalesFlow(Flow):

    # ------------------------------------------------------------------
    # Step 1 — Analyst Crew
    # ------------------------------------------------------------------
    @start()
    def run_analyst_crew(self):
        log.info("=" * 60)
        log.info("STEP 1: Starting Data Analyst Crew")
        log.info("=" * 60)
        result = AnalystCrew().run()
        log.info("Analyst Crew finished.")
        return str(result)

    # ------------------------------------------------------------------
    # Step 2 — Handoff Validation
    # ------------------------------------------------------------------
    @listen(run_analyst_crew)
    def validate_handoff(self, analyst_result: str):
        log.info("=" * 60)
        log.info("STEP 2: Validating handoff artefacts")
        log.info("=" * 60)

        required = {
            "clean_data.csv": CLEAN_DATA_PATH,
            "dataset_contract.json": CONTRACT_PATH,
            "eda_report.html": EDA_REPORT_PATH,
            "insights.md": INSIGHTS_PATH,
        }

        missing = [name for name, path in required.items() if not path.exists()]
        if missing:
            msg = f"HANDOFF VALIDATION FAILED — missing artefacts: {missing}"
            log.error(msg)
            raise FileNotFoundError(msg)

        # Validate contract vs actual clean data
        import pandas as pd
        df = pd.read_csv(CLEAN_DATA_PATH)
        contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))

        contract_cols = set(contract["dataset"]["columns"])
        actual_cols = set(df.columns)
        col_diff = contract_cols.symmetric_difference(actual_cols)
        if col_diff:
            msg = (
                f"HANDOFF VALIDATION FAILED — column mismatch between contract and clean_data.csv. "
                f"Differences: {sorted(col_diff)}"
            )
            log.error(msg)
            raise ValueError(msg)

        log.info("Handoff validation PASSED.")
        log.info("  All required artefacts present.")
        log.info(f"  Contract columns match clean_data.csv ({len(actual_cols)} columns).")
        return "VALIDATION_PASSED"

    # ------------------------------------------------------------------
    # Step 3 — Scientist Crew
    # ------------------------------------------------------------------
    @listen(validate_handoff)
    def run_scientist_crew(self, validation_status: str):
        if validation_status != "VALIDATION_PASSED":
            log.error("Scientist crew aborted: handoff validation did not pass.")
            return "ABORTED"

        log.info("=" * 60)
        log.info("STEP 3: Starting Data Scientist Crew")
        log.info("=" * 60)
        result = ScientistCrew().run()
        log.info("Scientist Crew finished.")
        return str(result)

    # ------------------------------------------------------------------
    # Step 4 — Finalize
    # ------------------------------------------------------------------
    @listen(run_scientist_crew)
    def finalize(self, scientist_result: str):
        log.info("=" * 60)
        log.info("STEP 4: Pipeline complete — final artefact check")
        log.info("=" * 60)

        artefacts = {
            "clean_data.csv": CLEAN_DATA_PATH,
            "features.csv": FEATURES_PATH,
            "eda_report.html": EDA_REPORT_PATH,
            "insights.md": INSIGHTS_PATH,
            "dataset_contract.json": CONTRACT_PATH,
            "model.joblib": MODEL_PATH,
            "evaluation_report.md": EVAL_REPORT_PATH,
            "model_card.md": MODEL_CARD_PATH,
        }

        present = []
        absent = []
        for name, path in artefacts.items():
            if path.exists():
                size_kb = path.stat().st_size / 1024
                present.append(f"  ✅  {name:<30} ({size_kb:.1f} KB)")
            else:
                absent.append(f"  ❌  {name}")

        summary = "\n".join(present + absent)
        log.info(f"Artefact summary:\n{summary}")

        if absent:
            log.warning(f"{len(absent)} artefact(s) missing: {absent}")
        else:
            log.info("All 8 required artefacts produced successfully.")

        return summary


def run():
    """Entry point — kick off the full pipeline."""
    flow = GlobalSalesFlow()
    flow.kickoff()


if __name__ == "__main__":
    run()
