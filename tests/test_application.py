import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from data_processor import prepare_events
from delay_prediction import rules_assessment
from root_cause_analysis import analyse_factors
from bottleneck_analysis import identify_bottlenecks

def test_rules_assessment_flags_unavailable_engine():
    result = rules_assessment({"engine_status":"Unavailable","material_status":"Available",
                               "component_status":"Available","vendor_status":"Available",
                               "required_manpower":1,"available_manpower":1,
                               "required_tooling":1,"available_tooling":1,"additional_findings":0})
    assert result["risk"] in ["Medium", "High"]
    assert result["risk_score"] >= 25

def test_empty_factor_analysis():
    result = analyse_factors(pd.DataFrame(), pd.DataFrame())
    assert result.empty

def test_prepare_events_delay():
    frame = pd.DataFrame([{"start_datetime":"2026-01-01 00:00:00",
                           "planned_rollout":"2026-01-02 00:00:00",
                           "actual_rollout":"2026-01-03 00:00:00"}])
    result = prepare_events(frame)
    assert result.iloc[0]["delay_hours"] == 24

def test_no_bottlenecks_empty():
    assert identify_bottlenecks(pd.DataFrame()).empty
