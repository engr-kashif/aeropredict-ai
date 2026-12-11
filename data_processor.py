import pandas as pd

def prepare_events(df):
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    for col in ["start_datetime", "planned_rollout", "actual_rollout"]:
        if col in out:
            out[col] = pd.to_datetime(out[col], errors="coerce")
    if "start_datetime" in out and "actual_rollout" in out:
        out["grounding_hours"] = (
            (out["actual_rollout"].fillna(pd.Timestamp.now()) - out["start_datetime"])
            .dt.total_seconds() / 3600
        ).clip(lower=0)
    else:
        out["grounding_hours"] = 0.0
    if "planned_rollout" in out and "actual_rollout" in out:
        out["delay_hours"] = (
            (out["actual_rollout"] - out["planned_rollout"])
            .dt.total_seconds() / 3600
        ).clip(lower=0)
    else:
        out["delay_hours"] = 0.0
    out["is_delayed"] = out["delay_hours"].fillna(0) > 0
    return out

def validate_upload(uploaded_file):
    name = uploaded_file.name.lower()
    if not (name.endswith(".csv") or name.endswith(".xlsx")):
        raise ValueError("Only CSV and XLSX files are accepted.")
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    return pd.read_excel(uploaded_file)
