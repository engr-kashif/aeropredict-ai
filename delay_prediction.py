import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import precision_score, recall_score, f1_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
import numpy as np

FEATURES = [
    "aircraft_type", "check_type", "additional_findings", "required_manpower",
    "available_manpower", "required_tooling", "available_tooling", "required_parts",
    "engine_status", "material_status", "component_status", "vendor_status",
    "external_tat_hours"
]
CATEGORICAL = ["aircraft_type", "check_type", "engine_status", "material_status",
               "component_status", "vendor_status"]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]

def rules_assessment(payload):
    score, factors = 0, []
    def flag(condition, points, text):
        nonlocal score
        if condition:
            score += points
            factors.append(text)
    flag(payload.get("engine_status") != "Available", 25, "Engine availability is not confirmed.")
    flag(payload.get("material_status") != "Available", 20, "Required material is not fully available.")
    flag(payload.get("component_status") != "Available", 15, "Component availability/repair remains unresolved.")
    flag(payload.get("vendor_status") in ["Delayed", "Awaiting"], 10, "External vendor dependency is unresolved.")
    req, avail = float(payload.get("required_manpower") or 0), float(payload.get("available_manpower") or 0)
    flag(req > 0 and avail < req, 10, "Available manpower is below the stated requirement.")
    treq, tavail = float(payload.get("required_tooling") or 0), float(payload.get("available_tooling") or 0)
    flag(treq > 0 and tavail < treq, 10, "Required tooling is not fully available.")
    flag(int(payload.get("additional_findings") or 0) >= 3, 10, "Multiple additional findings are recorded.")
    score = min(score, 100)
    risk = "Low" if score < 25 else ("Medium" if score < 50 else "High")
    return {"method": "Rules-based assessment (not machine learning)", "risk_score": score,
            "risk": risk, "estimated_extra_hours": None, "factors": factors}

def train_actual_models(events):
    """Only actual operational records with completed rollout dates may be used."""
    if events.empty or "data_source" not in events:
        return {"available": False, "reason": "No source classification is available."}
    actual = events[events["data_source"].fillna("Actual").str.lower() == "actual"].copy()
    actual = actual[actual["planned_rollout"].notna() & actual["actual_rollout"].notna()]
    if len(actual) < 40 or actual["actual_rollout"].nunique() < 2:
        return {"available": False, "reason": f"Insufficient completed actual records ({len(actual)} available; at least 40 required)."}
    actual["target"] = (pd.to_datetime(actual["actual_rollout"]) > pd.to_datetime(actual["planned_rollout"])).astype(int)
    actual["delay_hours_target"] = (
        (pd.to_datetime(actual["actual_rollout"]) - pd.to_datetime(actual["planned_rollout"]))
        .dt.total_seconds() / 3600
    ).clip(lower=0)
    # Chronological split: no random shuffling.
    actual = actual.sort_values("start_datetime")
    split = int(len(actual) * 0.8)
    train, test = actual.iloc[:split], actual.iloc[split:]
    if train["target"].nunique() < 2 or test.empty:
        return {"available": False, "reason": "Chronological split does not contain sufficient target variation."}
    cat = [c for c in CATEGORICAL if c in actual]
    num = [c for c in NUMERIC if c in actual]
    pre = ColumnTransformer([
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("encode", OneHotEncoder(handle_unknown="ignore"))]), cat),
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), num)
    ])
    clf = Pipeline([("pre", pre), ("model", RandomForestClassifier(n_estimators=150, random_state=42,
                                                                    class_weight="balanced"))])
    reg = Pipeline([("pre", pre), ("model", RandomForestRegressor(n_estimators=150, random_state=42))])
    clf.fit(train[cat + num], train["target"])
    pred = clf.predict(test[cat + num])
    metrics = {"precision": float(precision_score(test["target"], pred, zero_division=0)),
               "recall": float(recall_score(test["target"], pred, zero_division=0)),
               "f1": float(f1_score(test["target"], pred, zero_division=0))}
    reg_train = train[train["delay_hours_target"] >= 0]
    reg_test = test[test["delay_hours_target"] >= 0]
    reg.fit(reg_train[cat + num], reg_train["delay_hours_target"])
    reg_pred = reg.predict(reg_test[cat + num])
    metrics["mae_hours"] = float(mean_absolute_error(reg_test["delay_hours_target"], reg_pred))
    metrics["rmse_hours"] = float(np.sqrt(mean_squared_error(reg_test["delay_hours_target"], reg_pred)))
    return {"available": True, "classifier": clf, "regressor": reg, "features": cat + num,
            "metrics": metrics, "records": len(actual)}

def predict(payload, model_bundle=None):
    if model_bundle and model_bundle.get("available"):
        frame = pd.DataFrame([{k: payload.get(k) for k in model_bundle["features"]}])
        clf, reg = model_bundle["classifier"], model_bundle["regressor"]
        probability = float(clf.predict_proba(frame)[0][1])
        hours = max(0.0, float(reg.predict(frame)[0]))
        risk = "Low" if probability < .30 else ("Medium" if probability < .65 else "High")
        return {"method": "Machine-learning model trained on actual operational records",
                "probability": probability, "estimated_extra_hours": hours, "risk": risk,
                "factors": ["Model output; review operational constraints and data quality."]}
    return rules_assessment(payload)
