import pandas as pd

CATEGORIES = [
    "Engine-related delays", "Spare parts/material shortages",
    "Component repair and overhaul delays", "Manpower shortages",
    "Tooling and equipment unavailability", "Maintenance planning deficiencies",
    "Additional maintenance findings", "Technical documentation and engineering support",
    "External vendor delays", "OEM technical support delays",
    "Regulatory and inspection requirements", "Quality assurance and certification delays",
    "Facility and infrastructure constraints", "Other operational causes"
]

def analyse_factors(factors, events):
    if factors is None or factors.empty:
        return pd.DataFrame(columns=["category", "events", "delay_hours", "share_pct", "average_hours"])
    f = factors.copy()
    f["delay_hours"] = pd.to_numeric(f["delay_hours"], errors="coerce").fillna(0).clip(lower=0)
    grouped = f.groupby("category").agg(
        events=("event_reference", "nunique"),
        delay_hours=("delay_hours", "sum"),
        average_hours=("delay_hours", "mean")
    ).reset_index()
    total = grouped["delay_hours"].sum()
    grouped["share_pct"] = (grouped["delay_hours"] / total * 100) if total else 0
    return grouped.sort_values("delay_hours", ascending=False)

def pareto_table(summary):
    if summary.empty:
        return summary
    result = summary.copy()
    total = result["delay_hours"].sum()
    result["cumulative_pct"] = (result["delay_hours"].cumsum() / total * 100) if total else 0
    return result
