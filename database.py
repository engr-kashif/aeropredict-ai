from pathlib import Path
import sqlite3
import pandas as pd

DB_PATH = Path(__file__).parent / "aeropredict.db"

EVENT_COLUMNS = [
    "reference", "registration", "aircraft_type", "fleet", "operator", "location",
    "start_datetime", "grounding_reason", "defect_description", "operational_status",
    "planned_rollout", "actual_rollout", "closure_status", "check_type",
    "scheduled_activities", "additional_findings", "required_manpower",
    "available_manpower", "required_tooling", "available_tooling", "required_parts",
    "material_status", "engine_status", "component_status", "vendor_status",
    "oem_support", "external_tat_hours", "department", "delay_owner",
    "corrective_action", "preventive_action", "remarks", "data_source"
]

FACTOR_COLUMNS = ["event_reference", "category", "description", "delay_hours", "confirmed"]

def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_connection() as conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS grounding_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            reference TEXT NOT NULL UNIQUE,
            registration TEXT NOT NULL,
            aircraft_type TEXT,
            fleet TEXT,
            operator TEXT,
            location TEXT,
            start_datetime TEXT NOT NULL,
            grounding_reason TEXT,
            defect_description TEXT,
            operational_status TEXT,
            planned_rollout TEXT,
            actual_rollout TEXT,
            closure_status TEXT DEFAULT 'Open',
            check_type TEXT,
            scheduled_activities TEXT,
            additional_findings INTEGER DEFAULT 0,
            required_manpower INTEGER DEFAULT 0,
            available_manpower INTEGER DEFAULT 0,
            required_tooling INTEGER DEFAULT 0,
            available_tooling INTEGER DEFAULT 0,
            required_parts INTEGER DEFAULT 0,
            material_status TEXT,
            engine_status TEXT,
            component_status TEXT,
            vendor_status TEXT,
            oem_support TEXT,
            external_tat_hours REAL DEFAULT 0,
            department TEXT,
            delay_owner TEXT,
            corrective_action TEXT,
            preventive_action TEXT,
            remarks TEXT,
            data_source TEXT DEFAULT 'Actual'
        )
        """)
        conn.execute("""
        CREATE TABLE IF NOT EXISTS delay_factors (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_reference TEXT NOT NULL,
            category TEXT NOT NULL,
            description TEXT,
            delay_hours REAL DEFAULT 0,
            confirmed INTEGER DEFAULT 0,
            FOREIGN KEY(event_reference) REFERENCES grounding_events(reference)
                ON DELETE CASCADE
        )
        """)
        conn.commit()

def load_events():
    with get_connection() as conn:
        return pd.read_sql_query("SELECT * FROM grounding_events ORDER BY start_datetime DESC", conn)

def load_factors():
    with get_connection() as conn:
        return pd.read_sql_query("SELECT * FROM delay_factors", conn)

def save_event(record, event_id=None):
    data = {k: record.get(k) for k in EVENT_COLUMNS}
    if not data.get("reference") or not data.get("registration") or not data.get("start_datetime"):
        raise ValueError("Reference, aircraft registration and grounding start are mandatory.")
    if data.get("planned_rollout") and data.get("start_datetime") and data["planned_rollout"] < data["start_datetime"]:
        raise ValueError("Planned rollout cannot be earlier than grounding start.")
    if data.get("actual_rollout") and data.get("start_datetime") and data["actual_rollout"] < data["start_datetime"]:
        raise ValueError("Actual rollout cannot be earlier than grounding start.")
    with get_connection() as conn:
        if event_id:
            assignments = ", ".join(f"{c}=?" for c in EVENT_COLUMNS)
            conn.execute(f"UPDATE grounding_events SET {assignments} WHERE id=?",
                         [data[c] for c in EVENT_COLUMNS] + [event_id])
        else:
            cols = ", ".join(EVENT_COLUMNS)
            marks = ", ".join("?" for _ in EVENT_COLUMNS)
            conn.execute(f"INSERT INTO grounding_events ({cols}) VALUES ({marks})",
                         [data[c] for c in EVENT_COLUMNS])
        conn.commit()

def delete_event(event_id):
    with get_connection() as conn:
        row = conn.execute("SELECT reference FROM grounding_events WHERE id=?", (event_id,)).fetchone()
        if row:
            conn.execute("DELETE FROM delay_factors WHERE event_reference=?", (row["reference"],))
            conn.execute("DELETE FROM grounding_events WHERE id=?", (event_id,))
        conn.commit()

def replace_factors(reference, factors):
    with get_connection() as conn:
        conn.execute("DELETE FROM delay_factors WHERE event_reference=?", (reference,))
        for factor in factors:
            conn.execute("""INSERT INTO delay_factors
                (event_reference, category, description, delay_hours, confirmed)
                VALUES (?, ?, ?, ?, ?)""",
                (reference, factor["category"], factor.get("description", ""),
                 float(factor.get("delay_hours", 0)), int(factor.get("confirmed", False))))
        conn.commit()

def import_dataframe(df, source="Actual"):
    """Import validated event rows. Duplicate references are rejected, not overwritten."""
    required = {"reference", "registration", "start_datetime"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))
    inserted, rejected = 0, []
    for _, row in df.iterrows():
        record = {c: row.get(c, None) for c in EVENT_COLUMNS}
        record["data_source"] = source
        try:
            save_event(record)
            inserted += 1
        except Exception as exc:
            rejected.append(f"{row.get('reference', 'Unknown')}: {exc}")
    return inserted, rejected
