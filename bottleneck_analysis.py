import pandas as pd

def identify_bottlenecks(events):
    if events is None or events.empty:
        return pd.DataFrame(columns=["reference", "registration", "bottleneck", "severity", "recommended_focus"])
    rows = []
    for _, r in events.iterrows():
        checks = [
            ("Engine", str(r.get("engine_status", "")).lower() in ["unavailable", "awaiting", "delayed"],
             "Confirm engine recovery plan and escalation owner."),
            ("Material", str(r.get("material_status", "")).lower() in ["shortage", "awaiting", "delayed", "not available"],
             "Escalate critical material and verify approved sourcing options."),
            ("Component", str(r.get("component_status", "")).lower() in ["awaiting", "delayed", "unserviceable"],
             "Obtain repair status, committed return date and contingency."),
            ("Manpower", float(r.get("available_manpower") or 0) < float(r.get("required_manpower") or 0),
             "Review shift coverage and availability of appropriately authorised staff."),
            ("Tooling", float(r.get("available_tooling") or 0) < float(r.get("required_tooling") or 0),
             "Confirm serviceability, calibration and allocation of required tooling."),
            ("Vendor", str(r.get("vendor_status", "")).lower() in ["delayed", "overdue", "awaiting"],
             "Escalate overdue vendor action and confirm recovery commitment.")
        ]
        for name, active, action in checks:
            if active:
                severity = "High" if name in ("Engine", "Material") else "Moderate"
                rows.append({"reference": r.get("reference"), "registration": r.get("registration"),
                             "bottleneck": name, "severity": severity, "recommended_focus": action})
    return pd.DataFrame(rows)
