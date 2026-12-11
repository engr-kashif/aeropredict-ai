def recommendations_for_event(event):
    recommendations = []
    def add(condition, title, action):
        if condition:
            recommendations.append({"area": title, "action": action, "basis": "Current event record"})
    add(str(event.get("material_status", "")).lower() in ["shortage", "awaiting", "delayed", "not available"],
        "Material", "Review critical material availability, overdue purchase orders and approved alternate sources.")
    add(str(event.get("engine_status", "")).lower() in ["unavailable", "awaiting", "delayed"],
        "Engine", "Obtain a confirmed engine recovery plan and escalate constraints affecting the critical path.")
    add(str(event.get("component_status", "")).lower() in ["awaiting", "delayed", "unserviceable"],
        "Component", "Confirm repair status, committed turnaround time and contingency arrangements.")
    add(float(event.get("available_manpower") or 0) < float(event.get("required_manpower") or 0),
        "Manpower", "Review shift allocation and availability of appropriately authorised personnel.")
    add(float(event.get("available_tooling") or 0) < float(event.get("required_tooling") or 0),
        "Tooling", "Verify tooling availability, serviceability, calibration and competing demand.")
    add(str(event.get("vendor_status", "")).lower() in ["delayed", "overdue", "awaiting"],
        "Vendor", "Escalate overdue vendor actions and obtain a documented recovery commitment.")
    if not recommendations:
        recommendations.append({"area": "Planning", "action": "Review open tasks, additional findings and critical-path activities against the planned rollout.", "basis": "General review"})
    return recommendations
