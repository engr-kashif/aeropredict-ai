from io import BytesIO
import pandas as pd

def excel_report(events, factors):
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        events.to_excel(writer, index=False, sheet_name="Grounding Events")
        factors.to_excel(writer, index=False, sheet_name="Delay Factors")
    buffer.seek(0)
    return buffer

def csv_report(events):
    return events.to_csv(index=False).encode("utf-8")


def pdf_report(events, factors):
    """Create a compact PDF management summary."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib.units import mm
    from io import BytesIO
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=landscape(A4), rightMargin=12*mm, leftMargin=12*mm,
                            topMargin=12*mm, bottomMargin=12*mm)
    styles = getSampleStyleSheet()
    story = [Paragraph("AeroPredict AI — Grounding Management Summary", styles["Title"]),
             Paragraph("Generated from records currently stored in this application. Validate all data before operational use.", styles["BodyText"]),
             Spacer(1, 8*mm)]
    story.append(Paragraph(f"Grounding events: {len(events)} | Contributing-factor entries: {len(factors)}", styles["Heading2"]))
    cols = [c for c in ["reference", "registration", "aircraft_type", "start_datetime", "planned_rollout", "actual_rollout", "closure_status", "data_source"] if c in events.columns]
    data = [[str(c).replace("_", " ").title() for c in cols]]
    for _, row in events[cols].head(35).iterrows():
        data.append([str(row[c])[:35] if pd.notna(row[c]) else "" for c in cols])
    if len(data) == 1:
        data.append(["No grounding records available"] + [""] * (len(cols)-1))
    table = Table(data, repeatRows=1)
    table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#10243A")),
                               ("TEXTCOLOR", (0,0), (-1,0), colors.white),
                               ("GRID", (0,0), (-1,-1), 0.35, colors.HexColor("#C8D3DF")),
                               ("FONTSIZE", (0,0), (-1,-1), 7), ("VALIGN", (0,0), (-1,-1), "TOP"),
                               ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F1F5F9")])]))
    story.append(table)
    story.append(Spacer(1, 5*mm))
    story.append(Paragraph("Contributing delay factors", styles["Heading2"]))
    if factors.empty:
        story.append(Paragraph("No contributing factors recorded.", styles["BodyText"]))
    else:
        grouped = factors.groupby("category", as_index=False).agg(events=("event_reference", "nunique"), delay_hours=("delay_hours", "sum")).sort_values("delay_hours", ascending=False)
        fdata = [["Category", "Events", "Attributed delay hours"]] + [[str(r.category), str(int(r.events)), f"{float(r.delay_hours):.1f}"] for r in grouped.itertuples(index=False)]
        ft = Table(fdata, repeatRows=1)
        ft.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#1E88E5")),
                                ("TEXTCOLOR", (0,0), (-1,0), colors.white),
                                ("GRID", (0,0), (-1,-1), 0.35, colors.HexColor("#C8D3DF")),
                                ("FONTSIZE", (0,0), (-1,-1), 8)]))
        story.append(ft)
    doc.build(story)
    buffer.seek(0)
    return buffer
