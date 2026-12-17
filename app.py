import streamlit as st
import pandas as pd
from datetime import datetime, timedelta
from database import (
    init_db,
    load_events,
    load_factors,
    save_event,
    delete_event,
    replace_factors,
    import_dataframe,
    get_database_status
)
from data_processor import validate_upload, prepare_events
from dashboard import render_dashboard
from root_cause_analysis import analyse_factors, pareto_table, CATEGORIES
from bottleneck_analysis import identify_bottlenecks
from recommendation_engine import recommendations_for_event
from delay_prediction import predict, train_actual_models
from report_generator import excel_report, csv_report, pdf_report
from llm_assistant import generate_rca_explanation

st.set_page_config(page_title="AeroPredict AI", page_icon="✈️", layout="wide")
init_db()

st.markdown("""
<style>
.stApp {background:#f4f7fb;}
[data-testid="stSidebar"] {background:#10243a;}
[data-testid="stSidebar"] * {color:#ffffff;}
h1,h2,h3 {color:#10243a;}
div[data-testid="stMetric"] {background:white;padding:14px;border-radius:9px;border:1px solid #dce5ef;}
</style>
""", unsafe_allow_html=True)

st.title("✈ AeroPredict AI")
st.caption("Aircraft Grounding & Maintenance Delay Intelligence System | MVP")

pages = ["Dashboard", "Grounding Records", "Add Grounding Event", "Root Cause Analysis",
         "Delay Prediction", "Bottleneck Analysis", "Management Recommendations",
         "Historical Performance", "Reports", "Settings"]
page = st.sidebar.radio("Navigation", pages)
events, factors = load_events(), load_factors()

def event_form(existing=None):
    e = existing or {}
    with st.form("event_form", clear_on_submit=existing is None):
        st.markdown("#### Aircraft and grounding information")
        a,b,c = st.columns(3)
        reference = a.text_input("Grounding reference *", value=e.get("reference", ""))
        registration = b.text_input("Aircraft registration *", value=e.get("registration", ""))
        aircraft_type = c.selectbox("Aircraft type", ["B777", "B787", "A320", "A321", "ATR72", "Other"],
                                    index=["B777","B787","A320","A321","ATR72","Other"].index(e.get("aircraft_type","B777")) if e.get("aircraft_type","B777") in ["B777","B787","A320","A321","ATR72","Other"] else 0)
        d,f,g = st.columns(3)
        fleet = d.text_input("Fleet", value=e.get("fleet") or "")
        operator = f.text_input("Operator", value=e.get("operator") or "")
        location = g.text_input("Maintenance location", value=e.get("location") or "")
       
        now = datetime.now().replace(second=0, microsecond=0)

        start_default = (
            pd.to_datetime(e.get("start_datetime")).to_pydatetime()
            if e.get("start_datetime") else now
        )

        planned_default = (
        pd.to_datetime(e.get("planned_rollout")).to_pydatetime()
        if e.get("planned_rollout") else now + timedelta(days=3)
        )

        actual_default = (
            pd.to_datetime(e.get("actual_rollout")).to_pydatetime()
            if e.get("actual_rollout") else None
        )

        st.markdown("**Grounding start**")
        c1, c2 = st.columns(2)

        start_date = c1.date_input(
            "Start date *",
            value=start_default.date()
        )
        start_time = c2.time_input(
            "Start time *",
            value=start_default.time()
        )
        start = datetime.combine(start_date, start_time)

        st.markdown("**Planned rollout**")
        c3, c4 = st.columns(2)

        planned_date = c3.date_input(
            "Planned rollout date",
            value=planned_default.date()
        )
        planned_time = c4.time_input(
            "Planned rollout time",
            value=planned_default.time()
        )
        planned = datetime.combine(planned_date, planned_time)

        actual_recorded = st.checkbox(
            "Actual rollout has occurred",
            value=actual_default is not None
        )

        actual = None


        if actual_recorded:
            actual_base = actual_default or now

            st.markdown("**Actual rollout**")
            c5, c6 = st.columns(2)

            actual_date = c5.date_input(
                "Actual rollout date",
                value=actual_base.date()
            )
            actual_time = c6.time_input(
                "Actual rollout time",
                value=actual_base.time()
            )

            actual = datetime.combine(actual_date, actual_time)

        grounding_reason = st.text_input("Grounding reason", value=e.get("grounding_reason") or "")
        defect = st.text_area("Technical defect description", value=e.get("defect_description") or "")
        closure = st.selectbox("Closure status", ["Open", "Closed"], index=0 if e.get("closure_status","Open")=="Open" else 1)
        check = st.selectbox("Maintenance check type", ["Unscheduled", "A Check", "C Check", "2-Year", "4-Year", "Other"],
                             index=["Unscheduled","A Check","C Check","2-Year","4-Year","Other"].index(e.get("check_type","Unscheduled")) if e.get("check_type","Unscheduled") in ["Unscheduled","A Check","C Check","2-Year","4-Year","Other"] else 0)
        st.markdown("#### Resources and dependencies")
        q1,q2,q3 = st.columns(3)

        required_manpower = q1.number_input("Required manpower", min_value=0, value=int(e.get("required_manpower") or 0))
        available_manpower = q2.number_input("Available manpower", min_value=0, value=int(e.get("available_manpower") or 0))
        additional_findings = q3.number_input("Additional findings", min_value=0, value=int(e.get("additional_findings") or 0))
        q4,q5,q6 = st.columns(3)

        required_tooling = q4.number_input("Required tooling units", min_value=0, value=int(e.get("required_tooling") or 0))
        available_tooling = q5.number_input("Available tooling units", min_value=0, value=int(e.get("available_tooling") or 0))
        required_parts = q6.number_input("Required parts (line items)", min_value=0, value=int(e.get("required_parts") or 0))
        options = ["Available", "Unavailable", "Awaiting", "Delayed", "Shortage"]
        def pick(key, default="Available"):
            val=e.get(key,default)
            return options.index(val) if val in options else 0
        r1,r2,r3 = st.columns(3)
        engine = r1.selectbox("Engine status", options, index=pick("engine_status"))
        material = r2.selectbox("Material status", options, index=pick("material_status"))
        component = r3.selectbox("Component status", options, index=pick("component_status"))
        vendor_opts = ["Not required", "Available", "Awaiting", "Delayed", "Overdue"]
        vendor_val = e.get("vendor_status","Not required")
        vendor = st.selectbox("Vendor status", vendor_opts, index=vendor_opts.index(vendor_val) if vendor_val in vendor_opts else 0)
        department = st.text_input("Responsible department", value=e.get("department") or "")
        delay_owner = st.text_input("Delay owner (administrative attribution only)", value=e.get("delay_owner") or "")
        corrective = st.text_area("Corrective action", value=e.get("corrective_action") or "")
        preventive = st.text_area("Preventive action", value=e.get("preventive_action") or "")
        remarks = st.text_area("Remarks", value=e.get("remarks") or "")
        source = st.selectbox("Data classification", ["Actual", "Synthetic demonstration"], index=0 if e.get("data_source","Actual")=="Actual" else 1)
        submitted = st.form_submit_button("Save grounding event", type="primary")
    if submitted:
        record = {
            "reference":reference.strip(), "registration":registration.strip().upper(),
            "aircraft_type":aircraft_type, "fleet":fleet, "operator":operator, "location":location,
            "start_datetime":start.isoformat(sep=" "), "grounding_reason":grounding_reason,
            "defect_description":defect, "operational_status":"Grounded",
            "planned_rollout":planned.isoformat(sep=" ") if planned else None,
            "actual_rollout":actual.isoformat(sep=" ") if actual else None,
            "closure_status":closure, "check_type":check, "scheduled_activities":"",
            "additional_findings":additional_findings, "required_manpower":required_manpower,
            "available_manpower":available_manpower, "required_tooling":required_tooling,
            "available_tooling":available_tooling, "required_parts":required_parts,
            "material_status":material, "engine_status":engine, "component_status":component,
            "vendor_status":vendor, "oem_support":"Not recorded", "external_tat_hours":0,
            "department":department, "delay_owner":delay_owner, "corrective_action":corrective,
            "preventive_action":preventive, "remarks":remarks, "data_source":source
        }
        try:
            save_event(record, e.get("id"))
            st.success("Grounding event saved.")
            st.rerun()
        except Exception as ex:
            st.error(f"Unable to save record: {ex}")




if page == "Dashboard":

    from pathlib import Path

    st.subheader("Synthetic demonstration data")

    demo_file = (
        Path(__file__).parent
        / "data"
        / "aeropredict_synthetic_demo_data.csv"
    )

    # ----------------------------------------------
    # LOAD SYNTHETIC DEMONSTRATION DATA
    # ----------------------------------------------

    if st.button("Load Synthetic Demo Data", type="primary"):

        try:

            if not demo_file.exists():

                st.error(
                    "Demo dataset not found. "
                    "Check the data folder in your GitHub repository."
                )

            else:

                demo_df = pd.read_csv(demo_file)

                # Standardise date fields
                date_columns = [
                    "start_datetime",
                    "planned_rollout",
                    "actual_rollout"
                ]

                for col in date_columns:

                    if col in demo_df.columns:

                        parsed_dates = pd.to_datetime(
                            demo_df[col],
                            format="%m/%d/%Y %H:%M",
                            errors="coerce"
                        )

                        demo_df[col] = parsed_dates.apply(
                            lambda x: (
                                x.strftime("%Y-%m-%d %H:%M:%S")
                                if pd.notna(x)
                                else None
                            )
                        )

                # Check existing database references
                existing_events = load_events()

                if not existing_events.empty:

                    existing_refs = set(
                        existing_events["reference"].astype(str)
                    )

                else:

                    existing_refs = set()

                demo_df["reference"] = (
                    demo_df["reference"].astype(str).str.strip()
                )

                new_records = demo_df[
                    ~demo_df["reference"].isin(existing_refs)
                ].copy()

                skipped = len(demo_df) - len(new_records)

                # Import only new records
                if new_records.empty:

                    st.info(
                        "All demonstration records are already "
                        "available in the database."
                    )

                else:

                    imported, errors = import_dataframe(
                        new_records,
                        "Synthetic demonstration"
                    )

                    st.success(
                        f"Import completed: {imported} records imported."
                    )

                    if skipped > 0:

                        st.info(
                            f"{skipped} existing records were skipped."
                        )

                    if errors:

                        st.warning(
                            f"{len(errors)} records could not be imported."
                        )

                        for error in errors:

                            st.write(error)

                # Verify database immediately after import
                status = get_database_status()

                st.markdown("### Import verification")

                st.write(
                    f"Total records: {status['total_records']}"
                )

                st.write(
                    f"Synthetic demonstration records: "
                    f"{status['synthetic_records']}"
                )

                st.write(
                    f"Contributing factors: {status['total_factors']}"
                )

                st.rerun()

        except Exception as ex:

            st.error(
                f"Demo data import failed: {ex}"
            )

    st.caption(
        "All demonstration records are synthetic. "
        "They must not be treated as actual airline operational data."
    )

    # ----------------------------------------------
    # CURRENT DATABASE STATUS
    # ----------------------------------------------

    st.divider()

    st.subheader("Database Diagnostic")

    try:

        db_status = get_database_status()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Grounding Records",
            db_status["total_records"]
        )

        col2.metric(
            "Synthetic Records",
            db_status["synthetic_records"]
        )

        col3.metric(
            "Contributing Factors",
            db_status["total_factors"]
        )

        st.caption(
            f"Database file: {db_status['database_path']}"
        )

    except Exception as ex:

        st.error(
            f"Unable to retrieve database status: {ex}"
        )

    # ----------------------------------------------
    # REFRESH DASHBOARD DATA
    # ----------------------------------------------

    events = load_events()
    factors = load_factors()

    render_dashboard(events, factors)

elif page == "Grounding Records":

elif page == "Grounding Records":
    st.subheader("Grounding record register")
    search = st.text_input("Search reference, registration, type or reason")
    view = events.copy()
    if search:
        mask = view.astype(str).apply(lambda col: col.str.contains(search, case=False, na=False)).any(axis=1)
        view = view[mask]
    st.dataframe(view, use_container_width=True, hide_index=True)
    if not view.empty:
        ids = dict(zip(view["id"].astype(str), view["reference"].astype(str)))
        selected = st.selectbox("Select record to edit or delete", list(ids), format_func=lambda x: ids[x])
        rec = view[view["id"].astype(str)==selected].iloc[0].to_dict()
        left,right = st.columns(2)
        with left:
            if st.button("Edit selected record"):
                st.session_state["edit_event"] = rec
                st.rerun()
        with right:
            confirm = st.checkbox("Confirm deletion of selected event")
            if st.button("Delete selected record", disabled=not confirm):
                delete_event(int(selected))
                st.success("Record deleted.")
                st.rerun()
    if "edit_event" in st.session_state:
        st.markdown("---")
        st.subheader("Edit grounding event")
        event_form(st.session_state["edit_event"])
        if st.button("Cancel editing"):
            del st.session_state["edit_event"]
            st.rerun()
    st.markdown("#### Import historical records")
    import_source = st.selectbox("Imported data classification", ["Actual", "Synthetic demonstration"],
                                 help="Choose Synthetic demonstration for the included sample dataset. Synthetic records are excluded from model training.")
    upload = st.file_uploader("Upload CSV or Excel file", type=["csv","xlsx"])
    if upload and st.button("Import uploaded records"):
        try:
            frame = validate_upload(upload)
            n, errors = import_dataframe(frame, import_source)
            st.success(f"Imported {n} records.")
            if errors: st.warning("Rejected rows:\n" + "\n".join(errors[:20]))
            st.rerun()
        except Exception as ex: st.error(str(ex))

elif page == "Add Grounding Event":
    st.subheader("Register a grounding event")
    event_form()


elif page == "Root Cause Analysis":
    st.subheader("Delay root cause analysis")
    st.caption(
        "Contributing factors must be entered separately; "
        "delay owner is not treated as proof of root cause."
    )

    if not events.empty:
        ref = st.selectbox(
            "Grounding event",
            events["reference"].tolist()
        )

        with st.form("factor_form"):
            category = st.selectbox(
                "Contributing factor category",
                CATEGORIES
            )
            description = st.text_input("Evidence / description")
            hours = st.number_input(
                "Attributed delay hours",
                min_value=0.0,
                step=1.0
            )
            confirmed = st.checkbox(
                "Cause verified by investigation"
            )

            add = st.form_submit_button(
                "Add contributing factor"
            )

        if add:
            current = (
                factors[factors["event_reference"] == ref]
                .to_dict("records")
                if not factors.empty else []
            )

            current.append({
                "category": category,
                "description": description,
                "delay_hours": hours,
                "confirmed": confirmed
            })

            replace_factors(ref, current)
            st.success("Contributing factor added.")
            st.rerun()

        # Select only the evidence belonging to this event
        selected_event_df = events[
            events["reference"] == ref
        ]
        selected_event = selected_event_df.iloc[0].to_dict()

        event_factors = (
            factors[factors["event_reference"] == ref]
            if not factors.empty else factors
        )

        st.markdown("### Recorded contributing factors")

        if event_factors.empty:
            st.info(
                "No contributing factors have been recorded "
                "for this event yet."
            )
            python_summary = []
            factor_records = []
        else:
            st.dataframe(
                event_factors,
                use_container_width=True,
                hide_index=True
            )

            event_summary = analyse_factors(
                event_factors,
                selected_event_df
            )

            python_summary = event_summary.to_dict("records")
            factor_records = event_factors.to_dict("records")

            st.markdown("### Python-based analysis")

            st.dataframe(
                pareto_table(event_summary),
                use_container_width=True,
                hide_index=True
            )

            if not event_summary.empty:
                st.plotly_chart(
                    __import__(
                        "plotly.express",
                        fromlist=["bar"]
                    ).bar(
                        event_summary,
                        x="delay_hours",
                        y="category",
                        orientation="h",
                        title="Contributors by recorded delay hours"
                    ),
                    use_container_width=True
                )

            st.caption(
                "Delay-hour attribution is user-entered and may "
                "overlap when multiple factors affect the same "
                "elapsed period. Avoid summing overlapping causes "
                "as unique aircraft downtime."
            )

        st.divider()
        st.markdown("### AI-assisted RCA report")

        st.caption(
            "Groq AI interprets the recorded evidence and "
            "Python analysis. It does not establish or certify "
            "a technical root cause."
        )

        if st.button(
            "Generate AI-assisted RCA report",
            type="primary"
        ):
            with st.spinner(
                "Generating evidence-based RCA report..."
            ):
                result = generate_rca_explanation(
                    selected_event,
                    factor_records,
                    python_summary
                )

            if result["success"]:
                st.success(
                    "AI-assisted RCA report generated successfully."
                )

                st.markdown(result["analysis"])

                st.caption(
                    "AI model: " + result["model"]
                )

            else:
                st.error(result["error"])

    else:
        st.info("No grounding events are available.")

elif page == "Delay Prediction":
    st.subheader("Aircraft rollout risk assessment")
    st.warning("This MVP defaults to transparent rules-based assessment. Synthetic demonstration records are never used to train predictive models.")
    st.markdown("Enter the current known state at the time the assessment is made.")
    a,b,c = st.columns(3)
    aircraft_type = a.selectbox("Aircraft type", ["B777","B787","A320","A321","ATR72","Other"])
    check_type = b.selectbox("Check type", ["Unscheduled","A Check","C Check","2-Year","4-Year","Other"])
    findings = c.number_input("Outstanding additional findings", min_value=0)
    d,e,f = st.columns(3)
    req_m = d.number_input("Required manpower", min_value=0)
    avail_m = e.number_input("Available manpower", min_value=0)
    req_t = f.number_input("Required tooling", min_value=0)
    g,h,i = st.columns(3)
    avail_t = g.number_input("Available tooling", min_value=0)
    engine = h.selectbox("Engine status", ["Available","Unavailable","Awaiting","Delayed"])
    material = i.selectbox("Material status", ["Available","Unavailable","Awaiting","Delayed","Shortage"])
    j,k = st.columns(2)
    component = j.selectbox("Component status", ["Available","Unavailable","Awaiting","Delayed"])
    vendor = k.selectbox("Vendor status", ["Not required","Available","Awaiting","Delayed","Overdue"])
    payload = {"aircraft_type":aircraft_type,"check_type":check_type,"additional_findings":findings,
               "required_manpower":req_m,"available_manpower":avail_m,"required_tooling":req_t,
               "available_tooling":avail_t,"engine_status":engine,"material_status":material,
               "component_status":component,"vendor_status":vendor}
    if st.button("Assess rollout risk", type="primary"):
        result = predict(payload)
        st.metric("Risk classification", result["risk"], f"Rules score: {result['risk_score']}/100")
        st.write(result["method"])
        if result["factors"]:
            st.markdown("**Contributing indicators**")
            for item in result["factors"]: st.write("• " + item)
        st.info("No rollout date or delay duration is guaranteed. This assessment is a screening aid and requires engineering review.")

elif page == "Bottleneck Analysis":
    st.subheader("Maintenance bottleneck register")
    bottlenecks = identify_bottlenecks(events)
    if bottlenecks.empty: st.info("No current bottlenecks identified from the recorded status fields.")
    else: st.dataframe(bottlenecks, use_container_width=True, hide_index=True)

elif page == "Management Recommendations":
    st.subheader("Management action suggestions")
    if events.empty: st.info("No grounding records available.")
    else:
        ref = st.selectbox("Select grounding event", events["reference"].tolist())
        record = events[events["reference"] == ref].iloc[0].to_dict()
        for item in recommendations_for_event(record):
            st.markdown(f"**{item['area']}** — {item['action']}")
            st.caption("Basis: " + item["basis"])
        st.warning("Recommendations are decision-support prompts, not approved maintenance instructions or authorisations.")

elif page == "Historical Performance":
    st.subheader("Historical grounding performance")
    if events.empty: st.info("No historical records available.")
    else:
        df = prepare_events(events)
        st.dataframe(df[["reference","registration","aircraft_type","start_datetime","planned_rollout","actual_rollout","grounding_hours","delay_hours","data_source"]],
                     use_container_width=True, hide_index=True)
        st.plotly_chart(__import__("plotly.express", fromlist=["line"]).line(
            df.sort_values("start_datetime"), x="start_datetime", y="grounding_hours",
            color="aircraft_type", title="Grounding duration trend"), use_container_width=True)

elif page == "Reports":
    st.subheader("Export management reports")
    if events.empty: st.info("No records available for export.")
    else:
        st.download_button("Download grounding records (CSV)", csv_report(events), "aeropredict_grounding_records.csv", "text/csv")
        st.download_button("Download workbook (Excel)", excel_report(events, factors),
                           "aeropredict_management_report.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        st.download_button("Download management summary (PDF)", pdf_report(events, factors),
                           "aeropredict_management_summary.pdf", "application/pdf")

elif page == "Settings":
    st.subheader("Data and model settings")
    st.write(f"Database: `{__import__('database').DB_PATH.name}`")
    st.write(f"Grounding records: {len(events)} | Contributing factors: {len(factors)}")
    model_status = train_actual_models(events)
    if model_status.get("available"):
        st.success(f"Actual-data model can be evaluated. Records: {model_status['records']}")
        st.json(model_status["metrics"])
    else:
        st.info("Machine-learning model not activated: " + model_status.get("reason", "Insufficient data."))
    st.markdown("**Data governance**")
    st.write("- Synthetic data is excluded from model training.")
    st.write("- Validate source data, timestamps and delay attribution before management use.")
    st.write("- SQLite on Streamlit Community Cloud may reset when the app restarts; use managed PostgreSQL for persistent production records.")
