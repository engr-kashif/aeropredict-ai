import pandas as pd
import plotly.express as px
import streamlit as st
from data_processor import prepare_events

def render_dashboard(events, factors):
    st.subheader("Engineering performance overview")
    if events.empty:
        st.info("No grounding records are available. Add a record or import a dataset.")
        return
    df = prepare_events(events)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Grounding events", len(df))
    c2.metric("Currently grounded", int((df["closure_status"] == "Open").sum()))
    c3.metric("Total grounding hours", f"{df['grounding_hours'].sum():,.1f}")
    closed = df[df["actual_rollout"].notna()]
    c4.metric("Average delay (hours)", f"{closed['delay_hours'].mean():,.1f}" if not closed.empty else "N/A")
    st.caption("Availability percentage is not calculated because fleet in-service denominator data is not captured in this MVP.")
    left, right = st.columns(2)
    with left:
        counts = df.groupby("aircraft_type", dropna=False).size().reset_index(name="events")
        st.plotly_chart(px.bar(counts, x="aircraft_type", y="events", title="Grounding events by aircraft type"), use_container_width=True)
    with right:
        reasons = df.groupby("grounding_reason", dropna=False).size().reset_index(name="events").sort_values("events", ascending=False).head(5)
        st.plotly_chart(px.bar(reasons, x="events", y="grounding_reason", orientation="h", title="Top grounding reasons"), use_container_width=True)
    st.markdown("**Current grounded aircraft**")
    open_df = df[df["closure_status"] == "Open"][["registration", "aircraft_type", "location", "start_datetime", "planned_rollout", "grounding_reason"]]
    st.dataframe(open_df, use_container_width=True, hide_index=True)
    if not factors.empty:
        by_cat = factors.groupby("category", as_index=False)["delay_hours"].sum().sort_values("delay_hours", ascending=False)
        st.plotly_chart(px.bar(by_cat.head(8), x="delay_hours", y="category", orientation="h",
                               title="Recorded contributing-factor delay hours"), use_container_width=True)
