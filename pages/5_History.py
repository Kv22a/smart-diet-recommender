from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import plotly.express as px
import streamlit as st

from core import auth, db, ui

ui.configure_page("History | Smart Diet Recommender")
ui.bootstrap_app()
ui.render_sidebar_user_panel()
auth.require_login()

user_id = auth.get_current_user_id()
records = db.get_history(user_id) if user_id else []

ui.render_page_header(
    "History",
    "Track recommendation changes over time with filters, trends, and full input-output snapshots.",
    tags=["Audit Trail", "Analytics"],
)

if not records:
    st.info("No recommendation history yet. Generate a plan from the Recommender page.")
    ui.navigation_button("Open Recommender", "pages/3_Recommender.py", key="hist_open_reco")
    st.stop()

rows = []
for item in records:
    inputs_json = item.get("inputs_json", {})
    outputs_json = item.get("outputs_json", {})
    rows.append(
        {
            "id": item["id"],
            "created_at": item["created_at"],
            "goal": inputs_json.get("goal", "unknown"),
            "dietary_preference": inputs_json.get("dietary_preference", "unknown"),
            "calorie_target": outputs_json.get("calorie_target"),
            "plan_summary": outputs_json.get("plan_summary", ""),
            "prediction_mode": outputs_json.get("model_info", {}).get("prediction_mode", "unknown"),
            "inputs_json": inputs_json,
            "outputs_json": outputs_json,
        }
    )

df = pd.DataFrame(rows)
df["created_dt"] = pd.to_datetime(df["created_at"], errors="coerce", utc=True)
df = df.sort_values("created_dt", ascending=False)

today = date.today()
default_start = today - timedelta(days=30)
c1, c2, c3 = st.columns(3)
with c1:
    start_date = st.date_input("From", value=default_start)
with c2:
    end_date = st.date_input("To", value=today)
with c3:
    goals = sorted(df["goal"].dropna().unique().tolist())
    selected_goals = st.multiselect("Goal", options=goals, default=goals)

mask = (df["created_dt"].dt.date >= start_date) & (df["created_dt"].dt.date <= end_date)
if selected_goals:
    mask &= df["goal"].isin(selected_goals)
filtered = df[mask].copy()

st.metric("Records in filter", len(filtered))
if filtered.empty:
    st.warning("No history records match your current filters.")
    st.stop()

chart_left, chart_right = st.columns(2)
with chart_left:
    cal_df = filtered.sort_values("created_dt")
    line = px.line(
        cal_df,
        x="created_dt",
        y="calorie_target",
        markers=True,
        title="Calorie Target Trend",
        labels={"created_dt": "Timestamp", "calorie_target": "Calories"},
    )
    line.update_layout(margin=dict(l=0, r=0, t=45, b=0))
    st.plotly_chart(line, use_container_width=True)

with chart_right:
    goal_counts = filtered.groupby("goal", as_index=False)["id"].count().rename(columns={"id": "count"})
    bar = px.bar(goal_counts, x="goal", y="count", title="Recommendations by Goal", color="goal")
    bar.update_layout(margin=dict(l=0, r=0, t=45, b=0), showlegend=False)
    st.plotly_chart(bar, use_container_width=True)

st.markdown("### Records")
display_cols = ["created_at", "goal", "dietary_preference", "calorie_target", "prediction_mode", "plan_summary"]
st.dataframe(filtered[display_cols], use_container_width=True, hide_index=True)

st.markdown("### Detailed Snapshots")
for row in filtered.head(15).itertuples():
    title = f"Record #{row.id} | {ui.format_timestamp(row.created_at)} | {row.goal}"
    with st.expander(title):
        st.write("**Inputs**")
        st.json(row.inputs_json)
        st.write("**Outputs**")
        st.json(row.outputs_json)
