from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from core import auth, db, explain, ui

ui.configure_page("Explainability | Smart Diet Recommender")
ui.bootstrap_app()
ui.render_sidebar_user_panel()
auth.require_login()

user_id = auth.get_current_user_id()
profile = db.get_profile(user_id) if user_id else None

ui.render_page_header(
    "Explainability",
    "Understand why this plan was generated using SHAP when available, otherwise model-level fallback methods.",
    tags=["Why This Plan"],
)

if not profile:
    st.warning("Complete your profile first to unlock explainability.")
    ui.navigation_button("Go to Profile", "pages/2_Profile.py", key="exp_go_profile")
    st.stop()

recommendation = st.session_state.get("last_recommendation")
if not recommendation:
    history = db.get_history(user_id)
    if history:
        recommendation = history[0]["outputs_json"]
        st.info("Loaded your latest recommendation from history.")

if not recommendation:
    st.info("No recommendation found. Generate one first.")
    ui.navigation_button("Open Recommender", "pages/3_Recommender.py", key="exp_open_reco")
    st.stop()

explain_result = explain.get_explanation(profile, recommendation)

method = explain_result.get("method", "unknown")
st.markdown(f"**Explanation method:** `{method}`")
if explain_result.get("note"):
    st.caption(explain_result["note"])

factors = explain_result.get("factors", [])
if factors:
    factor_df = pd.DataFrame(factors)
    if "score" in factor_df.columns:
        fig = px.bar(
            factor_df.sort_values("score", ascending=True),
            x="score",
            y="feature",
            orientation="h",
            title="Top Factors Behind Recommendation",
        )
        fig.update_layout(margin=dict(l=0, r=0, t=45, b=0))
        st.plotly_chart(fig, use_container_width=True)

st.markdown("### Why These Recommendations")
for line in explain_result.get("narrative", []):
    st.write(f"- {line}")

model_info = recommendation.get("model_info", {})
if model_info:
    st.markdown("### Model Metadata")
    st.json(model_info)
