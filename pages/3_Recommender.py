from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from core import auth, db, model, ui

ui.configure_page("Recommender | Smart Diet Recommender")
ui.bootstrap_app()
ui.render_sidebar_user_panel()
auth.require_login()

user_id = auth.get_current_user_id()
profile = db.get_profile(user_id) if user_id else None

ui.render_page_header(
    "Recommender",
    "Generate a personalized 7-day diet plan with calories, macros, hydration guidance, and substitutions.",
    tags=["ML Prediction", "Meal Planning"],
)

if not profile:
    st.warning("Your profile is not set yet. Please complete it before generating recommendations.")
    ui.navigation_button("Go to Profile", "pages/2_Profile.py", key="reco_go_profile")
    st.stop()

if st.button("Generate 7-Day Recommendation", type="primary", use_container_width=True):
    artifact = model.ensure_model_ready()
    recommendation = model.generate_recommendation(profile, artifact=artifact)
    st.session_state["last_recommendation"] = recommendation

    inputs_payload, outputs_payload = model.to_history_payload(profile, recommendation)
    outputs_payload["daily_plan"] = recommendation.get("daily_plan", [])
    outputs_payload["hydration_tips"] = recommendation.get("hydration_tips", [])
    outputs_payload["substitutions"] = recommendation.get("substitutions", [])
    db.add_history(user_id, inputs_payload, outputs_payload)
    st.success("Recommendation generated and saved to history.")

recommendation = st.session_state.get("last_recommendation")
if not recommendation:
    history_items = db.get_history(user_id)
    if history_items:
        recommendation = history_items[0]["outputs_json"]
        st.info("Loaded your latest recommendation from history.")

if not recommendation:
    st.info("Click the button above to generate your first recommendation.")
    st.stop()

macro = recommendation.get("macro_summary", {})
calorie_target = int(recommendation.get("calorie_target", 0))

m1, m2, m3, m4 = st.columns(4)
m1.metric("Daily Calories", f"{calorie_target} kcal")
m2.metric("Protein", f"{macro.get('protein_g', 0)} g")
m3.metric("Carbs", f"{macro.get('carbs_g', 0)} g")
m4.metric("Fats", f"{macro.get('fat_g', 0)} g")

chart_left, chart_right = st.columns(2)
with chart_left:
    macro_df = pd.DataFrame(
        {
            "Macro": ["Protein", "Carbs", "Fats"],
            "Grams": [macro.get("protein_g", 0), macro.get("carbs_g", 0), macro.get("fat_g", 0)],
        }
    )
    fig = px.pie(macro_df, names="Macro", values="Grams", title="Macro Distribution")
    fig.update_layout(margin=dict(l=0, r=0, t=45, b=0))
    st.plotly_chart(fig, use_container_width=True)

with chart_right:
    split_df = pd.DataFrame(
        {
            "Meal": ["Breakfast", "Lunch", "Dinner", "Snacks"],
            "Calories": [calorie_target * 0.25, calorie_target * 0.30, calorie_target * 0.30, calorie_target * 0.15],
        }
    )
    bar = px.bar(split_df, x="Meal", y="Calories", title="Suggested Meal-Wise Calorie Split", color="Meal")
    bar.update_layout(margin=dict(l=0, r=0, t=45, b=0), showlegend=False)
    st.plotly_chart(bar, use_container_width=True)

st.markdown("### 7-Day Meal Plan")
plan_df = pd.DataFrame(recommendation.get("daily_plan", []))
if not plan_df.empty:
    st.dataframe(plan_df, use_container_width=True, hide_index=True)
else:
    st.warning("Plan details are unavailable for this recommendation.")

sub_left, sub_right = st.columns(2)
with sub_left:
    st.markdown("### Hydration Tips")
    for tip in recommendation.get("hydration_tips", []):
        st.write(f"- {tip}")
with sub_right:
    st.markdown("### Substitutions")
    for item in recommendation.get("substitutions", []):
        st.write(f"- {item}")
