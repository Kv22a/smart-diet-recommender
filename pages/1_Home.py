from __future__ import annotations

import streamlit as st

from core import auth, db, ui

ui.configure_page("Home | Smart Diet Recommender")
ui.bootstrap_app()
ui.render_sidebar_user_panel()

ui.render_page_header(
    "Home",
    "Plan smarter meals in minutes with data-driven calorie targets and explainable recommendations.",
    tags=["7-Day Plans", "Explainable ML", "History Tracking"],
)

top_left, top_right = st.columns([2, 1])
with top_left:
    ui.render_card(
        "What this app does",
        "Create an account, fill your profile, generate a personalized 7-day meal plan, understand why it was recommended, and track every recommendation over time.",
    )
with top_right:
    if not auth.is_authenticated():
        if st.button("Try Demo User", use_container_width=True, type="primary"):
            ok, message = auth.login_demo_user()
            if ok:
                st.success(message)
                st.rerun()
            else:
                st.error(message)
    else:
        st.success("You are signed in. Continue from Profile or Recommender.")

c1, c2, c3 = st.columns(3)
with c1:
    ui.render_card("1) Profile", "Set age, body metrics, activity level, dietary preference, allergies, and goal.")
with c2:
    ui.render_card("2) Recommender", "Generate a complete 7-day breakfast/lunch/dinner/snacks plan with macro targets.")
with c3:
    ui.render_card("3) Explain + Track", "Review model signals and view recommendation history with charts and filters.")

st.markdown("### Start Here")
step_a, step_b, step_c = st.columns(3)
with step_a:
    ui.render_card("Login / Register", "Use the main Smart Diet Recommender page to sign in or create an account.")
with step_b:
    ui.navigation_button("Open Profile", "pages/2_Profile.py", key="home_open_profile")
with step_c:
    ui.navigation_button("Generate Plan", "pages/3_Recommender.py", key="home_generate_plan")

if auth.is_authenticated():
    user_id = auth.get_current_user_id()
    profile = db.get_profile(user_id) if user_id else None
    completion = ui.profile_completion_score(profile)
    st.progress(completion / 100, text=f"Profile completeness: {completion}%")
    if completion < 100:
        st.info("Tip: complete your profile for better recommendations and clearer explanations.")
