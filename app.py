from __future__ import annotations

import streamlit as st

from core import auth, db, ui

ui.configure_page("Smart Diet Recommender")
ui.bootstrap_app()
ui.render_sidebar_user_panel()

ui.render_page_header(
    "Smart Diet Recommender",
    "Production-ready Streamlit app with authentication, personalized 7-day plans, explainability, and history.",
    tags=["Streamlit", "SQLite", "ML + Rules"],
)

if auth.get_app_secret() == "dev-only-change-me":
    st.warning(
        "APP_SECRET is using the default fallback value. Set APP_SECRET in .streamlit/secrets.toml for production."
    )

if auth.is_authenticated():
    user = auth.get_current_user()
    user_id = auth.get_current_user_id()
    profile = db.get_profile(user_id) if user_id else None
    completion = ui.profile_completion_score(profile)
    history_count = db.count_history(user_id) if user_id else 0

    c1, c2, c3 = st.columns(3)
    c1.metric("Signed in as", user["email"] if user else "-")
    c2.metric("Profile Completeness", f"{completion}%")
    c3.metric("Recommendations Logged", history_count)

    st.markdown("### Quick Navigation")
    nav1, nav2, nav3, nav4, nav5 = st.columns(5)
    with nav1:
        ui.navigation_button("Home", "pages/1_Home.py", key="go_home")
    with nav2:
        ui.navigation_button("Profile", "pages/2_Profile.py", key="go_profile")
    with nav3:
        ui.navigation_button("Recommender", "pages/3_Recommender.py", key="go_reco")
    with nav4:
        ui.navigation_button("Explainability", "pages/4_Explainability.py", key="go_explain")
    with nav5:
        ui.navigation_button("History", "pages/5_History.py", key="go_history")

    st.info("Use the sidebar or quick links above to continue.")
else:
    st.markdown("### Sign In")
    left, right = st.columns(2)

    with left:
        with st.form("login_form", clear_on_submit=False):
            st.subheader("Login")
            login_email = st.text_input("Email", placeholder="you@example.com")
            login_password = st.text_input("Password", type="password")
            login_submit = st.form_submit_button("Login", type="primary", use_container_width=True)
            if login_submit:
                ok, message = auth.login_user(login_email, login_password)
                if ok:
                    st.success(message)
                    st.rerun()
                st.error(message)

    with right:
        with st.form("register_form", clear_on_submit=False):
            st.subheader("Create Account")
            reg_email = st.text_input("Email address", placeholder="new@user.com")
            reg_password = st.text_input("Create password", type="password")
            reg_confirm = st.text_input("Confirm password", type="password")
            reg_submit = st.form_submit_button("Register", type="primary", use_container_width=True)
            if reg_submit:
                ok, message = auth.register_user(reg_email, reg_password, reg_confirm)
                if ok:
                    st.success(message)
                    st.rerun()
                st.error(message)

    st.markdown("---")
    demo_col1, demo_col2 = st.columns([1, 1])
    with demo_col1:
        if st.button("Continue as Demo", type="secondary", use_container_width=True):
            ok, msg = auth.login_demo_user()
            if ok:
                st.success(msg)
                st.switch_page("pages/1_Home.py")
            else:
                st.error(msg)
    with demo_col2:
        st.info(f"Demo account credentials:\n\nEmail: `{auth.DEMO_EMAIL}`\nPassword: `{auth.DEMO_PASSWORD}`")
