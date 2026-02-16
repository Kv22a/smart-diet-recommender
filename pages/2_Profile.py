from __future__ import annotations

import streamlit as st

from core import auth, db, ui

ui.configure_page("Profile | Smart Diet Recommender")
ui.bootstrap_app()
ui.render_sidebar_user_panel()
auth.require_login()

user_id = auth.get_current_user_id()
existing = db.get_profile(user_id) if user_id else None

ui.render_page_header(
    "Profile",
    "Your profile drives calorie estimates, macro targets, meal substitutions, and explanation quality.",
    tags=["Personalization"],
)

default_allergies = []
if existing and existing.get("allergies"):
    default_allergies = [a.strip().lower() for a in str(existing["allergies"]).split(",") if a.strip()]

common_allergies = ["dairy", "nuts", "gluten", "egg", "soy", "shellfish"]
preset_defaults = [item for item in default_allergies if item in common_allergies]
custom_defaults = [item for item in default_allergies if item not in common_allergies]


def safe_index(options: list[str], value: str | None, default: int) -> int:
    if value in options:
        return options.index(value)
    return default

with st.form("profile_form", clear_on_submit=False):
    c1, c2 = st.columns(2)
    with c1:
        age = st.number_input("Age", min_value=13, max_value=100, value=int(existing["age"]) if existing else 28)
        sex = st.selectbox(
            "Sex",
            options=["female", "male", "other"],
            index=safe_index(["female", "male", "other"], existing.get("sex") if existing else None, 1),
        )
        height_cm = st.number_input(
            "Height (cm)",
            min_value=120.0,
            max_value=230.0,
            value=float(existing["height_cm"]) if existing else 170.0,
            step=0.5,
        )
        weight_kg = st.number_input(
            "Weight (kg)",
            min_value=35.0,
            max_value=250.0,
            value=float(existing["weight_kg"]) if existing else 70.0,
            step=0.5,
        )
        activity_level = st.selectbox(
            "Activity Level",
            options=["sedentary", "lightly active", "moderately active", "very active", "athlete"],
            index=safe_index(
                ["sedentary", "lightly active", "moderately active", "very active", "athlete"],
                existing.get("activity_level") if existing else None,
                2,
            ),
        )
    with c2:
        dietary_preference = st.selectbox(
            "Dietary Preference",
            options=["veg", "non-veg", "vegan"],
            index=safe_index(["veg", "non-veg", "vegan"], existing.get("dietary_preference") if existing else None, 0),
        )
        allergy_options = st.multiselect(
            "Allergies (common)",
            options=common_allergies,
            default=preset_defaults,
        )
        custom_allergies = st.text_input(
            "Other allergies (comma separated)",
            value=", ".join(custom_defaults),
            placeholder="e.g. sesame, mustard",
        )
        goal = st.selectbox(
            "Goal",
            options=["fat loss", "maintenance", "muscle gain"],
            index=safe_index(["fat loss", "maintenance", "muscle gain"], existing.get("goal") if existing else None, 1),
        )
        medical_notes = st.text_area(
            "Medical Notes (optional)",
            value=str(existing["medical_notes"]) if existing and existing.get("medical_notes") else "",
            placeholder="Any medical context that affects diet choices.",
            height=100,
        )

    use_budget_default = bool(existing and existing.get("daily_budget") is not None)
    use_budget = st.checkbox("Set daily food budget", value=use_budget_default)
    daily_budget = None
    if use_budget:
        daily_budget = st.number_input(
            "Daily Budget (USD)",
            min_value=2.0,
            max_value=300.0,
            value=float(existing["daily_budget"]) if existing and existing.get("daily_budget") else 15.0,
            step=1.0,
        )

    saved = st.form_submit_button("Save Profile", type="primary", use_container_width=True)

if saved and user_id:
    custom_list = [item.strip().lower() for item in custom_allergies.split(",") if item.strip()]
    merged_allergies = sorted(set(allergy_options + custom_list))
    payload = {
        "age": int(age),
        "sex": sex,
        "height_cm": float(height_cm),
        "weight_kg": float(weight_kg),
        "activity_level": activity_level,
        "dietary_preference": dietary_preference,
        "allergies": ", ".join(merged_allergies),
        "goal": goal,
        "medical_notes": medical_notes.strip(),
        "daily_budget": float(daily_budget) if use_budget and daily_budget is not None else None,
    }
    db.upsert_profile(user_id, payload)
    st.success("Profile updated.")

bmi = float(weight_kg) / max((float(height_cm) / 100) ** 2, 0.1)
st.metric("Current BMI (approx)", f"{bmi:.1f}")
st.caption("This app provides general nutrition guidance and is not a replacement for medical advice.")
