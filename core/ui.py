from __future__ import annotations

from datetime import datetime
from typing import Any

import streamlit as st

from core import auth, db, model


def configure_page(page_title: str, page_icon: str | None = None) -> None:
    config: dict[str, Any] = {
        "page_title": page_title,
        "layout": "wide",
        "initial_sidebar_state": "expanded",
    }
    if page_icon:
        config["page_icon"] = page_icon
    st.set_page_config(**config)
    inject_css()


def inject_css() -> None:
    st.markdown(
        """
        <style>
            :root {
                --bg-color: #f7f9f5;
                --surface: #ffffff;
                --text: #1f2a1f;
                --muted: #5f6b5f;
                --accent: #2f6f4f;
                --accent-soft: #d8eadf;
                --warning: #f7efe1;
                --border: #dce5dc;
            }

            .stApp {
                background:
                    radial-gradient(circle at 15% 10%, #e5f2e9 0%, transparent 35%),
                    radial-gradient(circle at 90% 0%, #f6efe4 0%, transparent 30%),
                    var(--bg-color);
                color: var(--text);
            }

            .block-container {
                padding-top: 1.6rem;
                padding-bottom: 2rem;
            }

            .smart-card {
                background: var(--surface);
                border: 1px solid var(--border);
                border-radius: 14px;
                padding: 1rem 1.1rem;
                box-shadow: 0 6px 20px rgba(0, 0, 0, 0.03);
                margin-bottom: 0.7rem;
            }

            .smart-title {
                font-size: 1.45rem;
                font-weight: 700;
                color: var(--text);
                margin-bottom: 0.2rem;
            }

            .smart-subtitle {
                color: var(--muted);
                margin-bottom: 0.8rem;
            }

            .tag {
                display: inline-block;
                background: var(--accent-soft);
                color: var(--accent);
                border-radius: 999px;
                padding: 0.2rem 0.55rem;
                margin-right: 0.4rem;
                font-size: 0.82rem;
                font-weight: 600;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def bootstrap_app() -> None:
    db.init_db()
    auth.ensure_demo_user()
    model.ensure_model_ready()


def render_page_header(title: str, subtitle: str = "", tags: list[str] | None = None) -> None:
    tag_html = ""
    for tag in tags or []:
        tag_html += f'<span class="tag">{tag}</span>'
    st.markdown(
        f"""
        <div class="smart-card">
            <div class="smart-title">{title}</div>
            <div class="smart-subtitle">{subtitle}</div>
            <div>{tag_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_user_panel() -> None:
    st.sidebar.markdown("### Account")
    if auth.is_authenticated():
        user = auth.get_current_user()
        email = user["email"] if user else "Unknown"
        mode = "Demo Session" if auth.is_demo_session() else "Authenticated"
        st.sidebar.success(f"{email}\n\n{mode}")
        if st.sidebar.button("Logout", type="secondary", use_container_width=True):
            auth.logout_user()
            st.rerun()
    else:
        st.sidebar.info("Not logged in. Open the main Smart Diet Recommender page to sign in.")


def render_card(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="smart-card">
            <div style="font-weight:700;margin-bottom:0.35rem">{title}</div>
            <div style="color:#425142">{body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def switch_page_safe(target: str) -> bool:
    normalized = target.replace("\\", "/")
    candidates = [normalized]
    if normalized.startswith("pages/"):
        candidates.append(normalized.split("/", 1)[1])
    else:
        candidates.append(f"pages/{normalized}")

    tried: set[str] = set()
    for candidate in candidates:
        if candidate in tried:
            continue
        tried.add(candidate)
        try:
            st.switch_page(candidate)
            return True
        except Exception:
            continue
    return False


def navigation_button(
    label: str,
    target: str,
    key: str,
    button_type: str = "secondary",
    use_container_width: bool = True,
) -> None:
    if st.button(label, key=key, type=button_type, use_container_width=use_container_width):
        if not switch_page_safe(target):
            st.error("Navigation target is unavailable in this context.")


def profile_completion_score(profile: dict[str, Any] | None) -> int:
    if not profile:
        return 0
    fields = [
        "age",
        "sex",
        "height_cm",
        "weight_kg",
        "activity_level",
        "dietary_preference",
        "goal",
    ]
    done = sum(1 for field in fields if profile.get(field) not in (None, "", "unknown"))
    return int((done / len(fields)) * 100)


def parse_utc_iso(iso_text: str) -> datetime | None:
    try:
        return datetime.fromisoformat(iso_text)
    except Exception:
        return None


def format_timestamp(iso_text: str) -> str:
    parsed = parse_utc_iso(iso_text)
    if not parsed:
        return iso_text
    return parsed.strftime("%Y-%m-%d %H:%M UTC")
