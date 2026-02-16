from __future__ import annotations

import os
import hashlib
import hmac
import re
from typing import Any

import bcrypt
import streamlit as st

from core import db

SESSION_USER_ID = "auth_user_id"
SESSION_USER_EMAIL = "auth_user_email"
SESSION_IS_DEMO = "auth_is_demo"
SESSION_SIG = "auth_signature"

DEMO_EMAIL = "demo@smartdiet.local"
DEMO_PASSWORD = "Demo@12345"

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def get_app_secret() -> str:
    try:
        secret = st.secrets.get("APP_SECRET")
        if secret:
            return str(secret)
    except Exception:
        pass
    return os.getenv("APP_SECRET", "dev-only-change-me")


def _sign_session(user_id: int, email: str, is_demo: bool) -> str:
    payload = f"{user_id}:{email}:{int(is_demo)}".encode("utf-8")
    secret = get_app_secret().encode("utf-8")
    return hmac.new(secret, payload, hashlib.sha256).hexdigest()


def _pepper_password(password: str) -> bytes:
    pepper = get_app_secret()
    return f"{password}{pepper}".encode("utf-8")


def hash_password(password: str) -> str:
    hashed = bcrypt.hashpw(_pepper_password(password), bcrypt.gensalt(rounds=12))
    return hashed.decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(_pepper_password(password), password_hash.encode("utf-8"))
    except ValueError:
        return False


def validate_email(email: str) -> bool:
    return bool(EMAIL_PATTERN.match(email.strip().lower()))


def validate_password(password: str) -> tuple[bool, str]:
    if len(password) < 8:
        return False, "Password must be at least 8 characters."
    if password.isalpha() or password.isnumeric():
        return False, "Password should include both letters and numbers."
    return True, ""


def set_session(user: dict[str, Any], is_demo: bool = False) -> None:
    user_id = int(user["id"])
    email = str(user["email"]).lower()
    st.session_state[SESSION_USER_ID] = user_id
    st.session_state[SESSION_USER_EMAIL] = email
    st.session_state[SESSION_IS_DEMO] = bool(is_demo)
    st.session_state[SESSION_SIG] = _sign_session(user_id, email, bool(is_demo))


def clear_session() -> None:
    for key in [SESSION_USER_ID, SESSION_USER_EMAIL, SESSION_IS_DEMO, SESSION_SIG]:
        st.session_state.pop(key, None)


def is_authenticated() -> bool:
    user_id = st.session_state.get(SESSION_USER_ID)
    email = st.session_state.get(SESSION_USER_EMAIL)
    is_demo = st.session_state.get(SESSION_IS_DEMO, False)
    signature = st.session_state.get(SESSION_SIG)

    if not user_id or not email or not signature:
        return False

    expected = _sign_session(int(user_id), str(email), bool(is_demo))
    if not hmac.compare_digest(str(signature), expected):
        clear_session()
        return False
    return True


def get_current_user() -> dict[str, Any] | None:
    if not is_authenticated():
        return None
    user_id = int(st.session_state[SESSION_USER_ID])
    return db.get_user_by_id(user_id)


def get_current_user_id() -> int | None:
    if not is_authenticated():
        return None
    return int(st.session_state[SESSION_USER_ID])


def is_demo_session() -> bool:
    return bool(st.session_state.get(SESSION_IS_DEMO, False))


def register_user(email: str, password: str, confirm_password: str) -> tuple[bool, str]:
    clean_email = email.strip().lower()
    if not validate_email(clean_email):
        return False, "Enter a valid email address."
    ok, msg = validate_password(password)
    if not ok:
        return False, msg
    if password != confirm_password:
        return False, "Passwords do not match."

    user_id = db.create_user(clean_email, hash_password(password))
    if user_id is None:
        return False, "This email is already registered."
    user = db.get_user_by_id(user_id)
    if not user:
        return False, "Unable to create account. Try again."

    set_session(user=user, is_demo=False)
    return True, "Account created successfully."


def login_user(email: str, password: str) -> tuple[bool, str]:
    clean_email = email.strip().lower()
    user = db.get_user_by_email(clean_email)
    if not user:
        return False, "Invalid email or password."
    if not verify_password(password, str(user["password_hash"])):
        return False, "Invalid email or password."
    set_session(user=user, is_demo=(clean_email == DEMO_EMAIL))
    return True, "Logged in."


def login_demo_user() -> tuple[bool, str]:
    user = db.get_user_by_email(DEMO_EMAIL)
    if not user:
        return False, "Demo account is not available yet."
    set_session(user=user, is_demo=True)
    return True, "Demo session started."


def logout_user() -> None:
    clear_session()


def ensure_demo_user() -> None:
    existing = db.get_user_by_email(DEMO_EMAIL)
    if existing:
        return
    db.create_user(DEMO_EMAIL, hash_password(DEMO_PASSWORD))


def require_login() -> None:
    if is_authenticated():
        return
    st.warning("Please log in from the main page before using this section.")
    st.info("Open the main Smart Diet Recommender page from the sidebar to log in.")
    st.stop()
