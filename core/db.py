from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "smart_diet.db"

PROFILE_FIELDS = [
    "age",
    "sex",
    "height_cm",
    "weight_kg",
    "activity_level",
    "dietary_preference",
    "allergies",
    "goal",
    "medical_notes",
    "daily_budget",
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def get_connection():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
    finally:
        conn.close()


def init_db() -> None:
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS profiles (
                user_id INTEGER PRIMARY KEY,
                age INTEGER NOT NULL,
                sex TEXT NOT NULL,
                height_cm REAL NOT NULL,
                weight_kg REAL NOT NULL,
                activity_level TEXT NOT NULL,
                dietary_preference TEXT NOT NULL,
                allergies TEXT NOT NULL DEFAULT '',
                goal TEXT NOT NULL,
                medical_notes TEXT,
                daily_budget REAL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                inputs_json TEXT NOT NULL,
                outputs_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );
            """
        )
        conn.commit()


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return {key: row[key] for key in row.keys()}


def create_user(email: str, password_hash: str) -> int | None:
    with get_connection() as conn:
        try:
            cursor = conn.execute(
                "INSERT INTO users(email, password_hash, created_at) VALUES (?, ?, ?)",
                (email.lower().strip(), password_hash, utc_now_iso()),
            )
            conn.commit()
            return int(cursor.lastrowid)
        except sqlite3.IntegrityError:
            return None


def get_user_by_email(email: str) -> dict[str, Any] | None:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT id, email, password_hash, created_at FROM users WHERE email = ?",
            (email.lower().strip(),),
        ).fetchone()
    return _row_to_dict(row)


def get_user_by_id(user_id: int) -> dict[str, Any] | None:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT id, email, password_hash, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    return _row_to_dict(row)


def upsert_profile(user_id: int, profile: dict[str, Any]) -> None:
    payload = {field: profile.get(field) for field in PROFILE_FIELDS}
    payload["allergies"] = payload.get("allergies") or ""
    payload["medical_notes"] = payload.get("medical_notes") or ""
    payload["daily_budget"] = payload.get("daily_budget")
    timestamp = utc_now_iso()

    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO profiles (
                user_id, age, sex, height_cm, weight_kg, activity_level,
                dietary_preference, allergies, goal, medical_notes, daily_budget, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                age = excluded.age,
                sex = excluded.sex,
                height_cm = excluded.height_cm,
                weight_kg = excluded.weight_kg,
                activity_level = excluded.activity_level,
                dietary_preference = excluded.dietary_preference,
                allergies = excluded.allergies,
                goal = excluded.goal,
                medical_notes = excluded.medical_notes,
                daily_budget = excluded.daily_budget,
                updated_at = excluded.updated_at
            """,
            (
                user_id,
                payload["age"],
                payload["sex"],
                payload["height_cm"],
                payload["weight_kg"],
                payload["activity_level"],
                payload["dietary_preference"],
                payload["allergies"],
                payload["goal"],
                payload["medical_notes"],
                payload["daily_budget"],
                timestamp,
            ),
        )
        conn.commit()


def get_profile(user_id: int) -> dict[str, Any] | None:
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT user_id, age, sex, height_cm, weight_kg, activity_level,
                   dietary_preference, allergies, goal, medical_notes, daily_budget, updated_at
            FROM profiles
            WHERE user_id = ?
            """,
            (user_id,),
        ).fetchone()
    return _row_to_dict(row)


def add_history(user_id: int, inputs_json: dict[str, Any], outputs_json: dict[str, Any]) -> int:
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO history(user_id, inputs_json, outputs_json, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                user_id,
                json.dumps(inputs_json, ensure_ascii=True),
                json.dumps(outputs_json, ensure_ascii=True),
                utc_now_iso(),
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_history(
    user_id: int,
    start_iso: str | None = None,
    end_iso: str | None = None,
) -> list[dict[str, Any]]:
    query = """
        SELECT id, user_id, inputs_json, outputs_json, created_at
        FROM history
        WHERE user_id = ?
    """
    params: list[Any] = [user_id]

    if start_iso:
        query += " AND created_at >= ?"
        params.append(start_iso)
    if end_iso:
        query += " AND created_at <= ?"
        params.append(end_iso)

    query += " ORDER BY created_at DESC"

    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()

    records: list[dict[str, Any]] = []
    for row in rows:
        record = _row_to_dict(row) or {}
        record["inputs_json"] = json.loads(record.get("inputs_json", "{}"))
        record["outputs_json"] = json.loads(record.get("outputs_json", "{}"))
        records.append(record)
    return records


def count_history(user_id: int) -> int:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM history WHERE user_id = ?",
            (user_id,),
        ).fetchone()
    if not row:
        return 0
    return int(row["cnt"])
