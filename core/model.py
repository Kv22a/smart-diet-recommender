from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH = MODEL_DIR / "model.joblib"

ACTIVITY_LEVELS = [
    "sedentary",
    "lightly active",
    "moderately active",
    "very active",
    "athlete",
]

GOALS = ["fat loss", "maintenance", "muscle gain"]
DIETS = ["veg", "non-veg", "vegan"]
SEXES = ["female", "male", "other"]

NUMERIC_FEATURES = [
    "age",
    "height_cm",
    "weight_kg",
    "bmi",
    "daily_budget",
    "allergies_count",
]
CATEGORICAL_FEATURES = ["sex", "activity_level", "dietary_preference", "goal"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _activity_factor(activity_level: str) -> float:
    mapping = {
        "sedentary": 1.2,
        "lightly active": 1.375,
        "moderately active": 1.55,
        "very active": 1.725,
        "athlete": 1.9,
    }
    return mapping.get(activity_level.lower(), 1.4)


def _goal_adjustment(goal: str) -> int:
    mapping = {"fat loss": -350, "maintenance": 0, "muscle gain": 300}
    return mapping.get(goal.lower(), 0)


def _estimate_bmr(age: float, sex: str, height_cm: float, weight_kg: float) -> float:
    # Mifflin-St Jeor estimate with small neutral offset for "other".
    sex = sex.lower()
    sex_term = 5 if sex == "male" else (-161 if sex == "female" else -78)
    return (10 * weight_kg) + (6.25 * height_cm) - (5 * age) + sex_term


def _clean_allergies(allergies_raw: Any) -> list[str]:
    if allergies_raw is None:
        return []
    if isinstance(allergies_raw, list):
        return [str(item).strip().lower() for item in allergies_raw if str(item).strip()]
    if isinstance(allergies_raw, str):
        parts = [part.strip().lower() for part in allergies_raw.split(",")]
        return [part for part in parts if part]
    return []


def profile_to_feature_dict(profile: dict[str, Any]) -> dict[str, Any]:
    age = float(profile.get("age", 30))
    height_cm = float(profile.get("height_cm", 170))
    weight_kg = float(profile.get("weight_kg", 70))
    bmi = weight_kg / max((height_cm / 100) ** 2, 0.1)
    allergies = _clean_allergies(profile.get("allergies", ""))

    return {
        "age": age,
        "height_cm": height_cm,
        "weight_kg": weight_kg,
        "bmi": bmi,
        "daily_budget": float(profile.get("daily_budget") or 15.0),
        "allergies_count": float(len(allergies)),
        "sex": str(profile.get("sex", "other")).lower(),
        "activity_level": str(profile.get("activity_level", "moderately active")).lower(),
        "dietary_preference": str(profile.get("dietary_preference", "veg")).lower(),
        "goal": str(profile.get("goal", "maintenance")).lower(),
    }


def build_feature_frame(
    profile: dict[str, Any], feature_columns: list[str] | None = None
) -> pd.DataFrame:
    base = profile_to_feature_dict(profile)
    columns = feature_columns or FEATURE_COLUMNS
    payload: dict[str, Any] = {}
    for col in columns:
        if col in base:
            payload[col] = base[col]
        elif col in NUMERIC_FEATURES:
            payload[col] = 0.0
        else:
            payload[col] = "unknown"
    return pd.DataFrame([payload], columns=columns)


def _build_synthetic_dataset(n_samples: int = 800, random_state: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(random_state)

    ages = rng.integers(18, 70, size=n_samples)
    sexes = rng.choice(SEXES, size=n_samples, p=[0.46, 0.46, 0.08])
    heights = np.clip(rng.normal(170, 10, size=n_samples), 145, 205)
    bmis = np.clip(rng.normal(25, 4.5, size=n_samples), 17, 42)
    weights = bmis * ((heights / 100) ** 2)
    activity = rng.choice(ACTIVITY_LEVELS, size=n_samples, p=[0.27, 0.29, 0.24, 0.16, 0.04])
    goals = rng.choice(GOALS, size=n_samples, p=[0.4, 0.3, 0.3])
    diets = rng.choice(DIETS, size=n_samples, p=[0.35, 0.45, 0.2])
    budgets = np.clip(rng.normal(18, 6, size=n_samples), 5, 60)
    allergies_count = rng.integers(0, 4, size=n_samples)

    df = pd.DataFrame(
        {
            "age": ages.astype(float),
            "height_cm": heights.astype(float),
            "weight_kg": weights.astype(float),
            "bmi": bmis.astype(float),
            "daily_budget": budgets.astype(float),
            "allergies_count": allergies_count.astype(float),
            "sex": sexes,
            "activity_level": activity,
            "dietary_preference": diets,
            "goal": goals,
        }
    )

    bmr = [
        _estimate_bmr(age=row.age, sex=row.sex, height_cm=row.height_cm, weight_kg=row.weight_kg)
        for row in df.itertuples()
    ]
    activity_factor = np.array([_activity_factor(item) for item in df["activity_level"]])
    goal_adj = np.array([_goal_adjustment(item) for item in df["goal"]])
    budget_adj = (df["daily_budget"].to_numpy() - 18) * 7
    allergy_adj = -df["allergies_count"].to_numpy() * 10
    noise = rng.normal(0, 85, size=n_samples)

    calories = np.array(bmr) * activity_factor + goal_adj + budget_adj + allergy_adj + noise
    calories = np.clip(calories, 1200, 4200)

    target = pd.Series(calories, name="target_calories")
    return df, target


def train_baseline_model(model_path: Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    X, y = _build_synthetic_dataset()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    estimator = RandomForestRegressor(
        n_estimators=220,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
    pipeline.fit(X, y)
    train_score = float(r2_score(y, pipeline.predict(X)))

    background_idx = np.random.default_rng(123).choice(len(X), size=min(240, len(X)), replace=False)
    background_X = X.iloc[background_idx].reset_index(drop=True)
    background_y = y.iloc[background_idx].reset_index(drop=True)

    artifact = {
        "model": pipeline,
        "feature_columns": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "background_X": background_X,
        "background_y": background_y,
        "metadata": {
            "name": "baseline_random_forest",
            "version": "1.0.0",
            "trained_at": _utc_now(),
            "source": "synthetic",
            "train_r2": round(train_score, 4),
        },
    }
    joblib.dump(artifact, model_path)
    return artifact


def _discover_model_path() -> Path | None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if DEFAULT_MODEL_PATH.exists():
        return DEFAULT_MODEL_PATH
    candidates = sorted(MODEL_DIR.glob("*.joblib")) + sorted(MODEL_DIR.glob("*.pkl"))
    return candidates[0] if candidates else None


def _normalize_loaded_artifact(raw_artifact: Any, model_path: Path) -> dict[str, Any]:
    if isinstance(raw_artifact, dict) and "model" in raw_artifact:
        artifact = dict(raw_artifact)
        artifact.setdefault("feature_columns", FEATURE_COLUMNS)
        artifact.setdefault("metadata", {})
        artifact["metadata"].setdefault("loaded_from", str(model_path))
        artifact["metadata"].setdefault("source", "external")
        return artifact

    return {
        "model": raw_artifact,
        "feature_columns": FEATURE_COLUMNS,
        "metadata": {
            "name": "external_model",
            "version": "unknown",
            "trained_at": "unknown",
            "source": "external",
            "loaded_from": str(model_path),
        },
    }


@st.cache_resource(show_spinner=False)
def load_or_train_model() -> dict[str, Any]:
    existing_path = _discover_model_path()
    if existing_path:
        try:
            raw = joblib.load(existing_path)
            return _normalize_loaded_artifact(raw, existing_path)
        except Exception:
            return train_baseline_model(DEFAULT_MODEL_PATH)
    return train_baseline_model(DEFAULT_MODEL_PATH)


def ensure_model_ready() -> dict[str, Any]:
    return load_or_train_model()


def _rule_based_calories(profile: dict[str, Any]) -> int:
    age = float(profile.get("age", 30))
    sex = str(profile.get("sex", "other"))
    height_cm = float(profile.get("height_cm", 170))
    weight_kg = float(profile.get("weight_kg", 70))
    activity = str(profile.get("activity_level", "moderately active"))
    goal = str(profile.get("goal", "maintenance"))
    daily_budget = float(profile.get("daily_budget") or 15.0)
    allergies = _clean_allergies(profile.get("allergies"))

    bmr = _estimate_bmr(age=age, sex=sex, height_cm=height_cm, weight_kg=weight_kg)
    calories = bmr * _activity_factor(activity) + _goal_adjustment(goal)
    calories += (daily_budget - 18) * 5
    calories -= len(allergies) * 10
    return int(np.clip(calories, 1200, 4200))


def _extract_model_and_feature_columns(artifact: dict[str, Any]) -> tuple[Any, list[str]]:
    model_obj = artifact.get("model")
    feature_columns = artifact.get("feature_columns") or FEATURE_COLUMNS
    return model_obj, list(feature_columns)


def predict_calorie_target(profile: dict[str, Any], artifact: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    model_obj, feature_columns = _extract_model_and_feature_columns(artifact)
    input_frame = build_feature_frame(profile, feature_columns=feature_columns)
    model_details: dict[str, Any] = {
        "prediction_mode": "ml",
        "feature_columns_used": feature_columns,
    }

    try:
        prediction = float(model_obj.predict(input_frame)[0])
        prediction = float(np.clip(prediction, 1200, 4200))
        model_details["prediction_mode"] = "ml"
        return int(round(prediction)), model_details
    except Exception:
        fallback_value = _rule_based_calories(profile)
        model_details["prediction_mode"] = "rule_fallback"
        model_details["fallback_reason"] = "Model prediction failed or model not compatible."
        return fallback_value, model_details


def _macro_split(goal: str) -> dict[str, float]:
    goal = goal.lower()
    if goal == "fat loss":
        return {"protein_pct": 0.35, "carb_pct": 0.35, "fat_pct": 0.30}
    if goal == "muscle gain":
        return {"protein_pct": 0.30, "carb_pct": 0.45, "fat_pct": 0.25}
    return {"protein_pct": 0.30, "carb_pct": 0.40, "fat_pct": 0.30}


def _build_macro_summary(calories: int, goal: str) -> dict[str, Any]:
    split = _macro_split(goal)
    protein_g = int(round((calories * split["protein_pct"]) / 4))
    carbs_g = int(round((calories * split["carb_pct"]) / 4))
    fat_g = int(round((calories * split["fat_pct"]) / 9))
    return {
        "calories": calories,
        "protein_pct": round(split["protein_pct"] * 100, 1),
        "carb_pct": round(split["carb_pct"] * 100, 1),
        "fat_pct": round(split["fat_pct"] * 100, 1),
        "protein_g": protein_g,
        "carbs_g": carbs_g,
        "fat_g": fat_g,
    }


MEAL_LIBRARY: dict[str, dict[str, list[str]]] = {
    "veg": {
        "breakfast": [
            "Greek yogurt bowl with berries and chia",
            "Vegetable poha with peanuts",
            "Overnight oats with banana and flax",
            "Besan chilla with mint chutney",
            "Paneer stuffed multigrain toast",
            "Vegetable upma with sprouts",
            "Smoothie bowl with seeds and oats",
        ],
        "lunch": [
            "Rajma + brown rice + cucumber salad",
            "Tofu quinoa bowl with roasted veggies",
            "Dal khichdi + curd + sauteed greens",
            "Chickpea salad wrap + fruit",
            "Palak paneer + millet roti",
            "Lentil soup + whole wheat pita + salad",
            "Mixed bean burrito bowl",
        ],
        "dinner": [
            "Vegetable stir fry + tofu + rice",
            "Paneer tikka + sauteed broccoli",
            "Moong dal dosa + vegetable sambar",
            "Quinoa pulao + raita",
            "Stuffed bell peppers with beans",
            "Mushroom curry + chapati + salad",
            "Soba noodles with edamame and veggies",
        ],
        "snacks": [
            "Roasted chickpeas + buttermilk",
            "Fruit + handful of almonds",
            "Hummus with carrot sticks",
            "Protein smoothie (plant blend)",
            "Sprout salad cup",
            "Makhanas with spices",
            "Cottage cheese cubes + tomato",
        ],
    },
    "non-veg": {
        "breakfast": [
            "Veg omelette + whole grain toast",
            "Protein oats with whey and banana",
            "Scrambled eggs + sauteed spinach",
            "Chicken sandwich on multigrain bread",
            "Greek yogurt parfait + walnuts",
            "Egg bhurji wrap + salad",
            "Cottage cheese + fruit + seeds",
        ],
        "lunch": [
            "Grilled chicken + quinoa + veggies",
            "Fish curry + red rice + salad",
            "Turkey wrap + yogurt dip",
            "Chicken rice bowl with beans",
            "Tuna salad + sourdough toast",
            "Lean mutton stew + millet roti",
            "Egg fried rice (olive oil) + veggies",
        ],
        "dinner": [
            "Baked salmon + sweet potato + greens",
            "Chicken stir fry + brown rice",
            "Egg curry + chapati + cucumber",
            "Prawn quinoa pilaf + salad",
            "Turkey meatballs + whole wheat pasta",
            "Grilled chicken tikka + sauteed veggies",
            "Fish tacos (corn tortillas) + slaw",
        ],
        "snacks": [
            "Boiled eggs + fruit",
            "Greek yogurt + pumpkin seeds",
            "Protein shake + peanut butter toast",
            "Roasted chana + coconut water",
            "Chicken soup cup",
            "Apple + cottage cheese",
            "Trail mix + buttermilk",
        ],
    },
    "vegan": {
        "breakfast": [
            "Tofu scramble + whole grain toast",
            "Oats with soy milk, berries and seeds",
            "Peanut butter banana smoothie",
            "Chickpea flour pancakes + salsa",
            "Millet porridge with nuts",
            "Avocado toast + hemp seeds",
            "Fruit chia pudding with oat milk",
        ],
        "lunch": [
            "Lentil quinoa bowl + tahini drizzle",
            "Chickpea spinach curry + brown rice",
            "Tofu burrito bowl + black beans",
            "Tempeh stir fry + soba noodles",
            "Bean chili + roasted veggies",
            "Falafel wrap + hummus salad",
            "Edamame rice bowl + avocado",
        ],
        "dinner": [
            "Tofu tikka + millet roti + salad",
            "Vegan pasta with lentil bolognese",
            "Stuffed sweet potato + bean salsa",
            "Miso tofu soup + rice + greens",
            "Chickpea coconut curry + quinoa",
            "Mushroom tofu stir fry + noodles",
            "Black bean tacos + guacamole",
        ],
        "snacks": [
            "Roasted edamame + fruit",
            "Hummus + cucumber sticks",
            "Peanut chikki + herbal tea",
            "Vegan protein shake",
            "Apple slices + tahini dip",
            "Trail mix + coconut water",
            "Popcorn (air popped) + seeds",
        ],
    },
}

COMMON_SUBSTITUTIONS = {
    "dairy": "Swap milk/yogurt/paneer for lactose-free yogurt, tofu, or soy alternatives.",
    "nuts": "Use roasted seeds, chickpeas, or soy crisps instead of nuts/nut butters.",
    "gluten": "Replace wheat breads/rotis with rice, quinoa, millet, or gluten-free oats.",
    "egg": "Use tofu scramble, chickpea flour omelette, or flax-egg binders.",
    "soy": "Use paneer, eggs, legumes, or lean meats instead of tofu/tempeh/soy chunks.",
    "shellfish": "Swap prawns/shellfish with fish, chicken, tofu, or legumes.",
}


def _goal_specific_tip(goal: str) -> str:
    goal = goal.lower()
    if goal == "fat loss":
        return "Prioritize high-fiber vegetables and lean proteins to improve satiety."
    if goal == "muscle gain":
        return "Include a protein-rich snack within 60 minutes after workouts."
    return "Balance meals across the day and keep portions consistent."


def _build_substitutions(dietary_preference: str, allergies: list[str]) -> list[str]:
    substitutions: list[str] = []
    diet = dietary_preference.lower()
    if diet in {"veg", "vegan"}:
        substitutions.append("For non-veg meals, swap chicken/fish with tofu, tempeh, or soy chunks.")
    if diet == "non-veg":
        substitutions.append("For veg alternatives, swap meat with paneer, tofu, lentils, or mixed beans.")

    for allergy in allergies:
        for key, suggestion in COMMON_SUBSTITUTIONS.items():
            if key in allergy:
                substitutions.append(suggestion)
    if not substitutions:
        substitutions.append("No allergy-specific swaps needed based on your current profile.")
    return substitutions


def _meal_for_day(diet_pref: str, meal_type: str, day_idx: int) -> str:
    options = MEAL_LIBRARY.get(diet_pref, MEAL_LIBRARY["veg"]).get(meal_type, [])
    if not options:
        return "Balanced whole-food meal"
    return options[day_idx % len(options)]


def _build_7_day_plan(profile: dict[str, Any], calories: int) -> list[dict[str, Any]]:
    diet_pref = str(profile.get("dietary_preference", "veg")).lower()
    goal = str(profile.get("goal", "maintenance")).lower()
    plan: list[dict[str, Any]] = []
    for i in range(7):
        day_num = i + 1
        meal_plan = {
            "day": f"Day {day_num}",
            "breakfast": _meal_for_day(diet_pref, "breakfast", i),
            "lunch": _meal_for_day(diet_pref, "lunch", i),
            "dinner": _meal_for_day(diet_pref, "dinner", i),
            "snacks": _meal_for_day(diet_pref, "snacks", i),
            "daily_calorie_target": calories,
            "focus_tip": _goal_specific_tip(goal),
        }
        plan.append(meal_plan)
    return plan


def _hydration_tips(profile: dict[str, Any]) -> list[str]:
    weight_kg = float(profile.get("weight_kg", 70))
    activity = str(profile.get("activity_level", "moderately active")).lower()
    baseline_ml = int(weight_kg * 35)
    activity_bonus = {
        "sedentary": 0,
        "lightly active": 250,
        "moderately active": 500,
        "very active": 750,
        "athlete": 1000,
    }.get(activity, 500)
    target_liters = (baseline_ml + activity_bonus) / 1000

    return [
        f"Daily hydration target: about {target_liters:.1f} L of water.",
        "Add electrolytes for workouts longer than 45 minutes.",
        "Keep urine pale yellow; increase fluids in hot weather.",
    ]


def generate_recommendation(profile: dict[str, Any], artifact: dict[str, Any] | None = None) -> dict[str, Any]:
    artifact = artifact or ensure_model_ready()
    calories, model_details = predict_calorie_target(profile, artifact)
    macros = _build_macro_summary(calories, str(profile.get("goal", "maintenance")))
    allergies = _clean_allergies(profile.get("allergies", ""))
    substitutions = _build_substitutions(str(profile.get("dietary_preference", "veg")), allergies)
    plan = _build_7_day_plan(profile, calories)

    plan_summary = (
        f"{str(profile.get('goal', 'maintenance')).title()} plan at {calories} kcal/day "
        f"with {macros['protein_g']}g protein."
    )

    return {
        "plan_summary": plan_summary,
        "calorie_target": calories,
        "macro_summary": macros,
        "hydration_tips": _hydration_tips(profile),
        "substitutions": substitutions,
        "daily_plan": plan,
        "model_info": {
            "prediction_mode": model_details.get("prediction_mode", "unknown"),
            "metadata": artifact.get("metadata", {}),
        },
        "generated_at": _utc_now(),
    }


def to_history_payload(profile: dict[str, Any], recommendation: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    inputs = {
        key: profile.get(key)
        for key in [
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
    }
    outputs = {
        "plan_summary": recommendation.get("plan_summary"),
        "calorie_target": recommendation.get("calorie_target"),
        "macro_summary": recommendation.get("macro_summary"),
        "model_info": recommendation.get("model_info"),
        "generated_at": recommendation.get("generated_at"),
    }
    return inputs, outputs
