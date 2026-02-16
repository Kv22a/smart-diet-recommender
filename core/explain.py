from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.inspection import permutation_importance

from core import model


def _friendly_feature_name(feature_name: str) -> str:
    clean = feature_name.replace("num__", "").replace("cat__", "")
    if "_" in clean and not clean.endswith("_kg"):
        clean = clean.replace("_", " ")
    return clean.title()


def _extract_components(artifact: dict[str, Any]) -> tuple[Any, Any, Any]:
    model_obj = artifact.get("model")
    preprocessor = None
    estimator = model_obj
    if hasattr(model_obj, "named_steps"):
        preprocessor = model_obj.named_steps.get("preprocessor")
        estimator = model_obj.named_steps.get("model", model_obj)
    return model_obj, preprocessor, estimator


def _top_factors(feature_names: list[str], values: np.ndarray, k: int = 8) -> list[dict[str, Any]]:
    if len(values) == 0:
        return []
    ranked_idx = np.argsort(np.abs(values))[::-1][:k]
    factors: list[dict[str, Any]] = []
    for idx in ranked_idx:
        raw_value = float(values[idx])
        factors.append(
            {
                "feature": _friendly_feature_name(feature_names[idx]),
                "raw_feature": feature_names[idx],
                "score": round(abs(raw_value), 5),
                "direction": "increase" if raw_value >= 0 else "decrease",
                "signed_score": round(raw_value, 5),
            }
        )
    return factors


def _shap_explanation(
    profile: dict[str, Any], artifact: dict[str, Any], calorie_target: int
) -> dict[str, Any] | None:
    try:
        import shap  # type: ignore
    except Exception:
        return None

    model_obj, preprocessor, estimator = _extract_components(artifact)
    if preprocessor is None or not hasattr(estimator, "feature_importances_"):
        return None

    try:
        feature_columns = artifact.get("feature_columns")
        input_frame = model.build_feature_frame(profile, feature_columns=feature_columns)
        transformed = preprocessor.transform(input_frame)

        background_X = artifact.get("background_X")
        if isinstance(background_X, pd.DataFrame):
            background = preprocessor.transform(background_X.head(120))
        else:
            background = transformed

        explainer = shap.TreeExplainer(estimator, data=background, feature_perturbation="interventional")
        shap_values = explainer.shap_values(transformed)
        shap_values_arr = np.array(shap_values).reshape(-1)

        feature_names = preprocessor.get_feature_names_out().tolist()
        factors = _top_factors(feature_names, shap_values_arr, k=8)
        narrative = [
            f"{item['feature']} shows a {item['direction']} effect on your calorie target."
            for item in factors[:4]
        ]
        return {
            "method": "shap",
            "calorie_target": calorie_target,
            "factors": factors,
            "narrative": narrative,
            "note": "SHAP values are local to this profile.",
        }
    except Exception:
        return None


def _feature_importance_explanation(
    profile: dict[str, Any], artifact: dict[str, Any], calorie_target: int
) -> dict[str, Any] | None:
    _model_obj, preprocessor, estimator = _extract_components(artifact)
    if not hasattr(estimator, "feature_importances_"):
        return None

    try:
        importances = np.asarray(estimator.feature_importances_, dtype=float)
        if preprocessor is not None and hasattr(preprocessor, "get_feature_names_out"):
            feature_names = preprocessor.get_feature_names_out().tolist()
        else:
            feature_names = list(artifact.get("feature_columns") or model.FEATURE_COLUMNS)

        top_idx = np.argsort(importances)[::-1][:8]
        factors: list[dict[str, Any]] = []
        for idx in top_idx:
            score = float(importances[idx])
            factors.append(
                {
                    "feature": _friendly_feature_name(feature_names[idx]),
                    "raw_feature": feature_names[idx],
                    "score": round(score, 5),
                    "direction": "higher_priority",
                    "signed_score": round(score, 5),
                }
            )

        narrative = [
            f"{item['feature']} is one of the strongest model signals used for this prediction."
            for item in factors[:4]
        ]
        return {
            "method": "feature_importance",
            "calorie_target": calorie_target,
            "factors": factors,
            "narrative": narrative,
            "note": "Feature importance is global to the model, not only this profile.",
        }
    except Exception:
        return None


def _permutation_explanation(
    profile: dict[str, Any], artifact: dict[str, Any], calorie_target: int
) -> dict[str, Any] | None:
    model_obj, _preprocessor, estimator = _extract_components(artifact)
    background_X = artifact.get("background_X")
    background_y = artifact.get("background_y")
    if background_X is None or background_y is None:
        return None
    if not hasattr(estimator, "predict"):
        return None

    try:
        if not isinstance(background_X, pd.DataFrame):
            background_X = pd.DataFrame(background_X, columns=artifact.get("feature_columns") or model.FEATURE_COLUMNS)
        result = permutation_importance(
            model_obj,
            background_X,
            np.asarray(background_y),
            n_repeats=5,
            random_state=42,
            n_jobs=1,
        )
        importances = result.importances_mean
        feature_names = background_X.columns.tolist()
        factors = _top_factors(feature_names, importances, k=8)
        narrative = [
            f"Changing {item['feature']} has a notable effect on predicted calories."
            for item in factors[:4]
        ]
        return {
            "method": "permutation_importance",
            "calorie_target": calorie_target,
            "factors": factors,
            "narrative": narrative,
            "note": "Permutation importance measures sensitivity by shuffling each input feature.",
        }
    except Exception:
        return None


def _rule_explanation(profile: dict[str, Any], calorie_target: int) -> dict[str, Any]:
    age = float(profile.get("age", 30))
    weight = float(profile.get("weight_kg", 70))
    activity = str(profile.get("activity_level", "moderately active"))
    goal = str(profile.get("goal", "maintenance"))
    diet = str(profile.get("dietary_preference", "veg"))

    factors = [
        {"feature": "Weight Kg", "score": round(weight / 100, 3), "direction": "increase", "signed_score": round(weight / 100, 3)},
        {"feature": "Activity Level", "score": 0.4, "direction": "increase", "signed_score": 0.4},
        {"feature": "Goal", "score": 0.3, "direction": "increase" if goal == "muscle gain" else "decrease", "signed_score": 0.3},
        {"feature": "Age", "score": round(max(0, (40 - age) / 100), 3), "direction": "decrease" if age > 40 else "increase", "signed_score": 0.15},
    ]

    narrative = [
        f"Your {activity} activity level drives a higher maintenance calorie requirement.",
        f"The {goal} goal shifts daily calories and macro split recommendations.",
        f"Diet preference ({diet}) affects meal composition and substitutions, not just calories.",
    ]

    return {
        "method": "rule_based",
        "calorie_target": calorie_target,
        "factors": factors,
        "narrative": narrative,
        "note": "Fallback explanation based on nutrition rules and profile attributes.",
    }


def _compute_explanation(profile: dict[str, Any], calorie_target: int) -> dict[str, Any]:
    artifact = model.ensure_model_ready()

    for builder in (_shap_explanation, _feature_importance_explanation, _permutation_explanation):
        result = builder(profile, artifact, calorie_target)
        if result:
            return result
    return _rule_explanation(profile, calorie_target)


@st.cache_data(show_spinner=False)
def _cached_explanation(profile_json: str, calorie_target: int) -> dict[str, Any]:
    profile = json.loads(profile_json)
    return _compute_explanation(profile, calorie_target)


def get_explanation(profile: dict[str, Any], recommendation: dict[str, Any]) -> dict[str, Any]:
    calorie_target = int(recommendation.get("calorie_target", 0))
    payload = json.dumps(profile, sort_keys=True)
    return _cached_explanation(payload, calorie_target)
