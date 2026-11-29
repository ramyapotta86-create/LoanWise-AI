"""Loan decision SHAP explanation service integrating the trained ML pipeline."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Optional

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from backend.services.prediction import (
    _extract_positive_probability,
    load_model_artifact,
)
from ml.evaluate import _build_shap_explainer, _normalize_shap_output
from ml.preprocessing import (
    INVERSE_TARGET_MAPPING,
    build_single_applicant_frame,
    get_feature_names,
    load_dataset_1_train,
    split_features_and_target,
)


class UnsupportedExplainerError(ValueError):
    """Raised when the loaded model cannot be explained with supported SHAP explainers."""


class ExplanationArtifactError(RuntimeError):
    """Raised when required explanation dependencies or background data are missing."""


@lru_cache(maxsize=1)
def _load_cached_background_features() -> pd.DataFrame:
    """Load Dataset 1 training features for SHAP explainers that require background data."""
    try:
        df = load_dataset_1_train()
        X, _ = split_features_and_target(df)
        return X
    except FileNotFoundError as exc:
        raise ExplanationArtifactError(f"SHAP background training dataset not found: {exc}") from exc


def clear_explanation_cache() -> None:
    """Clear cached background features (useful in tests)."""
    _load_cached_background_features.cache_clear()


def _build_human_summary(
    prediction_label: str,
    positive_contributions: list[dict[str, Any]],
    negative_contributions: list[dict[str, Any]],
) -> str:
    """Create a concise explanation summary grounded strictly in top SHAP contributions."""
    top_pos = ", ".join(
        f"{c['feature']} (+{c['shap_value']:.3f})" for c in positive_contributions[:3]
    ) or "none"
    top_neg = ", ".join(
        f"{c['feature']} ({c['shap_value']:.3f})" for c in negative_contributions[:3]
    ) or "none"
    return (
        f"Predicted '{prediction_label}'. Top factors increasing approval score: {top_pos}. "
        f"Top factors decreasing approval score: {top_neg}."
    )


def explain_prediction(
    features: dict[str, Any],
    model: Optional[Any] = None,
) -> dict[str, Any]:
    """Generate actual SHAP feature attributions using the loaded ML pipeline."""
    loaded_model = model if model is not None else load_model_artifact()
    if (
        not hasattr(loaded_model, "named_steps")
        or "preprocessing" not in loaded_model.named_steps
        or "classifier" not in loaded_model.named_steps
    ):
        raise UnsupportedExplainerError(
            "Loaded model must be a pipeline with 'preprocessing' and 'classifier' steps for SHAP explanation."
        )

    preprocessor = loaded_model.named_steps["preprocessing"]
    classifier = loaded_model.named_steps["classifier"]

    applicant_df = build_single_applicant_frame([features])
    X_row_tx = preprocessor.transform(applicant_df)
    feature_names = get_feature_names(preprocessor)

    if isinstance(classifier, (DecisionTreeClassifier, RandomForestClassifier, GradientBoostingClassifier)):
        X_bg_tx = X_row_tx
    else:
        X_bg = _load_cached_background_features()
        X_bg_tx = preprocessor.transform(X_bg)

    try:
        explainer, explainer_name = _build_shap_explainer(classifier, X_bg_tx)
        raw_shap = explainer.shap_values(X_row_tx)
    except Exception as exc:
        raise UnsupportedExplainerError(
            f"SHAP explanation failed for classifier '{type(classifier).__name__}': {exc}"
        ) from exc

    shap_arr, base_val = _normalize_shap_output(
        raw_shap,
        getattr(explainer, "expected_value", 0.0),
        n_samples=1,
        n_features=len(feature_names),
    )

    row_shap = shap_arr[0]
    pred_int = int(loaded_model.predict(applicant_df)[0])
    loan_status = INVERSE_TARGET_MAPPING.get(pred_int, "Y" if pred_int == 1 else "N")
    approved = loan_status == "Y"
    prediction_label = "Approved" if approved else "Rejected"
    approval_probability = _extract_positive_probability(loaded_model, applicant_df)

    contributions = [
        {
            "feature": name,
            "transformed_value": float(X_row_tx.iloc[0][name]),
            "shap_value": float(val),
            "direction": "positive" if float(val) >= 0.0 else "negative",
        }
        for name, val in zip(feature_names, row_shap)
    ]
    contributions_sorted = sorted(contributions, key=lambda c: abs(c["shap_value"]), reverse=True)
    positive_contributions = [c for c in contributions_sorted if c["shap_value"] > 0.0]
    negative_contributions = [c for c in contributions_sorted if c["shap_value"] < 0.0]

    summary = _build_human_summary(prediction_label, positive_contributions, negative_contributions)

    return {
        "explainer_type": explainer_name,
        "prediction": prediction_label,
        "loan_status": loan_status,
        "approved": approved,
        "approval_probability": approval_probability,
        "base_value": float(base_val),
        "positive_contributions": positive_contributions,
        "negative_contributions": negative_contributions,
        "all_contributions": contributions_sorted,
        "summary": summary,
        "disclaimer": (
            "SHAP attributions explain how features contributed to this model's output; "
            "they do not establish causal relationships or guarantee fairness."
        ),
    }
