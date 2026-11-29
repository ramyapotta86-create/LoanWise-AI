"""Loan eligibility prediction service integrating the trained ML pipeline."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np

from backend.config import get_settings
from ml.preprocessing import (
    EXPECTED_FEATURES,
    IDENTIFIER_COLUMN,
    INVERSE_TARGET_MAPPING,
    TARGET_COLUMN,
    TARGET_MAPPING,
    build_single_applicant_frame,
)


class ModelUnavailableError(RuntimeError):
    """Raised when the trained ML model artifact cannot be loaded."""


@lru_cache(maxsize=1)
def _load_cached_model(model_path_str: str) -> Any:
    path = Path(model_path_str)
    if not path.exists():
        raise ModelUnavailableError(f"Trained model artifact not found at: {path}")
    try:
        return joblib.load(path)
    except Exception as exc:
        raise ModelUnavailableError(f"Failed to load trained model artifact: {exc}") from exc


def load_model_artifact(model_path: Optional[Path] = None) -> Any:
    """Load and cache the trained Scikit-learn pipeline from disk."""
    target_path = model_path if model_path is not None else get_settings().model_path
    return _load_cached_model(str(target_path.resolve()))


def clear_model_cache() -> None:
    """Clear the cached model instance (useful in tests)."""
    _load_cached_model.cache_clear()


def load_model_metadata(metadata_path: Optional[Path] = None) -> Optional[dict[str, Any]]:
    """Load saved Dataset 1 model metadata JSON if present."""
    path = metadata_path if metadata_path is not None else get_settings().model_metadata_path
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_evaluation_report(report_path: Optional[Path] = None) -> Optional[dict[str, Any]]:
    """Load saved Dataset 1 evaluation report JSON if present."""
    path = report_path if report_path is not None else get_settings().evaluation_report_path
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def get_model_info(
    model_path: Optional[Path] = None,
    metadata_path: Optional[Path] = None,
    report_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Return actual loaded model information, metadata, and evaluation metrics."""
    loaded_model = load_model_artifact(model_path=model_path)
    classifier = (
        loaded_model.named_steps["classifier"]
        if hasattr(loaded_model, "named_steps") and "classifier" in loaded_model.named_steps
        else loaded_model
    )
    algorithm = type(classifier).__name__
    supports_probability = hasattr(loaded_model, "predict_proba")

    metadata = load_model_metadata(metadata_path=metadata_path) or {}
    eval_report = load_evaluation_report(report_path=report_path) or {}

    return {
        "model_loaded": True,
        "model_name": metadata.get("best_model_display_name", algorithm),
        "algorithm": algorithm,
        "supports_probability": supports_probability,
        "dataset_id": metadata.get("dataset_id"),
        "dataset_version": metadata.get("dataset_version"),
        "required_input_features": metadata.get("required_input_features", list(EXPECTED_FEATURES)),
        "excluded_identifier": metadata.get("excluded_identifier", IDENTIFIER_COLUMN),
        "target_column": metadata.get("target_column", TARGET_COLUMN),
        "target_mapping": metadata.get("target_mapping", dict(TARGET_MAPPING)),
        "validation_metrics": metadata.get("validation_metrics"),
        "cv_metrics": metadata.get("cv_metrics"),
        "top_shap_features": metadata.get("top_shap_features"),
        "selection_rationale": eval_report.get("selection_rationale"),
        "generated_at_utc": metadata.get("generated_at_utc"),
    }


def _extract_positive_probability(model: Any, features_df: Any) -> Optional[float]:
    """Return probability of positive class (1 / 'Y') only if supported by the model."""
    if not hasattr(model, "predict_proba"):
        return None
    proba_matrix = np.asarray(model.predict_proba(features_df))
    if proba_matrix.ndim != 2 or proba_matrix.shape[1] < 2:
        return None
    classes = list(getattr(model, "classes_", [0, 1]))
    pos_idx = classes.index(1) if 1 in classes else 1
    return float(proba_matrix[0, pos_idx])


def predict_loan_eligibility(
    features: dict[str, Any],
    model: Optional[Any] = None,
) -> dict[str, Any]:
    """Run preprocessing and inference using the actual trained ML pipeline."""
    loaded_model = model if model is not None else load_model_artifact()
    applicant_df = build_single_applicant_frame([features])

    raw_pred = loaded_model.predict(applicant_df)[0]
    pred_int = int(raw_pred)
    loan_status = INVERSE_TARGET_MAPPING.get(pred_int, "Y" if pred_int == 1 else "N")
    approved = loan_status == "Y"
    prediction_label = "Approved" if approved else "Rejected"
    approval_probability = _extract_positive_probability(loaded_model, applicant_df)

    message = (
        "Loan application is predicted to be approved."
        if approved
        else "Loan application is predicted to be rejected."
    )

    return {
        "prediction": prediction_label,
        "loan_status": loan_status,
        "approved": approved,
        "approval_probability": approval_probability,
        "message": message,
    }
