"""Tests for GET /model-info endpoint and model availability handling."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.services.prediction import clear_model_cache, load_model_artifact


@pytest.fixture()
def model_info_client(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("backend.main.init_db", lambda: None)
    clear_model_cache()
    with TestClient(app) as client:
        yield client
    clear_model_cache()


def test_get_model_info_actual_loaded_model(model_info_client) -> None:
    resp = model_info_client.get("/model-info")
    assert resp.status_code == 200
    data = resp.json()

    assert data["model_loaded"] is True
    assert data["model_name"] == "Random Forest"
    assert data["algorithm"] == "RandomForestClassifier"
    assert data["supports_probability"] is True
    assert data["dataset_id"] == "altruistdelhite04/loan-prediction-problem-dataset"
    assert data["excluded_identifier"] == "Loan_ID"
    assert data["target_column"] == "Loan_Status"
    assert data["target_mapping"] == {"N": 0, "Y": 1}
    assert len(data["required_input_features"]) == 11
    assert data["validation_metrics"]["accuracy"] == pytest.approx(0.8373983739837398)
    assert data["cv_metrics"]["roc_auc"] == pytest.approx(0.7623338242374466)
    assert "Credit_History" in data["top_shap_features"]
    assert data["selection_rationale"]


def test_get_model_info_returns_503_when_model_unavailable_mocked(
    model_info_client,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing_path = tmp_path / "missing.joblib"

    def _raise_missing(model_path=None):
        return load_model_artifact(model_path=missing_path)

    monkeypatch.setattr("backend.services.prediction.load_model_artifact", _raise_missing)
    resp = model_info_client.get("/model-info")
    assert resp.status_code == 503
    assert "not found" in resp.json()["detail"].lower()
