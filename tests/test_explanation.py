"""Tests for SHAP explainability service and /explain endpoint."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from backend.database import Base, create_db_engine, get_db
from backend.main import app
from backend.services.explanation import clear_explanation_cache
from backend.services.prediction import clear_model_cache


@pytest.fixture()
def explain_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide an isolated TestClient with two distinct authenticated users."""
    db_file = tmp_path / "test_explain.db"
    test_engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    Base.metadata.create_all(bind=test_engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine, future=True)

    def _override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    monkeypatch.setattr("backend.main.init_db", lambda: None)
    app.dependency_overrides[get_db] = _override_get_db
    clear_model_cache()
    clear_explanation_cache()
    try:
        with TestClient(app) as client:
            # User 1
            client.post(
                "/auth/signup",
                json={"name": "User One", "email": "u1@example.com", "password": "StrongPass123!"},
            )
            u1_token = client.post(
                "/auth/login",
                json={"email": "u1@example.com", "password": "StrongPass123!"},
            ).json()["access_token"]

            # User 2
            client.post(
                "/auth/signup",
                json={"name": "User Two", "email": "u2@example.com", "password": "StrongPass123!"},
            )
            u2_token = client.post(
                "/auth/login",
                json={"email": "u2@example.com", "password": "StrongPass123!"},
            ).json()["access_token"]

            yield (
                client,
                {"Authorization": f"Bearer {u1_token}"},
                {"Authorization": f"Bearer {u2_token}"},
            )
    finally:
        clear_model_cache()
        clear_explanation_cache()
        app.dependency_overrides.clear()
        test_engine.dispose()


def _sample_applicant() -> dict:
    return {
        "Gender": "Male",
        "Married": "Yes",
        "Dependents": "1",
        "Education": "Graduate",
        "Self_Employed": "No",
        "ApplicantIncome": 5500.0,
        "CoapplicantIncome": 1800.0,
        "LoanAmount": 140.0,
        "Loan_Amount_Term": 360.0,
        "Credit_History": 1.0,
        "Property_Area": "Semiurban",
    }


# --- Actual ML + SHAP Integration Tests ---


def test_explain_by_prediction_id_and_by_applicant_input(explain_client) -> None:
    client, u1_headers, _ = explain_client

    pred_resp = client.post("/predict", json=_sample_applicant(), headers=u1_headers)
    assert pred_resp.status_code == 200
    pred_id = pred_resp.json()["prediction_id"]

    # Explain using prediction_id
    exp_by_id = client.post("/explain", json={"prediction_id": pred_id}, headers=u1_headers)
    assert exp_by_id.status_code == 200
    data = exp_by_id.json()
    assert data["prediction_id"] == pred_id
    assert data["explainer_type"] == "TreeExplainer"
    assert data["prediction"] in {"Approved", "Rejected"}
    assert len(data["all_contributions"]) > 0
    assert all(c["direction"] == "positive" and c["shap_value"] > 0 for c in data["positive_contributions"])
    assert all(c["direction"] == "negative" and c["shap_value"] < 0 for c in data["negative_contributions"])
    assert data["summary"]
    assert "causal" in data["disclaimer"].lower()

    # Explain directly from applicant_input
    exp_by_input = client.post("/explain", json={"applicant_input": _sample_applicant()}, headers=u1_headers)
    assert exp_by_input.status_code == 200
    data2 = exp_by_input.json()
    assert data2["prediction_id"] is None
    assert data2["prediction"] == data["prediction"]
    assert data2["approval_probability"] == pytest.approx(data["approval_probability"])


def test_explain_invalid_prediction_id_and_cross_user_access_prevented(explain_client) -> None:
    client, u1_headers, u2_headers = explain_client

    pred_resp = client.post("/predict", json=_sample_applicant(), headers=u1_headers)
    pred_id = pred_resp.json()["prediction_id"]

    # Nonexistent prediction_id -> 404
    missing_resp = client.post("/explain", json={"prediction_id": 99999}, headers=u1_headers)
    assert missing_resp.status_code == 404

    # Cross-user access -> 403 Forbidden
    cross_resp = client.post("/explain", json={"prediction_id": pred_id}, headers=u2_headers)
    assert cross_resp.status_code == 403

    # Neither or both fields provided -> 422
    assert client.post("/explain", json={}, headers=u1_headers).status_code == 422
    assert (
        client.post(
            "/explain",
            json={"prediction_id": pred_id, "applicant_input": _sample_applicant()},
            headers=u1_headers,
        ).status_code
        == 422
    )


# --- Mocked / Isolated Error-Handling Tests ---


def test_explain_handles_unsupported_model_type_mocked(
    explain_client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, u1_headers, _ = explain_client

    class _IncompatibleModel:
        def predict(self, df):
            return np.array([1] * len(df))

    monkeypatch.setattr(
        "backend.services.explanation.load_model_artifact",
        lambda model_path=None: _IncompatibleModel(),
    )

    resp = client.post("/explain", json={"applicant_input": _sample_applicant()}, headers=u1_headers)
    assert resp.status_code == 400
    assert "preprocessing" in resp.json()["detail"].lower()


def test_explain_handles_missing_explanation_artifact_mocked(
    explain_client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.services.explanation import ExplanationArtifactError

    client, u1_headers, _ = explain_client

    def _raise_missing_artifact(_features):
        raise ExplanationArtifactError("SHAP background training dataset not found.")

    monkeypatch.setattr("backend.main.explain_prediction", _raise_missing_artifact)
    resp = client.post("/explain", json={"applicant_input": _sample_applicant()}, headers=u1_headers)
    assert resp.status_code == 503
    assert "not found" in resp.json()["detail"].lower()
