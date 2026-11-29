"""Tests for ML model integration, /predict endpoint, validation, and error handling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from backend.database import Base, create_db_engine, get_db
from backend.main import app
from backend.models import PredictionRecord
from backend.services.prediction import clear_model_cache, load_model_artifact


@pytest.fixture()
def prediction_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide an isolated TestClient with a pre-authenticated user and temp SQLite DB."""
    db_file = tmp_path / "test_predict.db"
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
    try:
        with TestClient(app) as client:
            client.post(
                "/auth/signup",
                json={"name": "Loan Tester", "email": "tester@example.com", "password": "StrongPass123!"},
            )
            login_resp = client.post(
                "/auth/login",
                json={"email": "tester@example.com", "password": "StrongPass123!"},
            )
            token = login_resp.json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}
            yield client, headers, TestingSessionLocal
    finally:
        clear_model_cache()
        app.dependency_overrides.clear()
        test_engine.dispose()


def _valid_applicant_payload() -> dict:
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


# --- Actual ML Integration Tests ---


def test_actual_ml_model_predict_endpoint_and_persistence(prediction_client) -> None:
    client, headers, SessionLocal = prediction_client

    resp = client.post("/predict", json=_valid_applicant_payload(), headers=headers)
    assert resp.status_code == 200
    body = resp.json()

    assert body["prediction"] in {"Approved", "Rejected"}
    assert body["loan_status"] in {"Y", "N"}
    assert isinstance(body["approved"], bool)
    assert isinstance(body["prediction_id"], int)
    assert 0.0 <= body["approval_probability"] <= 1.0
    assert body["message"]

    # Verify DB persistence under authenticated user
    with SessionLocal() as db:
        saved = db.query(PredictionRecord).filter(PredictionRecord.id == body["prediction_id"]).first()
        assert saved is not None
        assert saved.prediction == body["prediction"]
        assert saved.approval_probability == pytest.approx(body["approval_probability"])
        assert saved.applicant_input["Property_Area"] == "Semiurban"
        assert "Loan_ID" not in saved.applicant_input


def test_predict_requires_authentication(prediction_client) -> None:
    client, _, _ = prediction_client
    resp = client.post("/predict", json=_valid_applicant_payload())
    assert resp.status_code == 401


def test_predict_validation_rejects_invalid_inputs_and_loan_id(prediction_client) -> None:
    client, headers, _ = prediction_client

    bad_income = _valid_applicant_payload()
    bad_income["ApplicantIncome"] = -500.0
    assert client.post("/predict", json=bad_income, headers=headers).status_code == 422

    bad_area = _valid_applicant_payload()
    bad_area["Property_Area"] = "Suburban"
    assert client.post("/predict", json=bad_area, headers=headers).status_code == 422

    bad_credit = _valid_applicant_payload()
    bad_credit["Credit_History"] = 2.0
    assert client.post("/predict", json=bad_credit, headers=headers).status_code == 422

    with_loan_id = _valid_applicant_payload()
    with_loan_id["Loan_ID"] = "LP001002"
    assert client.post("/predict", json=with_loan_id, headers=headers).status_code == 422


# --- Mocked / Isolated Edge-Case Tests ---


def test_predict_returns_503_when_model_artifact_missing_mocked(
    prediction_client,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, headers, SessionLocal = prediction_client
    missing_path = tmp_path / "nonexistent_model.joblib"

    clear_model_cache()
    monkeypatch.setattr(
        "backend.services.prediction.load_model_artifact",
        lambda model_path=None: _raise_missing(missing_path),
    )

    resp = client.post("/predict", json=_valid_applicant_payload(), headers=headers)
    assert resp.status_code == 503
    assert "not found" in resp.json()["detail"].lower()

    with SessionLocal() as db:
        assert db.query(PredictionRecord).count() == 0


def _raise_missing(path: Path):
    return load_model_artifact(model_path=path)


def test_predict_handles_model_without_predict_proba_mocked(
    prediction_client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, headers, SessionLocal = prediction_client

    class _NoProbaModel:
        def predict(self, df):
            return np.array([1] * len(df))

    monkeypatch.setattr(
        "backend.services.prediction.load_model_artifact",
        lambda model_path=None: _NoProbaModel(),
    )

    resp = client.post("/predict", json=_valid_applicant_payload(), headers=headers)
    assert resp.status_code == 200
    body = resp.json()
    assert body["prediction"] == "Approved"
    assert body["approval_probability"] is None

    with SessionLocal() as db:
        saved = db.query(PredictionRecord).filter(PredictionRecord.id == body["prediction_id"]).first()
        assert saved is not None
        assert saved.approval_probability is None
