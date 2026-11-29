"""Tests for /history and /history/{prediction_id} endpoints and cross-user isolation."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from backend.database import Base, create_db_engine, get_db
from backend.main import app
from backend.services.prediction import clear_model_cache


@pytest.fixture()
def history_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide an isolated TestClient with two authenticated users and temp SQLite DB."""
    db_file = tmp_path / "test_history.db"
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
                json={"name": "Owner User", "email": "owner@example.com", "password": "StrongPass123!"},
            )
            owner_token = client.post(
                "/auth/login",
                json={"email": "owner@example.com", "password": "StrongPass123!"},
            ).json()["access_token"]

            client.post(
                "/auth/signup",
                json={"name": "Other User", "email": "other@example.com", "password": "StrongPass123!"},
            )
            other_token = client.post(
                "/auth/login",
                json={"email": "other@example.com", "password": "StrongPass123!"},
            ).json()["access_token"]

            yield (
                client,
                {"Authorization": f"Bearer {owner_token}"},
                {"Authorization": f"Bearer {other_token}"},
            )
    finally:
        clear_model_cache()
        app.dependency_overrides.clear()
        test_engine.dispose()


def _applicant(income: float) -> dict:
    return {
        "Gender": "Male",
        "Married": "Yes",
        "Dependents": "0",
        "Education": "Graduate",
        "Self_Employed": "No",
        "ApplicantIncome": income,
        "CoapplicantIncome": 0.0,
        "LoanAmount": 120.0,
        "Loan_Amount_Term": 360.0,
        "Credit_History": 1.0,
        "Property_Area": "Urban",
    }


def test_history_pagination_newest_first_and_user_isolation(history_client) -> None:
    client, owner_headers, other_headers = history_client

    # Create 3 predictions for owner and 1 for other user
    owner_ids = []
    for inc in [3000.0, 5000.0, 7000.0]:
        r = client.post("/predict", json=_applicant(inc), headers=owner_headers)
        assert r.status_code == 200
        owner_ids.append(r.json()["prediction_id"])

    other_r = client.post("/predict", json=_applicant(9000.0), headers=other_headers)
    assert other_r.status_code == 200
    other_id = other_r.json()["prediction_id"]

    # Page 1 (limit=2, offset=0) -> newest 2 of owner's 3 records
    page1 = client.get("/history?limit=2&offset=0", headers=owner_headers)
    assert page1.status_code == 200
    p1_data = page1.json()
    assert p1_data["total"] == 3
    assert p1_data["limit"] == 2
    assert p1_data["offset"] == 0
    assert [item["prediction_id"] for item in p1_data["items"]] == [owner_ids[2], owner_ids[1]]
    assert all(item["prediction_id"] != other_id for item in p1_data["items"])
    assert "created_at" in p1_data["items"][0]

    # Page 2 (limit=2, offset=2) -> oldest 1 of owner's records
    page2 = client.get("/history?limit=2&offset=2", headers=owner_headers)
    assert page2.status_code == 200
    p2_data = page2.json()
    assert p2_data["total"] == 3
    assert [item["prediction_id"] for item in p2_data["items"]] == [owner_ids[0]]

    # Other user sees only their own 1 record
    other_hist = client.get("/history", headers=other_headers)
    assert other_hist.status_code == 200
    assert other_hist.json()["total"] == 1
    assert [item["prediction_id"] for item in other_hist.json()["items"]] == [other_id]


def test_history_detail_ownership_and_errors(history_client) -> None:
    client, owner_headers, other_headers = history_client

    pred_resp = client.post("/predict", json=_applicant(6200.0), headers=owner_headers)
    pred_id = pred_resp.json()["prediction_id"]

    # Owner retrieves full details
    detail = client.get(f"/history/{pred_id}", headers=owner_headers)
    assert detail.status_code == 200
    body = detail.json()
    assert body["prediction_id"] == pred_id
    assert body["applicant_input"]["ApplicantIncome"] == 6200.0
    assert body["prediction"] in {"Approved", "Rejected"}

    # Cross-user access -> 403 Forbidden
    forbidden = client.get(f"/history/{pred_id}", headers=other_headers)
    assert forbidden.status_code == 403

    # Nonexistent ID -> 404 Not Found
    missing = client.get("/history/999999", headers=owner_headers)
    assert missing.status_code == 404

    # Unauthenticated -> 401 Unauthorized
    assert client.get("/history").status_code == 401
    assert client.get(f"/history/{pred_id}").status_code == 401
