"""End-to-end backend tests covering Swagger docs, persistence across restarts, and 500 safety."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from backend.database import Base, create_db_engine, get_db
from backend.main import app
from backend.services.prediction import clear_model_cache


def test_swagger_docs_and_openapi_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("backend.main.init_db", lambda: None)
    with TestClient(app) as client:
        docs_resp = client.get("/docs")
        assert docs_resp.status_code == 200
        assert "Swagger UI" in docs_resp.text or "swagger-ui" in docs_resp.text

        openapi_resp = client.get("/openapi.json")
        assert openapi_resp.status_code == 200
        schema = openapi_resp.json()

        expected_paths = {
            "/health",
            "/auth/signup",
            "/auth/login",
            "/auth/me",
            "/predict",
            "/explain",
            "/history",
            "/history/{prediction_id}",
            "/model-info",
        }
        assert expected_paths.issubset(set(schema["paths"].keys()))
        # Bearer security scheme is exposed for protected endpoints
        security_schemes = schema.get("components", {}).get("securitySchemes", {})
        assert "HTTPBearer" in security_schemes


def test_prediction_persists_across_simulated_app_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "persistent.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    # First "process": initialize DB, register, login, create prediction
    engine1 = create_db_engine(db_url)
    Base.metadata.create_all(bind=engine1)
    Session1 = sessionmaker(autocommit=False, autoflush=False, bind=engine1, future=True)

    def _get_db_1():
        db = Session1()
        try:
            yield db
        finally:
            db.close()

    monkeypatch.setattr("backend.main.init_db", lambda: None)
    app.dependency_overrides[get_db] = _get_db_1
    clear_model_cache()
    try:
        with TestClient(app) as client1:
            client1.post(
                "/auth/signup",
                json={"name": "Restart Tester", "email": "restart@example.com", "password": "StrongPass123!"},
            )
            token = client1.post(
                "/auth/login",
                json={"email": "restart@example.com", "password": "StrongPass123!"},
            ).json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}
            pred = client1.post(
                "/predict",
                json={
                    "Gender": "Female",
                    "Married": "No",
                    "Dependents": "0",
                    "Education": "Graduate",
                    "Self_Employed": "No",
                    "ApplicantIncome": 4800.0,
                    "CoapplicantIncome": 0.0,
                    "LoanAmount": 110.0,
                    "Loan_Amount_Term": 360.0,
                    "Credit_History": 1.0,
                    "Property_Area": "Urban",
                },
                headers=headers,
            )
            assert pred.status_code == 200
            saved_id = pred.json()["prediction_id"]
    finally:
        app.dependency_overrides.clear()
        engine1.dispose()

    # Second "process" on same SQLite file: verify user login + prediction history still present
    engine2 = create_db_engine(db_url)
    Session2 = sessionmaker(autocommit=False, autoflush=False, bind=engine2, future=True)

    def _get_db_2():
        db = Session2()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _get_db_2
    try:
        with TestClient(app) as client2:
            token2 = client2.post(
                "/auth/login",
                json={"email": "restart@example.com", "password": "StrongPass123!"},
            ).json()["access_token"]
            headers2 = {"Authorization": f"Bearer {token2}"}
            hist = client2.get("/history", headers=headers2)
            assert hist.status_code == 200
            assert hist.json()["total"] == 1
            assert hist.json()["items"][0]["prediction_id"] == saved_id
    finally:
        clear_model_cache()
        app.dependency_overrides.clear()
        engine2.dispose()


def test_unexpected_server_error_does_not_leak_internals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "test_500.db"
    test_engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    Base.metadata.create_all(bind=test_engine)
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=test_engine, future=True)

    def _override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    monkeypatch.setattr("backend.main.init_db", lambda: None)
    monkeypatch.setattr(
        "backend.main.get_model_info",
        lambda: (_ for _ in ()).throw(RuntimeError("SECRET_INTERNAL_TRACE")),
    )
    app.dependency_overrides[get_db] = _override_get_db
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.get("/model-info")
            assert resp.status_code == 500
            assert resp.json() == {"detail": "An unexpected internal server error occurred."}
            assert "SECRET_INTERNAL_TRACE" not in resp.text
    finally:
        app.dependency_overrides.clear()
        test_engine.dispose()
