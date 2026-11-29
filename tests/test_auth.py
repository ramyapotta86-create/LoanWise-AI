"""Authentication tests for /auth/signup, /auth/login, /auth/me, Argon2, and JWT."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from backend.auth import create_access_token, decode_access_token, hash_password, verify_password
from backend.database import Base, create_db_engine, get_db
from backend.main import app
from backend.models import User


@pytest.fixture()
def auth_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide an isolated TestClient backed by a temporary SQLite database."""
    db_file = tmp_path / "test_auth.db"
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
    try:
        with TestClient(app) as client:
            yield client, TestingSessionLocal
    finally:
        app.dependency_overrides.clear()
        test_engine.dispose()


def test_argon2_password_hashing_and_verification() -> None:
    hashed = hash_password("MySecurePass123!")
    assert hashed.startswith("$argon2")
    assert hashed != "MySecurePass123!"
    assert verify_password("MySecurePass123!", hashed) is True
    assert verify_password("WrongPassword", hashed) is False


def test_signup_success_and_duplicate_email_rejected(auth_client) -> None:
    client, SessionLocal = auth_client

    resp = client.post(
        "/auth/signup",
        json={"name": "  Ava Patel  ", "email": "Ava@Example.com", "password": "StrongPass123!"},
    )
    assert resp.status_code == 201
    body = resp.json()
    assert body["message"] == "User registered successfully."
    assert body["user"]["name"] == "Ava Patel"
    assert body["user"]["email"] == "ava@example.com"
    assert "hashed_password" not in body["user"]
    assert "password" not in body["user"]

    # Confirm Argon2 hash stored in SQLite (never plain text)
    with SessionLocal() as db:
        user = db.query(User).filter(User.email == "ava@example.com").first()
        assert user is not None
        assert user.hashed_password.startswith("$argon2")
        assert user.hashed_password != "StrongPass123!"

    # Duplicate email (even with different casing) must return 400
    dup_resp = client.post(
        "/auth/signup",
        json={"name": "Ava Two", "email": "ava@example.com", "password": "AnotherPass123!"},
    )
    assert dup_resp.status_code == 400
    assert dup_resp.json()["detail"] == "Email is already registered."


def test_signup_validation_failures(auth_client) -> None:
    client, _ = auth_client

    bad_email = client.post(
        "/auth/signup",
        json={"name": "Ava", "email": "not-an-email", "password": "StrongPass123!"},
    )
    assert bad_email.status_code == 422

    short_pw = client.post(
        "/auth/signup",
        json={"name": "Ava", "email": "ava2@example.com", "password": "short"},
    )
    assert short_pw.status_code == 422


def test_login_success_and_invalid_credentials(auth_client) -> None:
    client, _ = auth_client
    client.post(
        "/auth/signup",
        json={"name": "Rohan", "email": "rohan@example.com", "password": "StrongPass123!"},
    )

    login_resp = client.post(
        "/auth/login",
        json={"email": "ROHAN@example.com", "password": "StrongPass123!"},
    )
    assert login_resp.status_code == 200
    token_data = login_resp.json()
    assert token_data["token_type"] == "bearer"
    assert isinstance(token_data["access_token"], str) and len(token_data["access_token"]) > 20
    payload = decode_access_token(token_data["access_token"])
    assert "sub" in payload and "exp" in payload

    wrong_pw = client.post(
        "/auth/login",
        json={"email": "rohan@example.com", "password": "WrongPassword!"},
    )
    assert wrong_pw.status_code == 401

    unknown_user = client.post(
        "/auth/login",
        json={"email": "nobody@example.com", "password": "StrongPass123!"},
    )
    assert unknown_user.status_code == 401


def test_protected_me_endpoint_valid_invalid_and_expired_jwt(auth_client) -> None:
    client, _ = auth_client
    signup_resp = client.post(
        "/auth/signup",
        json={"name": "Meera", "email": "meera@example.com", "password": "StrongPass123!"},
    )
    user_id = signup_resp.json()["user"]["id"]

    login_resp = client.post(
        "/auth/login",
        json={"email": "meera@example.com", "password": "StrongPass123!"},
    )
    token = login_resp.json()["access_token"]

    # Valid JWT succeeds
    me_resp = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me_resp.status_code == 200
    me_data = me_resp.json()
    assert me_data["id"] == user_id
    assert me_data["email"] == "meera@example.com"
    assert me_data["name"] == "Meera"
    assert "hashed_password" not in me_data

    # Missing token -> 401
    no_auth = client.get("/auth/me")
    assert no_auth.status_code == 401

    # Invalid JWT -> 401
    bad_auth = client.get("/auth/me", headers={"Authorization": "Bearer invalid.jwt.token"})
    assert bad_auth.status_code == 401

    # Expired JWT -> 401
    expired_token = create_access_token(subject=user_id, expires_delta=timedelta(minutes=-5))
    exp_auth = client.get("/auth/me", headers={"Authorization": f"Bearer {expired_token}"})
    assert exp_auth.status_code == 401
