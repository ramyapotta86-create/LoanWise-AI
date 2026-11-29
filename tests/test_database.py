"""Database initialization, schema, and persistence tests for LoanWise-AI."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from backend.database import Base, create_db_engine, init_db
from backend.models import PredictionRecord, User


def test_init_db_creates_users_and_prediction_records_tables(tmp_path: Path) -> None:
    db_file = tmp_path / "test_init.db"
    test_engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")

    init_db(bind_engine=test_engine)

    inspector = inspect(test_engine)
    tables = set(inspector.get_table_names())
    assert {"users", "prediction_records"}.issubset(tables)

    user_cols = {col["name"] for col in inspector.get_columns("users")}
    assert user_cols == {"id", "name", "email", "hashed_password", "created_at"}

    pred_cols = {col["name"] for col in inspector.get_columns("prediction_records")}
    assert pred_cols == {
        "id",
        "user_id",
        "applicant_input",
        "prediction",
        "approval_probability",
        "created_at",
    }

    fks = inspector.get_foreign_keys("prediction_records")
    assert any(fk["referred_table"] == "users" and fk["referred_columns"] == ["id"] for fk in fks)
    test_engine.dispose()


def test_user_unique_email_and_prediction_persistence_relationship(tmp_path: Path) -> None:
    db_file = tmp_path / "test_records.db"
    test_engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    Base.metadata.create_all(bind=test_engine)
    SessionTesting = sessionmaker(autocommit=False, autoflush=False, bind=test_engine, future=True)

    with SessionTesting() as session:
        user = User(
            name="Test Applicant",
            email="applicant@example.com",
            hashed_password="$argon2id$hashed_placeholder",
        )
        session.add(user)
        session.commit()
        session.refresh(user)

        record = PredictionRecord(
            user_id=user.id,
            applicant_input={"ApplicantIncome": 5000, "Credit_History": 1.0},
            prediction="Approved",
            approval_probability=0.84,
        )
        session.add(record)
        session.commit()
        session.refresh(record)

        assert record.user.id == user.id
        assert len(user.predictions) == 1
        assert user.predictions[0].prediction == "Approved"
        assert user.predictions[0].approval_probability == pytest.approx(0.84)

    # Verify duplicate email raises IntegrityError
    with SessionTesting() as session:
        dup_user = User(
            name="Duplicate",
            email="applicant@example.com",
            hashed_password="$argon2id$another_hash",
        )
        session.add(dup_user)
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()

    test_engine.dispose()
