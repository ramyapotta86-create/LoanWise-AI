"""Environment-based configuration management for the LoanWise-AI backend."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


class Settings:
    """Application settings loaded from environment variables with safe local defaults."""

    def __init__(self) -> None:
        self.app_name: str = os.getenv("APP_NAME", "LoanWise-AI API")
        self.app_version: str = os.getenv("APP_VERSION", "0.1.0")
        self.environment: str = os.getenv("ENVIRONMENT", "development")

        self.database_url: str = os.getenv(
            "DATABASE_URL",
            f"sqlite:///{(PROJECT_ROOT / 'loanwise.db').as_posix()}",
        )

        self.jwt_secret_key: str = os.getenv("JWT_SECRET_KEY", "dev-insecure-change-me-in-env")
        self.jwt_algorithm: str = os.getenv("JWT_ALGORITHM", "HS256")
        self.access_token_expire_minutes: int = int(
            os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "60")
        )

        raw_origins = os.getenv(
            "CORS_ORIGINS",
            "http://localhost:8501,http://127.0.0.1:8501",
        )
        self.cors_origins: list[str] = [
            origin.strip() for origin in raw_origins.split(",") if origin.strip()
        ]

        self.model_path: Path = Path(
            os.getenv(
                "MODEL_PATH",
                str(PROJECT_ROOT / "ml" / "model" / "dataset_1_best_model.joblib"),
            )
        )
        self.model_metadata_path: Path = Path(
            os.getenv(
                "MODEL_METADATA_PATH",
                str(PROJECT_ROOT / "ml" / "model" / "dataset_1_metadata.json"),
            )
        )
        self.evaluation_report_path: Path = Path(
            os.getenv(
                "EVALUATION_REPORT_PATH",
                str(PROJECT_ROOT / "ml" / "model" / "dataset_1_evaluation_report.json"),
            )
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
