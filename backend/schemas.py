"""Pydantic request and response schemas for LoanWise-AI."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator, model_validator


class UserSignupRequest(BaseModel):
    """Schema for new user registration."""

    name: str = Field(..., min_length=2, max_length=120, examples=["Ava Patel"])
    email: EmailStr = Field(..., examples=["ava@example.com"])
    password: str = Field(..., min_length=8, max_length=128, examples=["StrongPass123!"])

    @field_validator("name")
    @classmethod
    def validate_non_blank_name(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Name must contain at least 2 non-whitespace characters.")
        return cleaned

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: EmailStr) -> str:
        return str(value).strip().lower()

    @field_validator("password")
    @classmethod
    def validate_password_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Password cannot be blank whitespace.")
        return value


class UserLoginRequest(BaseModel):
    """Schema for user login."""

    email: EmailStr = Field(..., examples=["ava@example.com"])
    password: str = Field(..., min_length=1, max_length=128, examples=["StrongPass123!"])

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: EmailStr) -> str:
        return str(value).strip().lower()


class UserResponse(BaseModel):
    """Safe public user profile schema (excludes password hash)."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    email: EmailStr
    created_at: datetime


class SignupResponse(BaseModel):
    """Response returned upon successful user registration."""

    message: str
    user: UserResponse


class TokenResponse(BaseModel):
    """JWT access token response returned upon successful login."""

    access_token: str
    token_type: str = "bearer"
    expires_in_minutes: int


class ErrorResponse(BaseModel):
    """Standard JSON error payload."""

    detail: str


class LoanApplicationRequest(BaseModel):
    """Schema aligned strictly with Dataset 1 (11 applicant features, excluding Loan_ID)."""

    model_config = ConfigDict(extra="forbid")

    Gender: Optional[Literal["Male", "Female"]] = Field(default=None, examples=["Male"])
    Married: Optional[Literal["Yes", "No"]] = Field(default=None, examples=["Yes"])
    Dependents: Optional[Literal["0", "1", "2", "3+"]] = Field(default=None, examples=["1"])
    Education: Literal["Graduate", "Not Graduate"] = Field(..., examples=["Graduate"])
    Self_Employed: Optional[Literal["Yes", "No"]] = Field(default=None, examples=["No"])
    ApplicantIncome: float = Field(..., ge=0, examples=[5500.0])
    CoapplicantIncome: float = Field(..., ge=0, examples=[1800.0])
    LoanAmount: Optional[float] = Field(default=None, gt=0, examples=[140.0])
    Loan_Amount_Term: Optional[float] = Field(default=None, gt=0, examples=[360.0])
    Credit_History: Optional[float] = Field(default=None, examples=[1.0])
    Property_Area: Literal["Urban", "Semiurban", "Rural"] = Field(..., examples=["Semiurban"])

    @field_validator("Credit_History")
    @classmethod
    def validate_credit_history(cls, value: Optional[float]) -> Optional[float]:
        if value is not None and value not in (0.0, 1.0):
            raise ValueError("Credit_History must be 0.0, 1.0, or null.")
        return value


class PredictionResponse(BaseModel):
    """Loan eligibility prediction response schema."""

    prediction_id: int
    prediction: Literal["Approved", "Rejected"]
    loan_status: Literal["Y", "N"]
    approved: bool
    approval_probability: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    message: str


class ExplainRequest(BaseModel):
    """Request schema for SHAP explanation by prediction_id or applicant_input."""

    model_config = ConfigDict(extra="forbid")

    prediction_id: Optional[int] = Field(default=None, gt=0)
    applicant_input: Optional[LoanApplicationRequest] = None

    @model_validator(mode="after")
    def validate_exactly_one_source(self) -> "ExplainRequest":
        has_id = self.prediction_id is not None
        has_input = self.applicant_input is not None
        if has_id == has_input:
            raise ValueError("Provide exactly one of 'prediction_id' or 'applicant_input'.")
        return self


class FeatureContribution(BaseModel):
    """Single feature SHAP attribution entry."""

    feature: str
    transformed_value: float
    shap_value: float
    direction: Literal["positive", "negative"]


class ExplainResponse(BaseModel):
    """Structured SHAP explanation response for a loan prediction."""

    prediction_id: Optional[int] = None
    explainer_type: str
    prediction: Literal["Approved", "Rejected"]
    loan_status: Literal["Y", "N"]
    approved: bool
    approval_probability: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    base_value: float
    positive_contributions: list[FeatureContribution]
    negative_contributions: list[FeatureContribution]
    all_contributions: list[FeatureContribution]
    summary: str
    disclaimer: str


class HistoryItem(BaseModel):
    """Summary entry for a user's stored prediction record."""

    prediction_id: int
    prediction: Literal["Approved", "Rejected"]
    approval_probability: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    created_at: datetime


class HistoryListResponse(BaseModel):
    """Paginated list of prediction history records for the authenticated user."""

    total: int
    limit: int
    offset: int
    items: list[HistoryItem]


class HistoryDetailResponse(HistoryItem):
    """Detailed view of a single stored prediction record including applicant inputs."""

    applicant_input: dict[str, Any]


class ModelInfoResponse(BaseModel):
    """Metadata and evaluation summary for the currently loaded ML model."""

    model_loaded: bool
    model_name: str
    algorithm: str
    supports_probability: bool
    dataset_id: Optional[str] = None
    dataset_version: Optional[str] = None
    required_input_features: list[str]
    excluded_identifier: str
    target_column: str
    target_mapping: dict[str, int]
    validation_metrics: Optional[dict[str, Optional[float]]] = None
    cv_metrics: Optional[dict[str, Optional[float]]] = None
    top_shap_features: Optional[list[str]] = None
    selection_rationale: Optional[str] = None
    generated_at_utc: Optional[str] = None
