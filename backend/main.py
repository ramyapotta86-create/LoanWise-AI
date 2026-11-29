"""FastAPI backend entry point for LoanWise-AI."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from backend.auth import create_access_token, get_current_user, hash_password, verify_password
from backend.config import get_settings
from backend.database import get_db, init_db
from backend.models import PredictionRecord, User
from backend.schemas import (
    ErrorResponse,
    ExplainRequest,
    ExplainResponse,
    HistoryDetailResponse,
    HistoryItem,
    HistoryListResponse,
    LoanApplicationRequest,
    ModelInfoResponse,
    PredictionResponse,
    SignupResponse,
    TokenResponse,
    UserLoginRequest,
    UserResponse,
    UserSignupRequest,
)
from backend.services.explanation import (
    ExplanationArtifactError,
    UnsupportedExplainerError,
    explain_prediction,
)
from backend.services.prediction import (
    ModelUnavailableError,
    get_model_info,
    predict_loan_eligibility,
)

settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite tables on application startup."""
    init_db()
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Explainable AI-Powered Loan Eligibility and Risk Assessment System API.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, _exc: Exception) -> JSONResponse:
    """Return consistent JSON 500 error without leaking internal details or stack traces."""
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An unexpected internal server error occurred."},
    )


@app.get("/health", tags=["Health"], summary="Service health check")
def health_check() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}


@app.post(
    "/auth/signup",
    response_model=SignupResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Authentication"],
    summary="Register a new user",
    responses={
        400: {"model": ErrorResponse, "description": "Email is already registered"},
        422: {"description": "Request validation failure"},
    },
)
def signup(payload: UserSignupRequest, db: Session = Depends(get_db)) -> SignupResponse:
    """Create a new user account with an Argon2-hashed password."""
    existing_user = db.query(User).filter(User.email == payload.email).first()
    if existing_user is not None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email is already registered.",
        )

    new_user = User(
        name=payload.name,
        email=payload.email,
        hashed_password=hash_password(payload.password),
    )
    db.add(new_user)
    db.commit()
    db.refresh(new_user)

    return SignupResponse(
        message="User registered successfully.",
        user=UserResponse.model_validate(new_user),
    )


@app.post(
    "/auth/login",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    tags=["Authentication"],
    summary="Authenticate user and issue JWT access token",
    responses={
        401: {"model": ErrorResponse, "description": "Invalid email or password"},
        422: {"description": "Request validation failure"},
    },
)
def login(payload: UserLoginRequest, db: Session = Depends(get_db)) -> TokenResponse:
    """Verify user credentials and return a signed Bearer JWT token."""
    user = db.query(User).filter(User.email == payload.email).first()
    if user is None or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token = create_access_token(subject=user.id)
    return TokenResponse(
        access_token=access_token,
        token_type="bearer",
        expires_in_minutes=settings.access_token_expire_minutes,
    )


@app.get(
    "/auth/me",
    response_model=UserResponse,
    status_code=status.HTTP_200_OK,
    tags=["Authentication"],
    summary="Get currently authenticated user",
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required or invalid/expired token"},
    },
)
def read_current_user(current_user: User = Depends(get_current_user)) -> UserResponse:
    """Return safe profile information for the currently authenticated user."""
    return UserResponse.model_validate(current_user)


@app.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    tags=["Prediction"],
    summary="Predict loan eligibility and persist record",
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required or invalid token"},
        422: {"description": "Request validation failure"},
        503: {"model": ErrorResponse, "description": "ML model unavailable"},
    },
)
def predict(
    payload: LoanApplicationRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> PredictionResponse:
    """Validate applicant inputs, run the trained ML model, and persist the prediction."""
    applicant_data = payload.model_dump()
    try:
        result = predict_loan_eligibility(applicant_data)
    except ModelUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    record = PredictionRecord(
        user_id=current_user.id,
        applicant_input=applicant_data,
        prediction=result["prediction"],
        approval_probability=result["approval_probability"],
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    return PredictionResponse(
        prediction_id=record.id,
        prediction=result["prediction"],
        loan_status=result["loan_status"],
        approved=result["approved"],
        approval_probability=result["approval_probability"],
        message=result["message"],
    )


@app.post(
    "/explain",
    response_model=ExplainResponse,
    status_code=status.HTTP_200_OK,
    tags=["Explainability"],
    summary="Generate SHAP feature explanation for a loan prediction",
    responses={
        400: {"model": ErrorResponse, "description": "Unsupported model type for SHAP explanation"},
        401: {"model": ErrorResponse, "description": "Authentication required or invalid token"},
        403: {"model": ErrorResponse, "description": "Forbidden: prediction belongs to another user"},
        404: {"model": ErrorResponse, "description": "Prediction record not found"},
        422: {"description": "Request validation failure"},
        503: {"model": ErrorResponse, "description": "Model or explanation artifacts unavailable"},
    },
)
def explain(
    payload: ExplainRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ExplainResponse:
    """Explain an individual prediction via SHAP using either prediction_id or applicant_input."""
    resolved_prediction_id = None
    if payload.prediction_id is not None:
        record = (
            db.query(PredictionRecord)
            .filter(PredictionRecord.id == payload.prediction_id)
            .first()
        )
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Prediction record not found.",
            )
        if record.user_id != current_user.id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Not authorized to access this prediction record.",
            )
        applicant_data = record.applicant_input
        resolved_prediction_id = record.id
    else:
        assert payload.applicant_input is not None
        applicant_data = payload.applicant_input.model_dump()

    try:
        result = explain_prediction(applicant_data)
    except (ModelUnavailableError, ExplanationArtifactError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except UnsupportedExplainerError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return ExplainResponse(prediction_id=resolved_prediction_id, **result)


@app.get(
    "/history",
    response_model=HistoryListResponse,
    status_code=status.HTTP_200_OK,
    tags=["History"],
    summary="List authenticated user's prediction history",
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required or invalid token"},
        422: {"description": "Invalid pagination parameters"},
    },
)
def list_history(
    limit: int = Query(default=20, ge=1, le=100, description="Maximum number of records to return"),
    offset: int = Query(default=0, ge=0, description="Number of newest records to skip"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> HistoryListResponse:
    """Return paginated prediction history sorted newest first for the authenticated user."""
    base_query = db.query(PredictionRecord).filter(PredictionRecord.user_id == current_user.id)
    total = base_query.count()
    records = (
        base_query.order_by(PredictionRecord.created_at.desc(), PredictionRecord.id.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )

    items = [
        HistoryItem(
            prediction_id=rec.id,
            prediction=rec.prediction,
            approval_probability=rec.approval_probability,
            created_at=rec.created_at,
        )
        for rec in records
    ]
    return HistoryListResponse(total=total, limit=limit, offset=offset, items=items)


@app.get(
    "/history/{prediction_id}",
    response_model=HistoryDetailResponse,
    status_code=status.HTTP_200_OK,
    tags=["History"],
    summary="Get details for a single prediction record",
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required or invalid token"},
        403: {"model": ErrorResponse, "description": "Forbidden: prediction belongs to another user"},
        404: {"model": ErrorResponse, "description": "Prediction record not found"},
        422: {"description": "Invalid prediction_id parameter"},
    },
)
def get_history_detail(
    prediction_id: int = Path(..., gt=0, description="ID of the prediction record"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> HistoryDetailResponse:
    """Retrieve a specific prediction record owned by the authenticated user."""
    record = db.query(PredictionRecord).filter(PredictionRecord.id == prediction_id).first()
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Prediction record not found.",
        )
    if record.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to access this prediction record.",
        )

    return HistoryDetailResponse(
        prediction_id=record.id,
        prediction=record.prediction,
        approval_probability=record.approval_probability,
        applicant_input=record.applicant_input,
        created_at=record.created_at,
    )


@app.get(
    "/model-info",
    response_model=ModelInfoResponse,
    status_code=status.HTTP_200_OK,
    tags=["Model Information"],
    summary="Retrieve loaded ML model metadata and evaluation metrics",
    responses={
        503: {"model": ErrorResponse, "description": "ML model unavailable"},
    },
)
def model_info() -> ModelInfoResponse:
    """Return metadata, dataset info, and actual saved metrics for the loaded ML model."""
    try:
        info = get_model_info()
    except ModelUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    return ModelInfoResponse(**info)
