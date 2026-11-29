"""Reusable data loading, validation, and preprocessing pipelines for LoanWise-AI."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_1_DIR = PROJECT_ROOT / "data" / "raw" / "dataset_1"
DATASET_1_TRAIN_PATH = DATASET_1_DIR / "train_u6lujuX_CVtuZ9i.csv"
DATASET_1_TEST_PATH = DATASET_1_DIR / "test_Y3wMUE5_7gLdaTN.csv"

IDENTIFIER_COLUMN = "Loan_ID"
TARGET_COLUMN = "Loan_Status"
TARGET_MAPPING = {"N": 0, "Y": 1}
INVERSE_TARGET_MAPPING = {0: "N", 1: "Y"}

CATEGORICAL_FEATURES = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area",
]
NUMERIC_CONTINUOUS_FEATURES = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
]
BINARY_NUMERIC_FEATURES = ["Credit_History"]
NUMERIC_FEATURES = NUMERIC_CONTINUOUS_FEATURES + BINARY_NUMERIC_FEATURES
EXPECTED_FEATURES = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
    "Property_Area",
]

SENSITIVE_AND_PROXY_FEATURES = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area",
]


def load_dataset_1_train(path: Optional[Path | str] = None) -> pd.DataFrame:
    """Load the Dataset 1 training CSV without modifying raw files."""
    csv_path = Path(path) if path is not None else DATASET_1_TRAIN_PATH
    if not csv_path.exists():
        raise FileNotFoundError(f"Training dataset not found: {csv_path}")
    df = pd.read_csv(csv_path)
    validate_dataset_1_features(df, require_target=True)
    return df


def load_dataset_1_test(path: Optional[Path | str] = None) -> pd.DataFrame:
    """Load the Dataset 1 test CSV (for schema validation/inference only, never training)."""
    csv_path = Path(path) if path is not None else DATASET_1_TEST_PATH
    if not csv_path.exists():
        raise FileNotFoundError(f"Test dataset not found: {csv_path}")
    df = pd.read_csv(csv_path)
    validate_dataset_1_features(df, require_target=False)
    if TARGET_COLUMN in df.columns:
        raise ValueError(f"Test dataset unexpectedly contains target column '{TARGET_COLUMN}'.")
    return df


def validate_dataset_1_features(df: pd.DataFrame, require_target: bool = False) -> None:
    """Validate that required Dataset 1 feature columns (and target if requested) are present."""
    required = list(EXPECTED_FEATURES)
    if require_target:
        required.append(TARGET_COLUMN)
    missing_cols = [col for col in required if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required Dataset 1 columns: {missing_cols}")


def prepare_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean feature DataFrame excluding identifier and target columns."""
    validate_dataset_1_features(df, require_target=False)
    features = df[EXPECTED_FEATURES].copy()

    for col in CATEGORICAL_FEATURES:
        # Preserve missing values as np.nan while normalizing non-null values to stripped strings.
        features[col] = features[col].where(
            features[col].isna(),
            features[col].astype(str).str.strip(),
        )
    for col in NUMERIC_FEATURES:
        features[col] = pd.to_numeric(features[col], errors="coerce")

    return features


def split_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate Dataset 1 features (excluding Loan_ID) and binary-encoded Loan_Status target."""
    validate_dataset_1_features(df, require_target=True)
    X = prepare_feature_frame(df)
    raw_target = df[TARGET_COLUMN].astype(str).str.strip()
    unknown_labels = sorted(set(raw_target.unique()) - set(TARGET_MAPPING.keys()))
    if unknown_labels:
        raise ValueError(f"Unexpected target values in '{TARGET_COLUMN}': {unknown_labels}")
    y = raw_target.map(TARGET_MAPPING).astype(int)
    return X, y


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add deterministic, row-wise financial ratio and log-income features after imputation."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "DomainFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        if not self.enabled:
            return df
        total_income = df["ApplicantIncome"].clip(lower=0.0) + df["CoapplicantIncome"].clip(lower=0.0)
        loan_amount = df["LoanAmount"].clip(lower=0.0)
        loan_term = df["Loan_Amount_Term"].replace(0, np.nan).fillna(360.0).clip(lower=1.0)
        df["TotalIncome"] = total_income
        df["Log_TotalIncome"] = np.log1p(total_income)
        df["Log_LoanAmount"] = np.log1p(loan_amount)
        df["Loan_to_Income_Ratio"] = (loan_amount * 1000.0) / (total_income * 12.0 + 1.0)
        df["Estimated_EMI"] = (loan_amount * 1000.0) / loan_term
        return df


def build_preprocessor(
    scale_numeric: bool = True,
    add_domain_features: bool = False,
) -> Pipeline:
    """Build a leakage-free Scikit-learn preprocessing pipeline for Dataset 1.

    Parameters
    ----------
    scale_numeric:
        Whether to standardize numeric features with ``StandardScaler``.
    add_domain_features:
        Whether to append deterministic financial features after median imputation.
    """
    if add_domain_features:
        # Impute base columns first so derived ratios/logs never propagate NaNs.
        base_imputer = ColumnTransformer(
            transformers=[
                ("num_cont", SimpleImputer(strategy="median"), NUMERIC_CONTINUOUS_FEATURES),
                ("num_bin", SimpleImputer(strategy="most_frequent"), BINARY_NUMERIC_FEATURES),
                ("cat", SimpleImputer(strategy="most_frequent"), CATEGORICAL_FEATURES),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        )
        base_imputer.set_output(transform="pandas")

        engineered_numeric = NUMERIC_CONTINUOUS_FEATURES + [
            "TotalIncome",
            "Log_TotalIncome",
            "Log_LoanAmount",
            "Loan_to_Income_Ratio",
            "Estimated_EMI",
        ]
        num_steps: list[tuple[str, object]] = []
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        num_transformer = Pipeline(num_steps) if num_steps else "passthrough"

        encoder = ColumnTransformer(
            transformers=[
                ("num_cont", num_transformer, engineered_numeric),
                ("num_bin", "passthrough", BINARY_NUMERIC_FEATURES),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    CATEGORICAL_FEATURES,
                ),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        )
        encoder.set_output(transform="pandas")

        return Pipeline(
            steps=[
                ("impute", base_imputer),
                ("engineer", DomainFeatureEngineer(enabled=True)),
                ("encode", encoder),
            ]
        )

    num_cont_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_cont_steps.append(("scaler", StandardScaler()))

    num_bin_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="most_frequent"))]

    cat_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num_cont", Pipeline(num_cont_steps), NUMERIC_CONTINUOUS_FEATURES),
            ("num_bin", Pipeline(num_bin_steps), BINARY_NUMERIC_FEATURES),
            ("cat", Pipeline(cat_steps), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return Pipeline(steps=[("preprocessor", preprocessor)])


def get_feature_names(fitted_preprocessor: Pipeline) -> list[str]:
    """Extract clean output feature names from a fitted preprocessing pipeline."""
    last_step = fitted_preprocessor[-1]
    if hasattr(last_step, "get_feature_names_out"):
        return [str(name) for name in last_step.get_feature_names_out()]
    raise AttributeError("Fitted preprocessor does not expose get_feature_names_out().")


def build_single_applicant_frame(records: Iterable[dict]) -> pd.DataFrame:
    """Create a validated feature DataFrame from applicant dictionaries."""
    df = pd.DataFrame(list(records))
    for col in EXPECTED_FEATURES:
        if col not in df.columns:
            df[col] = np.nan
    return prepare_feature_frame(df)
