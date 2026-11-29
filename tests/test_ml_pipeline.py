"""Automated tests for the LoanWise-AI Machine Learning pipeline (Dataset 1)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from ml.evaluate import compute_subgroup_fairness, evaluate_dataset_1_models, explain_single_prediction
from ml.preprocessing import (
    DATASET_1_TEST_PATH,
    DATASET_1_TRAIN_PATH,
    EXPECTED_FEATURES,
    IDENTIFIER_COLUMN,
    SENSITIVE_AND_PROXY_FEATURES,
    TARGET_COLUMN,
    build_preprocessor,
    build_single_applicant_frame,
    get_feature_names,
    load_dataset_1_test,
    load_dataset_1_train,
    split_features_and_target,
    validate_dataset_1_features,
)
from ml.train import MODEL_DIR, get_positive_probabilities, train_dataset_1_models


def test_dataset_loading_and_schema() -> None:
    train_df = load_dataset_1_train(DATASET_1_TRAIN_PATH)
    test_df = load_dataset_1_test(DATASET_1_TEST_PATH)

    assert train_df.shape == (614, 13)
    assert test_df.shape == (367, 12)
    assert TARGET_COLUMN in train_df.columns
    assert TARGET_COLUMN not in test_df.columns
    assert IDENTIFIER_COLUMN in train_df.columns


def test_required_feature_validation_rejects_missing_columns() -> None:
    train_df = load_dataset_1_train(DATASET_1_TRAIN_PATH)
    incomplete = train_df.drop(columns=["Credit_History"])
    with pytest.raises(ValueError, match="Missing required Dataset 1 columns"):
        validate_dataset_1_features(incomplete, require_target=True)


def test_split_and_preprocessing_excludes_identifier_and_handles_missing() -> None:
    train_df = load_dataset_1_train(DATASET_1_TRAIN_PATH)
    X, y = split_features_and_target(train_df)

    assert IDENTIFIER_COLUMN not in X.columns
    assert TARGET_COLUMN not in X.columns
    assert list(X.columns) == EXPECTED_FEATURES
    assert set(y.unique()) == {0, 1}

    preprocessor = build_preprocessor(scale_numeric=True, add_domain_features=False)
    X_tx = preprocessor.fit_transform(X.iloc[:400], y.iloc[:400])
    X_val_tx = preprocessor.transform(X.iloc[400:])

    assert not np.isnan(X_tx.to_numpy()).any()
    assert not np.isnan(X_val_tx.to_numpy()).any()
    assert len(get_feature_names(preprocessor)) == X_tx.shape[1]


def test_saved_model_loading_prediction_probability_and_shap() -> None:
    best_model_path = MODEL_DIR / "dataset_1_best_model.joblib"
    metadata_path = MODEL_DIR / "dataset_1_metadata.json"
    eval_report_path = MODEL_DIR / "dataset_1_evaluation_report.json"

    assert best_model_path.exists(), "Best trained model artifact must exist in ml/model/."
    assert metadata_path.exists(), "Dataset 1 metadata artifact must exist in ml/model/."
    assert eval_report_path.exists(), "Dataset 1 evaluation report must exist in ml/model/."

    model = joblib.load(best_model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["excluded_identifier"] == IDENTIFIER_COLUMN
    assert metadata["required_input_features"] == EXPECTED_FEATURES

    sample_applicant = build_single_applicant_frame(
        [
            {
                "Gender": "Male",
                "Married": "Yes",
                "Dependents": "1",
                "Education": "Graduate",
                "Self_Employed": "No",
                "ApplicantIncome": 5500,
                "CoapplicantIncome": 1800.0,
                "LoanAmount": 140.0,
                "Loan_Amount_Term": 360.0,
                "Credit_History": 1.0,
                "Property_Area": "Semiurban",
            }
        ]
    )

    preds = model.predict(sample_applicant)
    probas = get_positive_probabilities(model, sample_applicant)

    assert preds.shape == (1,)
    assert int(preds[0]) in {0, 1}
    assert probas.shape == (1,)
    assert 0.0 <= float(probas[0]) <= 1.0

    train_df = load_dataset_1_train(DATASET_1_TRAIN_PATH)
    X_bg, _ = split_features_and_target(train_df)
    explanation = explain_single_prediction(model, X_bg.iloc[:100], sample_applicant)
    assert explanation["predicted_label"] in {"Y", "N"}
    assert len(explanation["all_contributions"]) > 0


def test_full_ml_pipeline_end_to_end_in_temp_dir(tmp_path: Path) -> None:
    summary = train_dataset_1_models(
        train_path=DATASET_1_TRAIN_PATH,
        model_dir=tmp_path,
        add_domain_features=False,
    )
    assert summary["best_model_key"] in summary["models"]
    assert (tmp_path / "dataset_1_best_model.joblib").exists()

    report = evaluate_dataset_1_models(
        train_path=DATASET_1_TRAIN_PATH,
        model_dir=tmp_path,
    )
    assert "selection_rationale" in report
    assert len(report["explainability"]["global_importance_by_original_feature"]) == len(EXPECTED_FEATURES)

    train_df = load_dataset_1_train(DATASET_1_TRAIN_PATH)
    X, y = split_features_and_target(train_df)
    best_model = joblib.load(tmp_path / "dataset_1_best_model.joblib")
    fairness = compute_subgroup_fairness(X.iloc[:120], y.iloc[:120], best_model.predict(X.iloc[:120]), SENSITIVE_AND_PROXY_FEATURES)
    assert set(fairness.keys()) == set(SENSITIVE_AND_PROXY_FEATURES)
