"""Model training, cross-validation, hyperparameter tuning, and model saving for LoanWise-AI."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from ml.preprocessing import (
    DATASET_1_TRAIN_PATH,
    EXPECTED_FEATURES,
    IDENTIFIER_COLUMN,
    TARGET_COLUMN,
    build_preprocessor,
    load_dataset_1_train,
    split_features_and_target,
)

MODEL_DIR = Path(__file__).resolve().parent / "model"
RANDOM_STATE = 42
VALIDATION_SIZE = 0.2
CV_FOLDS = 5


def get_model_specifications() -> dict[str, dict[str, Any]]:
    """Return candidate classification models, scaling flags, and hyperparameter grids."""
    return {
        "logistic_regression": {
            "display_name": "Logistic Regression",
            "scale_numeric": True,
            "estimator": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            "param_grid": {
                "classifier__C": [0.05, 0.1, 0.5, 1.0, 5.0],
                "classifier__class_weight": [None, "balanced"],
            },
        },
        "decision_tree": {
            "display_name": "Decision Tree",
            "scale_numeric": False,
            "estimator": DecisionTreeClassifier(random_state=RANDOM_STATE),
            "param_grid": {
                "classifier__max_depth": [2, 3, 4, 5, 7],
                "classifier__min_samples_split": [2, 5, 10],
                "classifier__min_samples_leaf": [1, 3, 5],
                "classifier__class_weight": [None, "balanced"],
            },
        },
        "random_forest": {
            "display_name": "Random Forest",
            "scale_numeric": False,
            "estimator": RandomForestClassifier(random_state=RANDOM_STATE),
            "param_grid": {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [3, 5, 7, None],
                "classifier__min_samples_leaf": [1, 2, 4],
                "classifier__class_weight": [None, "balanced"],
            },
        },
        "gradient_boosting": {
            "display_name": "Gradient Boosting",
            "scale_numeric": False,
            "estimator": GradientBoostingClassifier(random_state=RANDOM_STATE),
            "param_grid": {
                "classifier__n_estimators": [50, 100, 150],
                "classifier__learning_rate": [0.03, 0.05, 0.1],
                "classifier__max_depth": [2, 3],
            },
        },
        "svm": {
            "display_name": "Support Vector Machine (SVM)",
            "scale_numeric": True,
            "estimator": CalibratedClassifierCV(
                estimator=SVC(random_state=RANDOM_STATE),
                cv=3,
                ensemble=False,
            ),
            "param_grid": {
                "classifier__estimator__C": [0.1, 0.5, 1.0, 5.0],
                "classifier__estimator__kernel": ["linear", "rbf"],
                "classifier__estimator__gamma": ["scale", "auto"],
                "classifier__estimator__class_weight": [None, "balanced"],
            },
        },
    }


def compute_classification_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> dict[str, Optional[float]]:
    """Compute core binary classification metrics."""
    metrics: dict[str, Optional[float]] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)) if y_proba is not None else None,
    }
    return metrics


def get_positive_probabilities(pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Extract positive-class (Loan_Status == 'Y') probability estimates."""
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(X)[:, 1]
    if hasattr(pipeline, "decision_function"):
        scores = pipeline.decision_function(X)
        return 1.0 / (1.0 + np.exp(-scores))
    raise AttributeError("Model pipeline supports neither predict_proba nor decision_function.")


def _select_best_model(results: dict[str, dict[str, Any]]) -> str:
    """Select best model strictly using CV ROC-AUC, breaking ties with CV F1 and CV Accuracy."""
    return max(
        results.keys(),
        key=lambda name: (
            results[name]["cv_metrics"]["roc_auc"],
            results[name]["cv_metrics"]["f1"],
            results[name]["cv_metrics"]["accuracy"],
        ),
    )


def train_dataset_1_models(
    train_path: Optional[Path | str] = None,
    model_dir: Optional[Path | str] = None,
    add_domain_features: bool = False,
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Train, tune, compare, and persist Dataset 1 classification pipelines."""
    output_dir = Path(model_dir) if model_dir is not None else MODEL_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset_1_train(train_path)
    X, y = split_features_and_target(df)

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=VALIDATION_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    specs = get_model_specifications()
    model_results: dict[str, dict[str, Any]] = {}
    trained_pipelines: dict[str, Pipeline] = {}

    for model_key, spec in specs.items():
        preprocessor = build_preprocessor(
            scale_numeric=spec["scale_numeric"],
            add_domain_features=add_domain_features,
        )
        pipeline = Pipeline(
            steps=[
                ("preprocessing", preprocessor),
                ("classifier", spec["estimator"]),
            ]
        )

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=spec["param_grid"],
            scoring={"roc_auc": "roc_auc", "f1": "f1", "accuracy": "accuracy"},
            refit="roc_auc",
            cv=cv,
            n_jobs=n_jobs,
            return_train_score=False,
        )
        search.fit(X_train, y_train)

        best_idx = int(search.best_index_)
        best_pipeline: Pipeline = search.best_estimator_
        trained_pipelines[model_key] = best_pipeline

        candidate_path = output_dir / f"dataset_1_{model_key}.joblib"
        joblib.dump(best_pipeline, candidate_path)

        val_pred = best_pipeline.predict(X_val)
        val_proba = get_positive_probabilities(best_pipeline, X_val)
        val_metrics = compute_classification_metrics(y_val, val_pred, val_proba)

        model_results[model_key] = {
            "display_name": spec["display_name"],
            "artifact_path": str(candidate_path),
            "best_params": search.best_params_,
            "cv_metrics": {
                "roc_auc": float(search.cv_results_["mean_test_roc_auc"][best_idx]),
                "roc_auc_std": float(search.cv_results_["std_test_roc_auc"][best_idx]),
                "f1": float(search.cv_results_["mean_test_f1"][best_idx]),
                "accuracy": float(search.cv_results_["mean_test_accuracy"][best_idx]),
            },
            "validation_metrics": val_metrics,
        }

    best_model_key = _select_best_model(model_results)
    best_model_path = output_dir / "dataset_1_best_model.joblib"
    joblib.dump(trained_pipelines[best_model_key], best_model_path)

    split_path = output_dir / "dataset_1_split_indices.json"
    split_payload = {
        "random_state": RANDOM_STATE,
        "validation_size": VALIDATION_SIZE,
        "train_indices": [int(i) for i in X_train.index],
        "validation_indices": [int(i) for i in X_val.index],
    }
    split_path.write_text(json.dumps(split_payload, indent=2), encoding="utf-8")

    summary = {
        "dataset": {
            "name": "Loan Prediction Problem Dataset",
            "kaggle_id": "altruistdelhite04/loan-prediction-problem-dataset",
            "source_train_file": str(Path(train_path) if train_path else DATASET_1_TRAIN_PATH),
            "total_train_rows": int(len(df)),
            "train_split_rows": int(len(X_train)),
            "validation_split_rows": int(len(X_val)),
            "excluded_identifier": IDENTIFIER_COLUMN,
            "target_column": TARGET_COLUMN,
            "features": EXPECTED_FEATURES,
            "add_domain_features": add_domain_features,
        },
        "selection_policy": "Selected by highest 5-fold Stratified CV ROC-AUC on training split only (tie-break: CV F1, CV Accuracy).",
        "best_model_key": best_model_key,
        "best_model_display_name": model_results[best_model_key]["display_name"],
        "best_model_path": str(best_model_path),
        "models": model_results,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    summary_path = output_dir / "dataset_1_training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = train_dataset_1_models()
    print(f"Best model selected (by CV ROC-AUC): {result['best_model_display_name']}")
    for key, info in result["models"].items():
        cv_m = info["cv_metrics"]
        val_m = info["validation_metrics"]
        print(
            f"  - {info['display_name']}: "
            f"CV ROC-AUC={cv_m['roc_auc']:.4f} (+/-{cv_m['roc_auc_std']:.4f}), "
            f"Val Acc={val_m['accuracy']:.4f}, Val F1={val_m['f1']:.4f}, Val ROC-AUC={val_m['roc_auc']:.4f}"
        )
