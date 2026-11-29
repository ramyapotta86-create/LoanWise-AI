"""Model evaluation, SHAP explainability, and fairness analysis for LoanWise-AI."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from ml.preprocessing import (
    EXPECTED_FEATURES,
    INVERSE_TARGET_MAPPING,
    SENSITIVE_AND_PROXY_FEATURES,
    get_feature_names,
    load_dataset_1_train,
    split_features_and_target,
)
from ml.train import MODEL_DIR, compute_classification_metrics, get_positive_probabilities


def _normalize_shap_output(
    raw_shap_values: Any,
    raw_expected_value: Any,
    n_samples: int,
    n_features: int,
) -> tuple[np.ndarray, float]:
    """Normalize SHAP values and base value across tree, linear, and kernel explainers."""
    if isinstance(raw_shap_values, shap.Explanation):
        vals = np.asarray(raw_shap_values.values)
        base = np.asarray(raw_shap_values.base_values)
        if vals.ndim == 3 and vals.shape[2] == 2:
            vals = vals[:, :, 1]
            base_val = float(np.mean(base[:, 1]) if base.ndim == 2 else np.mean(base))
        else:
            base_val = float(np.mean(base))
        return vals.reshape(n_samples, n_features), base_val

    if isinstance(raw_shap_values, list):
        pos_idx = 1 if len(raw_shap_values) > 1 else 0
        vals = np.asarray(raw_shap_values[pos_idx])
        if isinstance(raw_expected_value, (list, tuple, np.ndarray)) and len(raw_expected_value) > pos_idx:
            base_val = float(np.asarray(raw_expected_value[pos_idx]).ravel()[0])
        else:
            base_val = float(np.asarray(raw_expected_value).ravel()[0])
        return vals.reshape(n_samples, n_features), base_val

    arr = np.asarray(raw_shap_values)
    if arr.ndim == 3 and arr.shape[2] == 2:
        arr = arr[:, :, 1]
        if isinstance(raw_expected_value, (list, tuple, np.ndarray)) and len(np.asarray(raw_expected_value).ravel()) > 1:
            base_val = float(np.asarray(raw_expected_value).ravel()[1])
        else:
            base_val = float(np.asarray(raw_expected_value).ravel()[0])
    else:
        base_val = float(np.asarray(raw_expected_value).ravel()[0])

    return arr.reshape(n_samples, n_features), base_val


def _build_shap_explainer(classifier: Any, X_background_tx: pd.DataFrame) -> tuple[Any, str]:
    """Select the appropriate SHAP explainer for the fitted classifier."""
    if isinstance(classifier, (DecisionTreeClassifier, RandomForestClassifier, GradientBoostingClassifier)):
        return shap.TreeExplainer(classifier), "TreeExplainer"
    if isinstance(classifier, LogisticRegression):
        return shap.LinearExplainer(classifier, X_background_tx), "LinearExplainer"
    background = shap.sample(X_background_tx, min(50, len(X_background_tx)), random_state=42)
    return shap.KernelExplainer(classifier.predict_proba, background), "KernelExplainer"


def _aggregate_shap_by_original_feature(
    feature_names: list[str],
    mean_abs_shap: np.ndarray,
) -> dict[str, float]:
    """Aggregate one-hot transformed SHAP importances back to original raw features."""
    aggregated: dict[str, float] = {feat: 0.0 for feat in EXPECTED_FEATURES}
    for tx_name, val in zip(feature_names, mean_abs_shap):
        matched = False
        for raw_feat in sorted(EXPECTED_FEATURES, key=len, reverse=True):
            if tx_name == raw_feat or tx_name.startswith(f"{raw_feat}_"):
                aggregated[raw_feat] += float(val)
                matched = True
                break
        if not matched:
            aggregated[tx_name] = aggregated.get(tx_name, 0.0) + float(val)
    return dict(sorted(aggregated.items(), key=lambda item: item[1], reverse=True))


def explain_single_prediction(
    pipeline: Pipeline,
    X_background: pd.DataFrame,
    applicant_df: pd.DataFrame,
) -> dict[str, Any]:
    """Generate prediction, probability, and SHAP contributions for a single applicant row."""
    if len(applicant_df) != 1:
        raise ValueError("explain_single_prediction expects exactly 1 applicant row.")

    preprocessor = pipeline.named_steps["preprocessing"]
    classifier = pipeline.named_steps["classifier"]

    X_bg_tx = preprocessor.transform(X_background)
    X_row_tx = preprocessor.transform(applicant_df)
    feature_names = get_feature_names(preprocessor)

    explainer, explainer_name = _build_shap_explainer(classifier, X_bg_tx)
    raw_shap = explainer.shap_values(X_row_tx)
    shap_arr, base_val = _normalize_shap_output(
        raw_shap,
        getattr(explainer, "expected_value", 0.0),
        n_samples=1,
        n_features=len(feature_names),
    )

    row_shap = shap_arr[0]
    pred_class = int(pipeline.predict(applicant_df)[0])
    pred_proba = float(get_positive_probabilities(pipeline, applicant_df)[0])

    contributions = [
        {
            "feature": name,
            "transformed_value": float(X_row_tx.iloc[0][name]),
            "shap_value": float(val),
            "direction": "positive" if val >= 0 else "negative",
        }
        for name, val in zip(feature_names, row_shap)
    ]
    contributions_sorted = sorted(contributions, key=lambda c: abs(c["shap_value"]), reverse=True)

    return {
        "explainer_type": explainer_name,
        "predicted_class": pred_class,
        "predicted_label": INVERSE_TARGET_MAPPING[pred_class],
        "approval_probability": pred_proba,
        "base_value": base_val,
        "positive_contributions": [c for c in contributions_sorted if c["shap_value"] > 0],
        "negative_contributions": [c for c in contributions_sorted if c["shap_value"] < 0],
        "all_contributions": contributions_sorted,
        "disclaimer": (
            "SHAP attributions explain how features contributed to this model's output; "
            "they do not establish causal relationships or guarantee fairness."
        ),
    }


def compute_subgroup_fairness(
    X_eval: pd.DataFrame,
    y_true: pd.Series,
    y_pred: np.ndarray,
    attributes: list[str],
    min_group_size_for_gap: int = 5,
) -> dict[str, Any]:
    """Compute subgroup approval, accuracy, TPR, FPR, and FNR metrics across attributes."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    report: dict[str, Any] = {}

    for attr in attributes:
        series = X_eval[attr].fillna("Missing").astype(str)
        groups: dict[str, dict[str, Optional[float]]] = {}
        for group_val in sorted(series.unique()):
            mask = (series == group_val).to_numpy()
            n_group = int(mask.sum())
            yt = y_true_arr[mask]
            yp = y_pred_arr[mask]
            tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
            tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else None
            fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else None
            fnr = float(fn / (tp + fn)) if (tp + fn) > 0 else None
            groups[group_val] = {
                "count": n_group,
                "actual_approval_rate": float(yt.mean()),
                "predicted_approval_rate": float(yp.mean()),
                "accuracy": float((yt == yp).mean()),
                "tpr": tpr,
                "fpr": fpr,
                "fnr": fnr,
            }

        eligible = [g for g in groups.values() if int(g["count"]) >= min_group_size_for_gap]
        dp_rates = [g["predicted_approval_rate"] for g in eligible if g["predicted_approval_rate"] is not None]
        tpr_rates = [g["tpr"] for g in eligible if g["tpr"] is not None]
        fpr_rates = [g["fpr"] for g in eligible if g["fpr"] is not None]
        fnr_rates = [g["fnr"] for g in eligible if g["fnr"] is not None]

        report[attr] = {
            "groups": groups,
            "disparity_summary": {
                "min_group_size_threshold": min_group_size_for_gap,
                "demographic_parity_difference": float(max(dp_rates) - min(dp_rates)) if len(dp_rates) >= 2 else None,
                "equal_opportunity_tpr_difference": float(max(tpr_rates) - min(tpr_rates)) if len(tpr_rates) >= 2 else None,
                "fpr_difference": float(max(fpr_rates) - min(fpr_rates)) if len(fpr_rates) >= 2 else None,
                "fnr_difference": float(max(fnr_rates) - min(fnr_rates)) if len(fnr_rates) >= 2 else None,
            },
        }

    return report


def _save_evaluation_plots(
    output_dir: Path,
    model_evals: dict[str, dict[str, Any]],
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]],
    best_model_key: str,
    y_val: pd.Series,
    best_pred: np.ndarray,
) -> None:
    """Save model comparison, ROC curves, and best-model confusion matrix plots."""
    sns.set_theme(style="whitegrid")

    # 1. Model comparison bar plot
    rows = []
    for key, info in model_evals.items():
        m = info["validation_metrics"]
        rows.append({"Model": info["display_name"], "Metric": "Accuracy", "Score": m["accuracy"]})
        rows.append({"Model": info["display_name"], "Metric": "F1-Score", "Score": m["f1"]})
        rows.append({"Model": info["display_name"], "Metric": "ROC-AUC", "Score": m["roc_auc"]})
    comp_df = pd.DataFrame(rows)

    plt.figure(figsize=(10, 5))
    sns.barplot(data=comp_df, x="Model", y="Score", hue="Metric")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=15, ha="right")
    plt.title("Dataset 1 — Validation Metric Comparison Across Models")
    plt.tight_layout()
    plt.savefig(output_dir / "dataset_1_model_comparison.png", dpi=150)
    plt.close()

    # 2. ROC curves
    plt.figure(figsize=(7, 6))
    for key, (fpr, tpr, auc_score) in roc_data.items():
        label = f"{model_evals[key]['display_name']} (AUC={auc_score:.3f})"
        lw = 2.5 if key == best_model_key else 1.4
        plt.plot(fpr, tpr, label=label, linewidth=lw)
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Baseline")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Dataset 1 — Validation ROC Curves")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / "dataset_1_roc_curves.png", dpi=150)
    plt.close()

    # 3. Confusion matrix for best model
    cm = confusion_matrix(y_val, best_pred, labels=[0, 1])
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred N (0)", "Pred Y (1)"],
        yticklabels=["Actual N (0)", "Actual Y (1)"],
    )
    plt.title(f"Confusion Matrix — {model_evals[best_model_key]['display_name']}")
    plt.tight_layout()
    plt.savefig(output_dir / "dataset_1_confusion_matrix.png", dpi=150)
    plt.close()


def _save_shap_plots(
    output_dir: Path,
    shap_values: np.ndarray,
    X_val_tx: pd.DataFrame,
    sample_explanation: dict[str, Any],
) -> None:
    """Save global SHAP summary plot, bar plot, and sample individual explanation plot."""
    plt.figure(figsize=(9, 6))
    shap.summary_plot(shap_values, X_val_tx, show=False, max_display=15)
    plt.title("Dataset 1 — SHAP Summary Plot (Positive Class: Approved)")
    plt.tight_layout()
    plt.savefig(output_dir / "dataset_1_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(9, 6))
    shap.summary_plot(shap_values, X_val_tx, plot_type="bar", show=False, max_display=15)
    plt.title("Dataset 1 — Global Mean |SHAP| Feature Importance")
    plt.tight_layout()
    plt.savefig(output_dir / "dataset_1_shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    top_contribs = sample_explanation["all_contributions"][:10][::-1]
    labels = [c["feature"] for c in top_contribs]
    vals = [c["shap_value"] for c in top_contribs]
    colors = ["#2ca02c" if v >= 0 else "#d62728" for v in vals]

    plt.figure(figsize=(8, 4.5))
    plt.barh(labels, vals, color=colors)
    plt.axvline(0.0, color="black", linewidth=0.8)
    plt.xlabel("SHAP Contribution to Approval Log-Odds / Score")
    plt.title(
        f"Individual Explanation Sample (Pred={sample_explanation['predicted_label']}, "
        f"P(Y)={sample_explanation['approval_probability']:.3f})"
    )
    plt.tight_layout()
    plt.savefig(output_dir / "dataset_1_shap_individual_sample.png", dpi=150)
    plt.close()


def _save_fairness_plot(output_dir: Path, fairness_report: dict[str, Any]) -> None:
    """Save subgroup approval-rate comparison plot for key demographic/proxy attributes."""
    attrs_to_plot = ["Gender", "Married", "Education", "Property_Area"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, attr in zip(axes.flatten(), attrs_to_plot):
        groups = fairness_report[attr]["groups"]
        df_plot = pd.DataFrame(
            [
                {
                    "Group": f"{grp} (n={vals['count']})",
                    "Actual Rate": vals["actual_approval_rate"],
                    "Predicted Rate": vals["predicted_approval_rate"],
                }
                for grp, vals in groups.items()
            ]
        ).melt(id_vars="Group", var_name="Rate Type", value_name="Approval Rate")
        sns.barplot(data=df_plot, x="Group", y="Approval Rate", hue="Rate Type", ax=ax)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{attr} — Actual vs Predicted Approval Rate")
        ax.tick_params(axis="x", rotation=15)
    plt.tight_layout()
    plt.savefig(output_dir / "dataset_1_fairness_metrics.png", dpi=150)
    plt.close()


def evaluate_dataset_1_models(
    train_path: Optional[Path | str] = None,
    model_dir: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Evaluate trained Dataset 1 models, compute SHAP explanations, and run fairness analysis."""
    output_dir = Path(model_dir) if model_dir is not None else MODEL_DIR
    summary_path = output_dir / "dataset_1_training_summary.json"
    split_path = output_dir / "dataset_1_split_indices.json"
    if not summary_path.exists() or not split_path.exists():
        raise FileNotFoundError("Training artifacts not found. Run ml/train.py before ml/evaluate.py.")

    training_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    split_info = json.loads(split_path.read_text(encoding="utf-8"))

    df = load_dataset_1_train(train_path)
    X, y = split_features_and_target(df)

    train_idx = split_info["train_indices"]
    val_idx = split_info["validation_indices"]
    X_train, y_train = X.loc[train_idx], y.loc[train_idx]
    X_val, y_val = X.loc[val_idx], y.loc[val_idx]

    model_evals: dict[str, dict[str, Any]] = {}
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    for model_key, model_meta in training_summary["models"].items():
        pipeline: Pipeline = joblib.load(model_meta["artifact_path"])
        y_pred = pipeline.predict(X_val)
        y_proba = get_positive_probabilities(pipeline, X_val)
        metrics = compute_classification_metrics(y_val, y_pred, y_proba)
        cm = confusion_matrix(y_val, y_pred, labels=[0, 1])
        tn, fp, fn, tp = [int(v) for v in cm.ravel()]
        clf_report = classification_report(
            y_val,
            y_pred,
            target_names=["N (Rejected)", "Y (Approved)"],
            output_dict=True,
            zero_division=0,
        )
        fpr, tpr, _ = roc_curve(y_val, y_proba)
        roc_data[model_key] = (fpr, tpr, float(metrics["roc_auc"]))

        model_evals[model_key] = {
            "display_name": model_meta["display_name"],
            "best_params": model_meta["best_params"],
            "cv_metrics": model_meta["cv_metrics"],
            "validation_metrics": metrics,
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "classification_report": clf_report,
        }

    best_model_key = training_summary["best_model_key"]
    best_pipeline: Pipeline = joblib.load(training_summary["best_model_path"])
    best_pred = best_pipeline.predict(X_val)

    _save_evaluation_plots(output_dir, model_evals, roc_data, best_model_key, y_val, best_pred)

    # SHAP explainability on the selected trained pipeline
    preprocessor = best_pipeline.named_steps["preprocessing"]
    classifier = best_pipeline.named_steps["classifier"]
    X_train_tx = preprocessor.transform(X_train)
    X_val_tx = preprocessor.transform(X_val)
    tx_feature_names = get_feature_names(preprocessor)

    explainer, explainer_name = _build_shap_explainer(classifier, X_train_tx)
    raw_shap = explainer.shap_values(X_val_tx)
    shap_arr, base_val = _normalize_shap_output(
        raw_shap,
        getattr(explainer, "expected_value", 0.0),
        n_samples=len(X_val_tx),
        n_features=len(tx_feature_names),
    )

    mean_abs = np.mean(np.abs(shap_arr), axis=0)
    transformed_importance = dict(
        sorted(
            ((name, float(val)) for name, val in zip(tx_feature_names, mean_abs)),
            key=lambda item: item[1],
            reverse=True,
        )
    )
    original_feature_importance = _aggregate_shap_by_original_feature(tx_feature_names, mean_abs)
    sample_explanation = explain_single_prediction(best_pipeline, X_train, X_val.iloc[[0]])
    _save_shap_plots(output_dir, shap_arr, X_val_tx, sample_explanation)

    # Fairness & Responsible AI analysis on held-out validation split
    fairness_report = compute_subgroup_fairness(
        X_val,
        y_val,
        best_pred,
        attributes=SENSITIVE_AND_PROXY_FEATURES,
    )
    _save_fairness_plot(output_dir, fairness_report)

    best_info = model_evals[best_model_key]
    selection_rationale = (
        f"{best_info['display_name']} was selected because it achieved the highest 5-fold stratified CV "
        f"ROC-AUC ({best_info['cv_metrics']['roc_auc']:.4f} +/- {best_info['cv_metrics']['roc_auc_std']:.4f}) "
        f"on the training split without validation leakage, and achieved validation Accuracy="
        f"{best_info['validation_metrics']['accuracy']:.4f}, F1={best_info['validation_metrics']['f1']:.4f}, "
        f"and ROC-AUC={best_info['validation_metrics']['roc_auc']:.4f}."
    )

    limitations = [
        f"Small sample size: Dataset 1 training set has {len(df)} rows (491 train / 123 held-out validation).",
        "Class imbalance: 68.73% approved (Y) vs 31.27% rejected (N) in the full training set.",
        "Demographic skew: Male applicants represent ~80% of known Gender entries, resulting in small Female subgroup counts during validation.",
        "Missingness: Credit_History (50 missing in train) and Self_Employed (32 missing in train) require imputation, which can introduce uncertainty for applicants with missing records.",
        "SHAP interpretations reflect statistical associations in historical lending data and do not prove causation or absence of bias.",
    ]

    evaluation_report = {
        "best_model_key": best_model_key,
        "best_model_display_name": best_info["display_name"],
        "selection_rationale": selection_rationale,
        "models": model_evals,
        "explainability": {
            "explainer_type": explainer_name,
            "base_value": base_val,
            "global_importance_by_original_feature": original_feature_importance,
            "global_importance_by_transformed_feature": transformed_importance,
            "sample_individual_explanation": sample_explanation,
            "artifacts": {
                "summary_plot": str(output_dir / "dataset_1_shap_summary.png"),
                "bar_plot": str(output_dir / "dataset_1_shap_bar.png"),
                "individual_sample_plot": str(output_dir / "dataset_1_shap_individual_sample.png"),
            },
        },
        "fairness_analysis": {
            "evaluated_split": "held_out_validation",
            "validation_rows": int(len(X_val)),
            "attributes": fairness_report,
            "limitations": limitations,
            "artifact": str(output_dir / "dataset_1_fairness_metrics.png"),
        },
        "evaluation_artifacts": {
            "model_comparison_plot": str(output_dir / "dataset_1_model_comparison.png"),
            "roc_curves_plot": str(output_dir / "dataset_1_roc_curves.png"),
            "confusion_matrix_plot": str(output_dir / "dataset_1_confusion_matrix.png"),
        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    report_path = output_dir / "dataset_1_evaluation_report.json"
    report_path.write_text(json.dumps(evaluation_report, indent=2), encoding="utf-8")

    metadata = {
        "dataset_id": "altruistdelhite04/loan-prediction-problem-dataset",
        "dataset_version": "1",
        "best_model_key": best_model_key,
        "best_model_display_name": best_info["display_name"],
        "best_model_artifact": training_summary["best_model_path"],
        "required_input_features": EXPECTED_FEATURES,
        "excluded_identifier": "Loan_ID",
        "target_column": "Loan_Status",
        "target_mapping": {"N": 0, "Y": 1},
        "validation_metrics": best_info["validation_metrics"],
        "cv_metrics": best_info["cv_metrics"],
        "top_shap_features": list(original_feature_importance.keys())[:5],
        "generated_at_utc": evaluation_report["generated_at_utc"],
    }
    metadata_path = output_dir / "dataset_1_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return evaluation_report


if __name__ == "__main__":
    report = evaluate_dataset_1_models()
    print("Selection Rationale:", report["selection_rationale"])
    print("\nTop Global SHAP Features (Original Feature Level):")
    for feat, imp in report["explainability"]["global_importance_by_original_feature"].items():
        print(f"  - {feat}: {imp:.4f}")
