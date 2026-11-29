"""Loan Eligibility Assessment page for LoanWise-AI."""

from __future__ import annotations

import html
from typing import Any, Optional

import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import (
    ApiError,
    get_api_client,
    require_authenticated_token,
)

_UNSPECIFIED = "Unspecified (Null)"
_CREDIT_OPTIONS = {
    "1.0 — Meets Credit Guidelines": 1.0,
    "0.0 — Does Not Meet Guidelines": 0.0,
    _UNSPECIFIED: None,
}


def _render_html(markup: str) -> None:
    """Render static HTML safely without CommonMark 4-space code-block parsing."""
    compact = " ".join(part.strip() for part in markup.splitlines() if part.strip())
    st.markdown(compact, unsafe_allow_html=True)


def _optional_str(choice: str) -> Optional[str]:
    return None if choice == _UNSPECIFIED else choice


def _queue_explanation(prediction_id: int) -> None:
    st.session_state["explain_prediction_id"] = int(prediction_id)
    st.session_state["last_explained_id"] = None


def _render_probability_gauge(probability: float, approved: bool) -> None:
    bar_color = "#047857" if approved else "#B91C1C"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(probability * 100.0, 2),
            number={"suffix": "%", "font": {"size": 34, "color": "#0B1F3A"}},
            title={"text": "Approval Probability", "font": {"size": 15, "color": "#0B1F3A"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#64748B"},
                "bar": {"color": bar_color},
                "bgcolor": "#F8FAFC",
                "borderwidth": 1,
                "bordercolor": "#E2E8F0",
                "steps": [
                    {"range": [0, 40], "color": "#FEF2F2"},
                    {"range": [40, 70], "color": "#FEF3C7"},
                    {"range": [70, 100], "color": "#ECFDF5"},
                ],
                "threshold": {
                    "line": {"color": "#0D9488", "width": 2.5},
                    "thickness": 0.75,
                    "value": 50,
                },
            },
        )
    )
    fig.update_layout(
        height=260,
        margin=dict(t=48, b=16, l=24, r=24),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#0B1F3A"),
    )
    st.plotly_chart(fig, width="stretch")


def render() -> None:
    """Render the Dataset 1 Loan Eligibility Assessment form and live ML prediction."""
    token = require_authenticated_token()
    if not token:
        return

    _render_html(
        """
        <div class="lw-page-header">
            <div class="lw-eyebrow">LoanWise AI Underwriting</div>
            <h1>Loan Eligibility Assessment</h1>
            <p>Complete the applicant financial and credit profile below to obtain a real-time ML eligibility decision.</p>
        </div>
        """
    )

    with st.container(border=True):
        with st.form("eligibility_assessment_form", border=False):
            # --- Section 1: Applicant & Household Profile ---
            _render_html('<div class="lw-section-heading">1. Applicant &amp; Household Profile</div>')
            p1, p2, p3, p4 = st.columns(4, gap="medium")
            with p1:
                gender_choice = st.selectbox(
                    "Gender",
                    ["Male", "Female", _UNSPECIFIED],
                    index=0,
                    help="Applicant gender as recorded on the loan application (optional).",
                )
            with p2:
                married_choice = st.selectbox(
                    "Marital Status",
                    ["Yes", "No", _UNSPECIFIED],
                    index=0,
                    help="Whether the applicant is married (optional).",
                )
            with p3:
                dependents_choice = st.selectbox(
                    "Dependents",
                    ["0", "1", "2", "3+", _UNSPECIFIED],
                    index=1,
                    help="Number of financial dependents supported by the applicant.",
                )
            with p4:
                education = st.selectbox(
                    "Education Level",
                    ["Graduate", "Not Graduate"],
                    index=0,
                    help="Highest completed education category (required).",
                )

            st.divider()

            # --- Section 2: Employment, Credit & Property ---
            _render_html('<div class="lw-section-heading">2. Employment, Credit &amp; Property</div>')
            e1, e2, e3 = st.columns(3, gap="medium")
            with e1:
                self_employed_choice = st.selectbox(
                    "Self Employed",
                    ["No", "Yes", _UNSPECIFIED],
                    index=0,
                    help="Indicates whether the primary applicant is self-employed.",
                )
            with e2:
                credit_label = st.selectbox(
                    "Credit History",
                    list(_CREDIT_OPTIONS.keys()),
                    index=0,
                    help="Whether prior credit history meets underwriting guidelines (1.0 = Yes, 0.0 = No).",
                )
            with e3:
                property_area = st.selectbox(
                    "Property Area",
                    ["Semiurban", "Urban", "Rural"],
                    index=0,
                    help="Geographic classification of the financed property (required).",
                )

            st.divider()

            # --- Section 3: Income & Loan Request ---
            _render_html('<div class="lw-section-heading">3. Income &amp; Loan Request</div>')
            f1, f2 = st.columns(2, gap="medium")
            with f1:
                applicant_income = st.number_input(
                    "Applicant Monthly Income",
                    min_value=0.0,
                    value=5500.0,
                    step=100.0,
                    help="Primary applicant monthly income (>= 0).",
                )
                loan_amount = st.number_input(
                    "Requested Loan Amount (in thousands)",
                    min_value=1.0,
                    value=140.0,
                    step=5.0,
                    help="Loan principal requested in thousands (e.g., 140 = 140,000).",
                )
                omit_loan_amount = st.checkbox(
                    "Leave Loan Amount unspecified (Null)",
                    value=False,
                )

            with f2:
                coapplicant_income = st.number_input(
                    "Coapplicant Monthly Income",
                    min_value=0.0,
                    value=1800.0,
                    step=100.0,
                    help="Co-applicant monthly income (>= 0; enter 0 if none).",
                )
                loan_term = st.number_input(
                    "Loan Repayment Term (Months)",
                    min_value=1.0,
                    value=360.0,
                    step=12.0,
                    help="Repayment duration in months (e.g., 360 months = 30 years).",
                )
                omit_loan_term = st.checkbox(
                    "Leave Loan Term unspecified (Null)",
                    value=False,
                )

            st.markdown("")
            submitted = st.form_submit_button(
                "Run Eligibility Assessment",
                icon=":material/fact_check:",
                width="stretch",
                type="primary",
            )

    if submitted:
        payload: dict[str, Any] = {
            "Gender": _optional_str(gender_choice),
            "Married": _optional_str(married_choice),
            "Dependents": _optional_str(dependents_choice),
            "Education": education,
            "Self_Employed": _optional_str(self_employed_choice),
            "ApplicantIncome": float(applicant_income),
            "CoapplicantIncome": float(coapplicant_income),
            "LoanAmount": None if omit_loan_amount else float(loan_amount),
            "Loan_Amount_Term": None if omit_loan_term else float(loan_term),
            "Credit_History": _CREDIT_OPTIONS[credit_label],
            "Property_Area": property_area,
        }
        with st.spinner("Evaluating application with ML risk model..."):
            try:
                result = get_api_client().predict(token, payload)
                st.session_state["last_prediction"] = result
                st.session_state["last_applicant_input"] = payload
                _queue_explanation(int(result["prediction_id"]))
            except ApiError as exc:
                st.error(f"Prediction failed: {exc.detail}")

    last_pred = st.session_state.get("last_prediction")
    if last_pred:
        st.divider()
        _render_html('<div class="lw-section-heading">Assessment Result</div>')

        approved = bool(last_pred.get("approved"))
        badge_cls = "lw-badge-approved" if approved else "lw-badge-rejected"
        pred_label = html.escape(str(last_pred.get("prediction", "Unknown")))
        loan_status = html.escape(str(last_pred.get("loan_status", "")))
        pred_id = int(last_pred.get("prediction_id"))
        safe_msg = html.escape(str(last_pred.get("message", "")))

        last_input = st.session_state.get("last_applicant_input") or {}
        combined_income = float(last_input.get("ApplicantIncome", 0.0)) + float(
            last_input.get("CoapplicantIncome", 0.0)
        )
        req_loan = last_input.get("LoanAmount")
        req_loan_str = f"{req_loan:,.1f}k" if req_loan is not None else "Unspecified"
        ch_val = last_input.get("Credit_History")
        ch_str = "Meets (1.0)" if ch_val == 1.0 else ("Does Not Meet (0.0)" if ch_val == 0.0 else "Unspecified")

        res_col, gauge_col = st.columns([1.2, 1.0], gap="large")
        with res_col:
            _render_html(
                f"""
                <div class="lw-card">
                    <div class="lw-kpi-label">Underwriting Decision (Prediction #{pred_id})</div>
                    <div style="margin: 0.5rem 0 0.75rem 0;">
                        <span class="{badge_cls}">{pred_label} ({loan_status})</span>
                    </div>
                    <p style="margin: 0; color: #334155;">{safe_msg}</p>
                </div>
                """
            )

            s1, s2, s3 = st.columns(3, gap="small")
            with s1:
                _render_html(
                    f"""
                    <div class="lw-card">
                        <div class="lw-kpi-label">Combined Income</div>
                        <div class="lw-kpi-value" style="font-size:1.25rem;">{combined_income:,.0f}</div>
                    </div>
                    """
                )
            with s2:
                _render_html(
                    f"""
                    <div class="lw-card">
                        <div class="lw-kpi-label">Loan Requested</div>
                        <div class="lw-kpi-value" style="font-size:1.25rem;">{html.escape(req_loan_str)}</div>
                    </div>
                    """
                )
            with s3:
                _render_html(
                    f"""
                    <div class="lw-card">
                        <div class="lw-kpi-label">Credit History</div>
                        <div class="lw-kpi-value" style="font-size:1.05rem;">{html.escape(ch_str)}</div>
                    </div>
                    """
                )

            if st.button(
                f"View AI Explanation for Prediction #{pred_id}",
                key=f"view_exp_btn_{pred_id}",
                icon=":material/psychology:",
                on_click=_queue_explanation,
                args=(pred_id,),
                width="stretch",
                type="secondary",
            ):
                st.success(
                    f"Prediction #{pred_id} is ready in **AI Explanations**. Select **AI Explanations** in the sidebar to inspect SHAP feature drivers."
                )

        with gauge_col:
            with st.container(border=True):
                prob = last_pred.get("approval_probability")
                if prob is not None:
                    _render_probability_gauge(float(prob), approved)
                else:
                    _render_html(
                        """
                        <div class="lw-kpi-label">Approval Probability</div>
                        <p style="margin:0.5rem 0 0 0; color:#475569;">
                            Probability score is not supported by the active model.
                        </p>
                        """
                    )


if __name__ == "__main__":
    render()
