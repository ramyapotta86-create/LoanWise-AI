"""AI Explanations page for LoanWise-AI powered by backend SHAP attributions."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import (
    ApiError,
    get_api_client,
    require_authenticated_token,
)

_UNSPECIFIED = "Unspecified (Null)"
_CREDIT_OPTIONS = {
    "1.0 (Meets Guidelines)": 1.0,
    "0.0 (Does Not Meet Guidelines)": 0.0,
    _UNSPECIFIED: None,
}


def _render_shap_chart(all_contributions: list[dict[str, Any]], top_n: int = 12) -> None:
    top_items = all_contributions[:top_n][::-1]
    features = [item["feature"] for item in top_items]
    values = [float(item["shap_value"]) for item in top_items]
    colors = ["#059669" if val >= 0 else "#dc2626" for val in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=features,
            orientation="h",
            marker_color=colors,
            hovertemplate="<b>%{y}</b><br>SHAP Contribution: %{x:+.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0.0, line_width=1.2, line_color="#334155")
    fig.update_layout(
        title=f"Top {len(top_items)} SHAP Feature Contributions",
        xaxis_title="SHAP Value (Impact on Approval Prediction)",
        yaxis_title="",
        height=max(320, len(top_items) * 30),
        margin=dict(t=45, b=30, l=10, r=20),
    )
    st.plotly_chart(fig, width="stretch")


def _render_explanation_details(data: dict[str, Any]) -> None:
    approved = bool(data.get("approved"))
    badge_cls = "lw-badge-approved" if approved else "lw-badge-rejected"
    pred_id = data.get("prediction_id")
    id_suffix = f" (Prediction #{pred_id})" if pred_id is not None else " (Ad-Hoc Input)"

    prob = data.get("approval_probability")
    prob_str = f"{prob * 100:.2f}%" if prob is not None else "N/A"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="lw-card">
                <div class="lw-kpi-label">Decision{id_suffix}</div>
                <span class="{badge_cls}">{data.get('prediction')} ({data.get('loan_status')})</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="lw-card">
                <div class="lw-kpi-label">Approval Probability</div>
                <div class="lw-kpi-value">{prob_str}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="lw-card">
                <div class="lw-kpi-label">Base Value</div>
                <div class="lw-kpi-value">{float(data.get('base_value', 0.0)):.4f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="lw-card">
                <div class="lw-kpi-label">SHAP Explainer</div>
                <div class="lw-kpi-value" style="font-size: 1.25rem;">{data.get('explainer_type', 'N/A')}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class="lw-card">
            <div class="lw-kpi-label">Decision Summary</div>
            <p style="margin: 0.25rem 0 0 0; color: #0f172a;">{data.get('summary', '')}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    all_contribs = data.get("all_contributions") or []
    if all_contribs:
        _render_shap_chart(all_contribs)

    pos_col, neg_col = st.columns(2, gap="large")
    with pos_col:
        st.markdown("**Positive Drivers (Increase Approval Score)**")
        pos_items = data.get("positive_contributions") or []
        if pos_items:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Feature": c["feature"],
                            "Value": round(float(c["transformed_value"]), 4),
                            "SHAP": f"+{float(c['shap_value']):.4f}",
                        }
                        for c in pos_items
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
        else:
            st.caption("No positive feature contributions.")

    with neg_col:
        st.markdown("**Negative Drivers (Decrease Approval Score)**")
        neg_items = data.get("negative_contributions") or []
        if neg_items:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Feature": c["feature"],
                            "Value": round(float(c["transformed_value"]), 4),
                            "SHAP": f"{float(c['shap_value']):.4f}",
                        }
                        for c in neg_items
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
        else:
            st.caption("No negative feature contributions.")

    if data.get("disclaimer"):
        st.markdown(
            f'<div class="lw-disclaimer"><strong>Responsible AI Note:</strong> {data["disclaimer"]}</div>',
            unsafe_allow_html=True,
        )


def render() -> None:
    """Render the SHAP Model Explanations page."""
    token = require_authenticated_token()
    if not token:
        return

    st.markdown(
        """
        <div class="lw-hero">
            <h2>AI Explanations (SHAP)</h2>
            <p>Inspect positive and negative feature attributions generated by the trained ML pipeline.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    client = get_api_client()
    saved_tab, custom_tab = st.tabs(["Explain Saved Prediction", "Explain Custom Applicant Input"])

    with saved_tab:
        history_items: list[dict[str, Any]] = []
        try:
            history_resp = client.get_history(token, limit=50, offset=0)
            history_items = history_resp.get("items", [])
        except ApiError:
            history_items = []

        preselected_id = st.session_state.get("explain_prediction_id")
        if history_items:
            options = {
                f"#{item['prediction_id']} — {item['prediction']} ({str(item['created_at'])[:19].replace('T', ' ')})": int(
                    item["prediction_id"]
                )
                for item in history_items
            }
            labels = list(options.keys())
            default_idx = 0
            if preselected_id is not None:
                for idx, lbl in enumerate(labels):
                    if options[lbl] == int(preselected_id):
                        default_idx = idx
                        break

            chosen_label = st.selectbox("Select Saved Prediction", labels, index=default_idx)
            chosen_id = options[chosen_label]
        else:
            chosen_id = int(
                st.number_input(
                    "Prediction ID",
                    min_value=1,
                    value=int(preselected_id) if preselected_id else 1,
                    step=1,
                )
            )

        run_saved = st.button("Generate SHAP Explanation", key="explain_saved_btn", type="primary")
        should_autoload = (
            preselected_id is not None
            and st.session_state.get("last_explained_id") != int(preselected_id)
            and chosen_id == int(preselected_id)
        )

        if run_saved or should_autoload:
            try:
                explanation = client.explain(token, prediction_id=chosen_id)
                st.session_state["last_explanation"] = explanation
                st.session_state["last_explained_id"] = chosen_id
            except ApiError as exc:
                st.error(f"Could not generate explanation: {exc.detail}")

    with custom_tab:
        prefill = st.session_state.get("last_applicant_input") or {}
        with st.form("custom_explain_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                g_val = prefill.get("Gender") or _UNSPECIFIED
                m_val = prefill.get("Married") or _UNSPECIFIED
                d_val = prefill.get("Dependents") or _UNSPECIFIED
                e_val = prefill.get("Education") or "Graduate"
                gender = st.selectbox("Gender", ["Male", "Female", _UNSPECIFIED], index=["Male", "Female", _UNSPECIFIED].index(g_val) if g_val in ["Male", "Female", _UNSPECIFIED] else 0)
                married = st.selectbox("Married", ["Yes", "No", _UNSPECIFIED], index=["Yes", "No", _UNSPECIFIED].index(m_val) if m_val in ["Yes", "No", _UNSPECIFIED] else 0)
                dependents = st.selectbox("Dependents", ["0", "1", "2", "3+", _UNSPECIFIED], index=["0", "1", "2", "3+", _UNSPECIFIED].index(d_val) if d_val in ["0", "1", "2", "3+", _UNSPECIFIED] else 0)
                education = st.selectbox("Education", ["Graduate", "Not Graduate"], index=0 if e_val == "Graduate" else 1)

            with c2:
                se_val = prefill.get("Self_Employed") or _UNSPECIFIED
                pa_val = prefill.get("Property_Area") or "Semiurban"
                self_emp = st.selectbox("Self Employed", ["No", "Yes", _UNSPECIFIED], index=["No", "Yes", _UNSPECIFIED].index(se_val) if se_val in ["No", "Yes", _UNSPECIFIED] else 0)
                prop_area = st.selectbox("Property Area", ["Semiurban", "Urban", "Rural"], index=["Semiurban", "Urban", "Rural"].index(pa_val) if pa_val in ["Semiurban", "Urban", "Rural"] else 0)
                credit_lbl = st.selectbox("Credit History", list(_CREDIT_OPTIONS.keys()), index=0)
                term = st.number_input("Loan Amount Term (Months)", min_value=1.0, value=float(prefill.get("Loan_Amount_Term") or 360.0), step=12.0)

            with c3:
                app_inc = st.number_input("Applicant Income", min_value=0.0, value=float(prefill.get("ApplicantIncome") or 5500.0), step=100.0)
                co_inc = st.number_input("Coapplicant Income", min_value=0.0, value=float(prefill.get("CoapplicantIncome") or 1800.0), step=100.0)
                loan_amt = st.number_input("Loan Amount (in thousands)", min_value=1.0, value=float(prefill.get("LoanAmount") or 140.0), step=5.0)

            explain_custom_btn = st.form_submit_button("Explain Custom Input", width="stretch", type="primary")

        if explain_custom_btn:
            custom_payload = {
                "Gender": None if gender == _UNSPECIFIED else gender,
                "Married": None if married == _UNSPECIFIED else married,
                "Dependents": None if dependents == _UNSPECIFIED else dependents,
                "Education": education,
                "Self_Employed": None if self_emp == _UNSPECIFIED else self_emp,
                "ApplicantIncome": float(app_inc),
                "CoapplicantIncome": float(co_inc),
                "LoanAmount": float(loan_amt),
                "Loan_Amount_Term": float(term),
                "Credit_History": _CREDIT_OPTIONS[credit_lbl],
                "Property_Area": prop_area,
            }
            try:
                explanation = client.explain(token, applicant_input=custom_payload)
                st.session_state["last_explanation"] = explanation
            except ApiError as exc:
                st.error(f"Could not generate explanation: {exc.detail}")

    last_exp = st.session_state.get("last_explanation")
    if last_exp:
        st.divider()
        _render_explanation_details(last_exp)


if __name__ == "__main__":
    render()
