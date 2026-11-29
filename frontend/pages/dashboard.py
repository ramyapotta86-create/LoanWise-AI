"""Dashboard page for LoanWise-AI displaying live portfolio analytics and model summary."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import (
    ApiError,
    get_api_client,
    require_authenticated_token,
)


def _render_html(markup: str) -> None:
    """Render static HTML safely without CommonMark 4-space code-block parsing."""
    compact = " ".join(part.strip() for part in markup.splitlines() if part.strip())
    st.markdown(compact, unsafe_allow_html=True)


def _kpi_card(label: str, value: str, sub: str = "") -> None:
    safe_label = html.escape(label)
    safe_value = html.escape(value)
    sub_html = f'<div class="lw-kpi-sub">{html.escape(sub)}</div>' if sub else ""
    _render_html(
        f"""
        <div class="lw-card">
            <div class="lw-kpi-label">{safe_label}</div>
            <div class="lw-kpi-value">{safe_value}</div>
            {sub_html}
        </div>
        """
    )


def _render_analytics_charts(items: list[dict[str, Any]], approved_cnt: int, rejected_cnt: int) -> None:
    """Render live approval/rejection mix and chronological approval probability trend."""
    chart_left, chart_right = st.columns([1.0, 1.35], gap="large")

    with chart_left:
        with st.container(border=True):
            counts_df = pd.DataFrame(
                [
                    {"Decision": "Approved", "Count": approved_cnt},
                    {"Decision": "Rejected", "Count": rejected_cnt},
                ]
            )
            fig_mix = px.pie(
                counts_df,
                names="Decision",
                values="Count",
                hole=0.58,
                color="Decision",
                color_discrete_map={"Approved": "#047857", "Rejected": "#B91C1C"},
                title="Approval vs. Rejection Mix",
            )
            fig_mix.update_traces(textposition="inside", textinfo="value+percent")
            fig_mix.update_layout(
                margin=dict(t=46, b=12, l=12, r=12),
                height=300,
                legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#0B1F3A"),
            )
            st.plotly_chart(fig_mix, width="stretch")

    with chart_right:
        with st.container(border=True):
            trend_rows = [
                {
                    "Assessment": f"#{item['prediction_id']}",
                    "Approval Probability (%)": round(float(item["approval_probability"]) * 100.0, 2),
                    "Decision": item["prediction"],
                }
                for item in reversed(items)
                if item.get("approval_probability") is not None
            ]
            if len(trend_rows) >= 2:
                trend_df = pd.DataFrame(trend_rows)
                fig_trend = go.Figure()
                fig_trend.add_trace(
                    go.Scatter(
                        x=trend_df["Assessment"],
                        y=trend_df["Approval Probability (%)"],
                        mode="lines+markers",
                        line=dict(color="#0D9488", width=2.5),
                        marker=dict(
                            size=8,
                            color=[
                                "#047857" if d == "Approved" else "#B91C1C"
                                for d in trend_df["Decision"]
                            ],
                        ),
                        hovertemplate="<b>%{x}</b><br>Approval Probability: %{y:.1f}%<extra></extra>",
                    )
                )
                fig_trend.update_layout(
                    title="Approval Probability Trend (Chronological)",
                    yaxis=dict(range=[0, 105], title="Probability (%)", gridcolor="#E2E8F0"),
                    xaxis=dict(title="Assessment ID", showgrid=False),
                    height=300,
                    margin=dict(t=46, b=36, l=42, r=16),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#0B1F3A"),
                )
                st.plotly_chart(fig_trend, width="stretch")
            else:
                st.markdown("**Approval Probability Trend**")
                st.info(
                    "At least two assessments with probability scores are needed to plot a historical trend."
                )


def render() -> None:
    """Render the live LoanWise-AI Dashboard from /history and /model-info."""
    token = require_authenticated_token()
    if not token:
        return

    user = st.session_state.get("current_user") or {}
    safe_user_name = html.escape(str(user.get("name", "Analyst")))

    _render_html(
        f"""
        <div class="lw-page-header">
            <div class="lw-eyebrow">LoanWise AI Workspace</div>
            <h1>Portfolio &amp; Risk Dashboard</h1>
            <p>Welcome back, {safe_user_name}. Review your loan assessment portfolio, decision analytics, and active model status.</p>
        </div>
        """
    )

    client = get_api_client()

    with st.spinner("Loading portfolio metrics..."):
        history_data = None
        try:
            history_data = client.get_history(token, limit=100, offset=0)
        except ApiError as exc:
            st.error(f"Could not load assessment history: {exc.detail}")

        model_info = None
        model_error: str | None = None
        try:
            model_info = client.get_model_info()
        except ApiError as exc:
            model_error = exc.detail

    # --- 1. Loan Assessment Overview (Visual Priority) ---
    _render_html('<div class="lw-section-heading">Loan Assessment Overview</div>')
    if history_data is not None:
        total = int(history_data.get("total", 0))
        items: list[dict[str, Any]] = history_data.get("items", [])
        approved_cnt = sum(1 for item in items if item.get("prediction") == "Approved")
        rejected_cnt = sum(1 for item in items if item.get("prediction") == "Rejected")
        probs = [
            float(item["approval_probability"])
            for item in items
            if item.get("approval_probability") is not None
        ]

        approval_rate_str = f"{(approved_cnt / len(items) * 100):.1f}%" if items else "—"
        avg_prob_str = f"{(sum(probs) / len(probs) * 100):.1f}%" if probs else "—"

        k1, k2, k3, k4, k5 = st.columns(5, gap="small")
        with k1:
            _kpi_card("Total Assessments", str(total))
        with k2:
            _kpi_card("Approved", str(approved_cnt))
        with k3:
            _kpi_card("Rejected", str(rejected_cnt))
        with k4:
            _kpi_card("Approval Rate", approval_rate_str)
        with k5:
            _kpi_card("Avg Probability", avg_prob_str)

        if not items:
            st.info(
                "No loan assessments recorded yet. Open **Eligibility Assessment** in the sidebar to run your first prediction."
            )
        else:
            if total > len(items):
                st.caption(
                    f"Analytics below reflect your {len(items)} most recent assessments out of {total} total."
                )

            _render_analytics_charts(items, approved_cnt, rejected_cnt)

            _render_html('<div class="lw-section-heading">Recent Assessment History</div>')
            with st.container(border=True):
                recent_df = pd.DataFrame(
                    [
                        {
                            "Prediction ID": f"#{item['prediction_id']}",
                            "Decision": item["prediction"],
                            "Approval Probability": (
                                round(float(item["approval_probability"]) * 100.0, 1)
                                if item.get("approval_probability") is not None
                                else None
                            ),
                            "Assessed At (UTC)": str(item["created_at"])[:19].replace("T", " "),
                        }
                        for item in items[:10]
                    ]
                )
                st.dataframe(
                    recent_df,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Approval Probability": st.column_config.ProgressColumn(
                            "Approval Probability",
                            format="%.1f%%",
                            min_value=0.0,
                            max_value=100.0,
                        )
                    },
                )

    st.divider()

    # --- 2. Compact Model Performance Section ---
    _render_html('<div class="lw-section-heading">Model Performance</div>')
    if model_error is not None:
        st.warning(f"Model information unavailable: {model_error}")
    elif model_info is not None:
        val_metrics = model_info.get("validation_metrics") or {}
        cv_metrics = model_info.get("cv_metrics") or {}

        m1, m2, m3, m4 = st.columns(4, gap="small")
        with m1:
            _kpi_card("Active Model", str(model_info.get("model_name", "Unknown")))
        with m2:
            acc = val_metrics.get("accuracy")
            _kpi_card("Validation Accuracy", f"{acc * 100:.2f}%" if acc is not None else "N/A")
        with m3:
            roc = val_metrics.get("roc_auc")
            _kpi_card("Validation ROC-AUC", f"{roc:.4f}" if roc is not None else "N/A")
        with m4:
            cv_roc = cv_metrics.get("roc_auc")
            _kpi_card("5-Fold CV ROC-AUC", f"{cv_roc:.4f}" if cv_roc is not None else "N/A")


if __name__ == "__main__":
    render()
