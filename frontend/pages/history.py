"""Assessment History page for LoanWise-AI."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from frontend.api_client import (
    ApiError,
    get_api_client,
    require_authenticated_token,
)


def _set_explain_target(prediction_id: int) -> None:
    st.session_state["explain_prediction_id"] = int(prediction_id)
    st.session_state["last_explained_id"] = None


def render() -> None:
    """Render paginated assessment history and individual prediction detail inspector."""
    token = require_authenticated_token()
    if not token:
        return

    st.markdown(
        """
        <div class="lw-hero">
            <h2>Assessment History</h2>
            <p>Review your persisted loan eligibility assessments and inspect individual applicant records.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "history_page" not in st.session_state:
        st.session_state["history_page"] = 1

    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1.2, 1.0, 2.0])
    with ctrl_col1:
        page_size = int(st.selectbox("Records per page", [10, 20, 50], index=0))

    offset = (int(st.session_state["history_page"]) - 1) * page_size
    client = get_api_client()

    try:
        history_resp = client.get_history(token, limit=page_size, offset=offset)
    except ApiError as exc:
        st.error(f"Could not load assessment history: {exc.detail}")
        return

    total = int(history_resp.get("total", 0))
    items: list[dict[str, Any]] = history_resp.get("items", [])

    if total == 0:
        st.info("You have no saved loan assessments yet. Run one from **Eligibility Assessment**.")
        return

    total_pages = max(1, (total + page_size - 1) // page_size)
    if st.session_state["history_page"] > total_pages:
        st.session_state["history_page"] = total_pages

    with ctrl_col2:
        current_page = int(
            st.number_input(
                f"Page (of {total_pages})",
                min_value=1,
                max_value=total_pages,
                value=int(st.session_state["history_page"]),
                step=1,
            )
        )
        if current_page != st.session_state["history_page"]:
            st.session_state["history_page"] = current_page
            st.rerun()

    with ctrl_col3:
        start_idx = offset + 1 if items else 0
        end_idx = offset + len(items)
        st.markdown(f"<div style='padding-top: 1.9rem; color: #475569;'>Showing <b>{start_idx}–{end_idx}</b> of <b>{total}</b> records (newest first)</div>", unsafe_allow_html=True)

    history_df = pd.DataFrame(
        [
            {
                "Prediction ID": item["prediction_id"],
                "Decision": item["prediction"],
                "Approval Probability": (
                    f"{item['approval_probability'] * 100:.2f}%"
                    if item.get("approval_probability") is not None
                    else "N/A"
                ),
                "Created At (UTC)": str(item["created_at"])[:19].replace("T", " "),
            }
            for item in items
        ]
    )
    st.dataframe(history_df, width="stretch", hide_index=True)

    st.divider()
    st.subheader("Inspect Prediction Details")

    if items:
        id_options = [int(item["prediction_id"]) for item in items]
        selected_id = int(
            st.selectbox(
                "Select Prediction ID from current page",
                id_options,
                format_func=lambda pid: f"Prediction #{pid}",
            )
        )
        try:
            detail = client.get_history_detail(token, selected_id)
        except ApiError as exc:
            st.error(f"Could not load prediction #{selected_id}: {exc.detail}")
            return

        approved = detail.get("prediction") == "Approved"
        badge_cls = "lw-badge-approved" if approved else "lw-badge-rejected"
        prob = detail.get("approval_probability")
        prob_str = f"{prob * 100:.2f}%" if prob is not None else "N/A"

        info_col, input_col = st.columns([1.0, 1.5], gap="large")
        with info_col:
            st.markdown(
                f"""
                <div class="lw-card">
                    <div class="lw-kpi-label">Prediction #{detail.get('prediction_id')}</div>
                    <div style="margin: 0.45rem 0;">
                        <span class="{badge_cls}">{detail.get('prediction')}</span>
                    </div>
                    <p style="margin: 0.4rem 0 0 0;"><b>Probability:</b> {prob_str}</p>
                    <p style="margin: 0.2rem 0 0 0; color: #64748b; font-size: 0.85rem;">
                        {str(detail.get('created_at', ''))[:19].replace('T', ' ')} UTC
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(
                f"Load Prediction #{selected_id} for SHAP Explanation",
                key=f"prep_explain_{selected_id}",
                on_click=_set_explain_target,
                args=(selected_id,),
                width="stretch",
                type="primary",
            ):
                st.success(
                    f"Prediction #{selected_id} queued. Open **AI Explanations** in the sidebar to view SHAP attributions."
                )

        with input_col:
            st.markdown("**Submitted Applicant Features**")
            applicant_input = detail.get("applicant_input") or {}
            input_df = pd.DataFrame(
                [
                    {"Feature": key, "Value": "Null" if val is None else str(val)}
                    for key, val in applicant_input.items()
                ]
            )
            st.dataframe(input_df, width="stretch", hide_index=True)


if __name__ == "__main__":
    render()
