"""LoanWise-AI Streamlit Application Entry Point."""

from __future__ import annotations

import base64
import html
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from frontend.api_client import (
    ApiError,
    apply_fintech_styles,
    get_api_client,
    init_session_state,
    logout_user,
)
from frontend.pages import dashboard, eligibility, explanations, history

_BRAND_LOGO_SVG = """<svg width="36" height="36" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg"><rect width="36" height="36" rx="9" fill="#0B1F3A"/><path d="M10 24V17M16 24V12M22 24V15" stroke="#0D9488" stroke-width="2.6" stroke-linecap="round"/><path d="M9 14L16 9L26 14" stroke="#FFFFFF" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/></svg>"""
_BRAND_LOGO_B64 = base64.b64encode(_BRAND_LOGO_SVG.encode("utf-8")).decode("ascii")
_BRAND_LOGO_IMG = (
    f'<img src="data:image/svg+xml;base64,{_BRAND_LOGO_B64}" '
    f'width="36" height="36" alt="LoanWise AI Logo" '
    f'style="display:block;flex-shrink:0;border-radius:9px;" />'
)


def _render_html(markup: str) -> None:
    """Render static HTML without CommonMark 4-space indented code-block parsing."""
    compact = " ".join(part.strip() for part in markup.splitlines() if part.strip())
    st.markdown(compact, unsafe_allow_html=True)

st.set_page_config(
    page_title="LoanWise AI | Credit Risk & Explainability",
    page_icon=":material/account_balance:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _initials(name: str) -> str:
    parts = [part[0].upper() for part in name.strip().split() if part]
    if not parts:
        return "U"
    return "".join(parts[:2])


def _sync_current_user() -> None:
    """Verify stored JWT token via /auth/me when user profile is not yet cached."""
    token = st.session_state.get("access_token")
    if not token or st.session_state.get("current_user") is not None:
        return
    try:
        user = get_api_client().get_me(token)
        st.session_state["current_user"] = user
    except ApiError as exc:
        if exc.status_code == 401:
            logout_user()


def _check_backend_health() -> tuple[bool, str]:
    try:
        health = get_api_client().health_check()
        if health.get("status") == "ok":
            return True, "API Online"
        return False, "Unexpected API Status"
    except ApiError as exc:
        return False, exc.detail


def _render_sidebar(
    pages: list[st.Page] | None = None,
    auth_page: st.Page | None = None,
) -> None:
    """Render sidebar: top brand + profile popover, main navigation, bottom API status."""
    with st.sidebar:
        user = st.session_state.get("current_user")
        if user:
            top_left, top_right = st.columns([2.55, 1.25], vertical_alignment="center")
            with top_left:
                _render_html(
                    f"""
                    <div class="lw-brand-box">
                        {_BRAND_LOGO_IMG}
                        <div>
                            <div class="lw-brand-title">LoanWise AI</div>
                            <div class="lw-brand-sub">Credit Risk &amp; XAI</div>
                        </div>
                    </div>
                    """
                )
            with top_right:
                safe_name = html.escape(str(user.get("name", "User")))
                safe_email = html.escape(str(user.get("email", "")))
                avatar_text = html.escape(_initials(str(user.get("name", "User"))))
                with st.popover(
                    avatar_text,
                    key="profile_menu_popover",
                    help=f"Account: {user.get('name', 'User')}",
                ):
                    _render_html(
                        f"""
                        <div class="lw-user-card" style="margin-bottom:0;">
                            <div class="lw-user-avatar">{avatar_text}</div>
                            <div>
                                <div class="lw-user-name">{safe_name}</div>
                                <div class="lw-user-email">{safe_email}</div>
                            </div>
                        </div>
                        """
                    )
                    st.divider()
                    if st.button(
                        "Sign Out",
                        key="sign_out_button",
                        icon=":material/logout:",
                        width="stretch",
                        type="secondary",
                    ):
                        logout_user()
                        if auth_page is not None:
                            st.switch_page(auth_page)
                        else:
                            st.rerun()
        else:
            _render_html(
                f"""
                <div class="lw-brand-box">
                    {_BRAND_LOGO_IMG}
                    <div>
                        <div class="lw-brand-title">LoanWise AI</div>
                        <div class="lw-brand-sub">Credit Risk &amp; Explainability</div>
                    </div>
                </div>
                """
            )

        st.divider()

        if pages:
            _render_html('<div class="lw-nav-section-label">Workspace</div>')
            for page in pages:
                st.page_link(page, width="stretch")
            st.divider()

        is_online, status_msg = _check_backend_health()
        pill_cls = "lw-status-online" if is_online else "lw-status-offline"
        dot_cls = "lw-dot-online" if is_online else "lw-dot-offline"
        pill_text = "API Connected" if is_online else "API Offline"
        _render_html(
            f"""
            <div class="lw-status-pill {pill_cls}">
                <span class="lw-dot {dot_cls}"></span>
                <span>{pill_text}</span>
            </div>
            """
        )

        with st.expander("Connection Settings", expanded=False):
            new_url = st.text_input(
                "Backend URL",
                value=st.session_state["backend_url"],
                key="backend_url_input",
            ).strip()
            if new_url and new_url != st.session_state["backend_url"]:
                st.session_state["backend_url"] = new_url.rstrip("/")
            if is_online:
                st.caption(f"Healthy endpoint: `{st.session_state['backend_url']}`")
            else:
                st.error(status_msg)


def _render_auth_portal() -> None:
    """Render enterprise fintech Sign In / Registration portal."""
    _render_html(
        """
        <div class="lw-page-header">
            <div class="lw-eyebrow">LoanWise AI Platform</div>
            <h1>Explainable Loan Eligibility &amp; Risk Assessment</h1>
            <p>Sign in to evaluate applicant eligibility, inspect SHAP attributions, and audit assessment records.</p>
        </div>
        """
    )

    col_info, col_auth = st.columns([1.1, 1.0], gap="large")

    with col_info:
        _render_html(
            """
            <div class="lw-card">
                <div class="lw-kpi-label">Platform Capabilities</div>
                <div class="lw-feature-item">
                    <div class="lw-feature-marker"></div>
                    <div>
                        <div class="lw-feature-title">Validated ML Risk Scoring</div>
                        <div class="lw-feature-desc">Real-time loan eligibility predictions powered by our trained classification pipeline and approval probability estimates.</div>
                    </div>
                </div>
                <div class="lw-feature-item">
                    <div class="lw-feature-marker"></div>
                    <div>
                        <div class="lw-feature-title">SHAP Feature Explainability</div>
                        <div class="lw-feature-desc">Transparent positive and negative feature attributions computed directly from the active model for every decision.</div>
                    </div>
                </div>
                <div class="lw-feature-item">
                    <div class="lw-feature-marker"></div>
                    <div>
                        <div class="lw-feature-title">Auditable Assessment History</div>
                        <div class="lw-feature-desc">User-scoped SQLite persistence with paginated records, input inspection, and one-click explanation lookup.</div>
                    </div>
                </div>
            </div>
            """
        )

    with col_auth:
        with st.container(border=True):
            login_tab, signup_tab = st.tabs(["Sign In", "Create Account"])

            with login_tab:
                with st.form("login_form", border=False, enter_to_submit=True):
                    email = st.text_input(
                        "Email Address",
                        key="login_email",
                        autocomplete="email",
                        placeholder="analyst@loanwise.ai",
                    )
                    password = st.text_input(
                        "Password",
                        key="login_password",
                        type="password",
                        autocomplete="current-password",
                        placeholder="Enter your password",
                    )
                    submitted = st.form_submit_button(
                        "Sign In",
                        icon=":material/login:",
                        width="stretch",
                        type="primary",
                    )

                if submitted:
                    if not email.strip() or not password:
                        st.error("Please enter both email and password.")
                    else:
                        try:
                            client = get_api_client()
                            token_data = client.login(email.strip(), password)
                            token = token_data["access_token"]
                            user_data = client.get_me(token)
                            st.session_state["access_token"] = token
                            st.session_state["current_user"] = user_data
                            st.rerun()
                        except ApiError as exc:
                            st.error(exc.detail)

            with signup_tab:
                with st.form("signup_form", border=False, enter_to_submit=True):
                    name = st.text_input(
                        "Full Name",
                        key="signup_name",
                        autocomplete="name",
                        placeholder="Ava Patel",
                    )
                    signup_email = st.text_input(
                        "Email Address",
                        key="signup_email",
                        autocomplete="email",
                        placeholder="ava@loanwise.ai",
                    )
                    signup_password = st.text_input(
                        "Password (min 8 characters)",
                        key="signup_password",
                        type="password",
                        autocomplete="new-password",
                        placeholder="Create a strong password",
                    )
                    confirm_password = st.text_input(
                        "Confirm Password",
                        key="signup_confirm_password",
                        type="password",
                        autocomplete="new-password",
                        placeholder="Re-enter your password",
                    )
                    signup_submitted = st.form_submit_button(
                        "Create Account",
                        icon=":material/person_add:",
                        width="stretch",
                        type="primary",
                    )

                if signup_submitted:
                    if not name.strip() or not signup_email.strip() or not signup_password:
                        st.error("All registration fields are required.")
                    elif signup_password != confirm_password:
                        st.error("Passwords do not match.")
                    else:
                        try:
                            client = get_api_client()
                            client.signup(name.strip(), signup_email.strip(), signup_password)
                            st.success("Account created successfully. Please sign in using the Sign In tab.")
                        except ApiError as exc:
                            st.error(exc.detail)


def main() -> None:
    """Run the LoanWise-AI Streamlit application."""
    init_session_state()
    apply_fintech_styles()
    _sync_current_user()

    is_authenticated = bool(
        st.session_state.get("access_token") and st.session_state.get("current_user")
    )

    if not is_authenticated:
        auth_page = st.Page(
            _render_auth_portal,
            title="Sign In",
            icon=":material/lock:",
            url_path="auth",
            default=True,
        )
        selected_page = st.navigation([auth_page], position="hidden")
        _render_sidebar(pages=None)
        selected_page.run()
        return

    dashboard_page = st.Page(
        dashboard.render,
        title="Dashboard",
        icon=":material/dashboard:",
        url_path="overview",
        default=True,
    )
    workspace_pages = [
        dashboard_page,
        st.Page(
            eligibility.render,
            title="Eligibility Assessment",
            icon=":material/assignment:",
            url_path="eligibility-assessment",
        ),
        st.Page(
            explanations.render,
            title="AI Explanations",
            icon=":material/psychology:",
            url_path="ai-explanations",
        ),
        st.Page(
            history.render,
            title="Assessment History",
            icon=":material/history:",
            url_path="assessment-history",
        ),
    ]
    auth_redirect_page = st.Page(
        _render_auth_portal,
        title="Sign In",
        icon=":material/lock:",
        url_path="auth",
        default=False,
    )
    selected_page = st.navigation([*workspace_pages, auth_redirect_page], position="hidden")
    if selected_page is auth_redirect_page:
        st.switch_page(dashboard_page)
    _render_sidebar(pages=workspace_pages, auth_page=auth_redirect_page)
    selected_page.run()


if __name__ == "__main__":
    main()
