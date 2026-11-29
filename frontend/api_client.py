"""Centralized FastAPI HTTP client and UI styling helpers for LoanWise-AI frontend."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import requests
import streamlit as st

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
DEFAULT_BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")


class ApiError(RuntimeError):
    """Structured exception raised when a backend API request fails."""

    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"HTTP {status_code}: {detail}")


class LoanWiseApiClient:
    """HTTP client communicating with the LoanWise-AI FastAPI backend."""

    def __init__(self, base_url: Optional[str] = None, timeout: float = 15.0) -> None:
        resolved = base_url or os.getenv("BACKEND_URL", DEFAULT_BACKEND_URL)
        self.base_url = resolved.rstrip("/")
        self.timeout = timeout

    def _request(
        self,
        method: str,
        path: str,
        token: Optional[str] = None,
        json_body: Optional[dict[str, Any]] = None,
        params: Optional[dict[str, Any]] = None,
    ) -> Any:
        headers: dict[str, str] = {"Accept": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"

        url = f"{self.base_url}{path}"
        try:
            response = requests.request(
                method=method,
                url=url,
                headers=headers,
                json=json_body,
                params=params,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise ApiError(
                503,
                f"Cannot reach backend API at {self.base_url}. Ensure FastAPI is running.",
            ) from exc

        if response.status_code >= 400:
            detail = self._extract_error_detail(response)
            raise ApiError(response.status_code, detail)

        return response.json()

    @staticmethod
    def _extract_error_detail(response: requests.Response) -> str:
        try:
            payload = response.json()
        except ValueError:
            return response.text or "Unexpected backend error."

        detail = payload.get("detail")
        if isinstance(detail, list):
            messages = [
                f"{'.'.join(str(loc) for loc in item.get('loc', []))}: {item.get('msg', 'Invalid value')}"
                for item in detail
                if isinstance(item, dict)
            ]
            return "; ".join(messages) if messages else "Request validation failed."
        if isinstance(detail, str) and detail.strip():
            return detail
        return "Request failed."

    def health_check(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def signup(self, name: str, email: str, password: str) -> dict[str, Any]:
        return self._request(
            "POST",
            "/auth/signup",
            json_body={"name": name, "email": email, "password": password},
        )

    def login(self, email: str, password: str) -> dict[str, Any]:
        return self._request(
            "POST",
            "/auth/login",
            json_body={"email": email, "password": password},
        )

    def get_me(self, token: str) -> dict[str, Any]:
        return self._request("GET", "/auth/me", token=token)

    def predict(self, token: str, applicant_payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/predict", token=token, json_body=applicant_payload)

    def explain(
        self,
        token: str,
        prediction_id: Optional[int] = None,
        applicant_input: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        if prediction_id is not None:
            body: dict[str, Any] = {"prediction_id": int(prediction_id)}
        elif applicant_input is not None:
            body = {"applicant_input": applicant_input}
        else:
            raise ValueError("Provide either prediction_id or applicant_input.")
        return self._request("POST", "/explain", token=token, json_body=body)

    def get_history(self, token: str, limit: int = 20, offset: int = 0) -> dict[str, Any]:
        return self._request(
            "GET",
            "/history",
            token=token,
            params={"limit": limit, "offset": offset},
        )

    def get_history_detail(self, token: str, prediction_id: int) -> dict[str, Any]:
        return self._request("GET", f"/history/{int(prediction_id)}", token=token)

    def get_model_info(self) -> dict[str, Any]:
        return self._request("GET", "/model-info")


def get_api_client() -> LoanWiseApiClient:
    """Return a LoanWiseApiClient configured from session state or environment."""
    backend_url = st.session_state.get("backend_url") or DEFAULT_BACKEND_URL
    return LoanWiseApiClient(base_url=backend_url)


def apply_fintech_styles() -> None:
    """Inject custom fintech CSS from frontend/assets/styles.css into Streamlit."""
    css_path = ASSETS_DIR / "styles.css"
    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def init_session_state() -> None:
    """Initialize required Streamlit session state keys once."""
    defaults: dict[str, Any] = {
        "backend_url": DEFAULT_BACKEND_URL,
        "access_token": None,
        "current_user": None,
        "last_prediction": None,
        "last_applicant_input": None,
        "explain_prediction_id": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def logout_user() -> None:
    """Clear authenticated user session state and user-scoped cached views."""
    st.session_state["access_token"] = None
    st.session_state["current_user"] = None
    st.session_state["last_prediction"] = None
    st.session_state["last_applicant_input"] = None
    st.session_state["explain_prediction_id"] = None
    st.session_state["last_explained_id"] = None
    st.session_state["last_explanation"] = None
    st.session_state.pop("history_page", None)


def require_authenticated_token() -> Optional[str]:
    """Return active JWT token or show warning if session is unauthenticated."""
    token = st.session_state.get("access_token")
    if not token:
        st.warning("Please sign in from the main LoanWise-AI page to access this feature.")
        return None
    return str(token)
