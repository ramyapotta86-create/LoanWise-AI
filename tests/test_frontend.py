"""Tests for LoanWise-AI frontend API client and Streamlit integration."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests
from streamlit.testing.v1 import AppTest

from frontend.api_client import ASSETS_DIR, ApiError, LoanWiseApiClient


def test_styles_css_and_frontend_imports() -> None:
    import plotly
    import streamlit as st

    assert hasattr(st, "navigation")
    assert plotly.__version__
    assert (ASSETS_DIR / "styles.css").exists()


def test_api_client_auth_headers_and_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def _fake_request(method, url, headers=None, json=None, params=None, timeout=None):
        calls.append((method, url, headers, json, params))
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"ok": True}
        return resp

    monkeypatch.setattr(requests, "request", _fake_request)
    client = LoanWiseApiClient(base_url="http://127.0.0.1:8000/")

    client.login("user@example.com", "StrongPass123!")
    client.predict("jwt-abc", {"Education": "Graduate"})
    client.explain("jwt-abc", prediction_id=7)
    client.get_history("jwt-abc", limit=10, offset=5)
    client.get_model_info()

    assert calls[0][0] == "POST" and calls[0][1] == "http://127.0.0.1:8000/auth/login"
    assert calls[1][2]["Authorization"] == "Bearer jwt-abc"
    assert calls[2][3] == {"prediction_id": 7}
    assert calls[3][4] == {"limit": 10, "offset": 5}
    assert calls[4][1] == "http://127.0.0.1:8000/model-info"


def test_api_client_error_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise_conn(*_args, **_kwargs):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(requests, "request", _raise_conn)
    client = LoanWiseApiClient(base_url="http://127.0.0.1:8000")
    with pytest.raises(ApiError) as exc_info:
        client.health_check()
    assert exc_info.value.status_code == 503

    def _validation_error(*_args, **_kwargs):
        resp = MagicMock()
        resp.status_code = 422
        resp.json.return_value = {"detail": [{"loc": ["body", "ApplicantIncome"], "msg": "must be >= 0"}]}
        return resp

    monkeypatch.setattr(requests, "request", _validation_error)
    with pytest.raises(ApiError) as exc_val:
        client.predict("jwt", {"ApplicantIncome": -1})
    assert exc_val.value.status_code == 422
    assert "ApplicantIncome" in exc_val.value.detail


def test_app_auth_portal_login_signup_and_logout(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_request(method, url, headers=None, json=None, params=None, timeout=None):
        resp = MagicMock()
        if url.endswith("/health"):
            resp.status_code = 200
            resp.json.return_value = {"status": "ok"}
        elif url.endswith("/auth/login"):
            if json and json.get("password") == "StrongPass123!":
                resp.status_code = 200
                resp.json.return_value = {"access_token": "tok-123", "token_type": "bearer", "expires_in_minutes": 60}
            else:
                resp.status_code = 401
                resp.json.return_value = {"detail": "Invalid email or password."}
        elif url.endswith("/auth/signup"):
            resp.status_code = 201
            resp.json.return_value = {"message": "User registered successfully.", "user": {"id": 1}}
        elif url.endswith("/auth/me"):
            resp.status_code = 200
            resp.json.return_value = {"id": 1, "name": "Ava Patel", "email": "ava@example.com"}
        else:
            resp.status_code = 200
            resp.json.return_value = {}
        return resp

    monkeypatch.setattr(requests, "request", _fake_request)

    app_path = Path(__file__).resolve().parents[1] / "frontend" / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=15)
    assert not at.exception
    assert at.session_state["access_token"] is None
    # Verify sidebar & portal markdown HTML blocks have no leading 4-space code-block indentation
    for md in list(at.sidebar.markdown) + list(at.markdown):
        if "<div" in md.value:
            assert "\n" not in md.value
            assert not md.value.startswith("    ")

    # Failed login displays error
    at.text_input[0].set_value("ava@example.com")
    at.text_input[1].set_value("wrong-pw")
    at.button[0].click().run(timeout=15)
    assert not at.exception
    assert any("Invalid email or password" in err.value for err in at.error)

    # Valid login stores JWT and routes to authenticated navigation
    at.text_input[0].set_value("ava@example.com")
    at.text_input[1].set_value("StrongPass123!")
    at.button[0].click().run(timeout=15)
    assert not at.exception
    assert at.session_state["access_token"] == "tok-123"
    assert at.session_state["current_user"]["name"] == "Ava Patel"

    # Verify sidebar profile popover, 4 navigation links, and absence of permanent sidebar Sign Out outside popover
    popovers = at.sidebar.get("popover")
    assert len(popovers) == 1
    assert popovers[0].proto.popover.label == "AP"
    popover_md = " ".join(m.value for m in popovers[0].markdown)
    assert "Ava Patel" in popover_md
    assert "ava@example.com" in popover_md
    assert [b.label for b in popovers[0].button] == ["Sign Out"]
    assert len(at.sidebar.page_link) == 4
    assert [pl.label for pl in at.sidebar.page_link] == [
        "Dashboard",
        "Eligibility Assessment",
        "AI Explanations",
        "Assessment History",
    ]
    # Verify Sign Out exists only inside the popover (sidebar has 1 button total)
    assert len(at.sidebar.button) == 1
    assert len({pl.proto.page_script_hash for pl in at.sidebar.page_link}) == 4

    # Populate user-scoped state, navigate to Eligibility Assessment, then Sign Out
    at.session_state["last_prediction"] = {"prediction_id": 10}
    at.session_state["last_applicant_input"] = {"ApplicantIncome": 5000.0}
    at.session_state["explain_prediction_id"] = 10
    at.session_state["last_explained_id"] = 10
    at.session_state["last_explanation"] = {"summary": "test"}
    at.session_state["history_page"] = 2

    elig_hash = next(
        h
        for h, info in at._registered_pages.items()
        if info.get("url_pathname") == "eligibility-assessment"
    )
    at._page_hash = elig_hash
    at.run(timeout=15)
    assert not at.exception
    assert any("Loan Eligibility Assessment" in m.value for m in at.markdown)

    # Sign out clears all auth/user state and redirects immediately to the auth portal
    at.sidebar.get("popover")[0].button[0].click().run(timeout=15)
    assert not at.exception
    assert not at.warning
    assert at.session_state["access_token"] is None
    assert at.session_state["current_user"] is None
    assert at.session_state["last_prediction"] is None
    assert at.session_state["last_applicant_input"] is None
    assert at.session_state["explain_prediction_id"] is None
    assert at.session_state["last_explained_id"] is None
    assert at.session_state["last_explanation"] is None
    assert "history_page" not in at.session_state
    assert [tab.label for tab in at.tabs] == ["Sign In", "Create Account"]
    assert len(at.sidebar.page_link) == 0
    assert len(at.sidebar.get("popover")) == 0
    assert not any("Loan Assessment Overview" in m.value for m in at.markdown)

    # Protected pages remain inaccessible while logged out
    at._page_hash = elig_hash
    at.run(timeout=15)
    assert not at.exception
    assert [tab.label for tab in at.tabs] == ["Sign In", "Create Account"]
    assert len(at.sidebar.page_link) == 0

    # Re-login restores full authenticated navigation
    at.text_input[0].set_value("ava@example.com")
    at.text_input[1].set_value("StrongPass123!")
    at.button[0].click().run(timeout=15)
    assert not at.exception
    assert at.session_state["access_token"] == "tok-123"
    assert [pl.label for pl in at.sidebar.page_link] == [
        "Dashboard",
        "Eligibility Assessment",
        "AI Explanations",
        "Assessment History",
    ]


def test_app_signup_validation_and_success(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_request(method, url, headers=None, json=None, params=None, timeout=None):
        resp = MagicMock()
        if url.endswith("/health"):
            resp.status_code = 200
            resp.json.return_value = {"status": "ok"}
        elif url.endswith("/auth/signup"):
            resp.status_code = 201
            resp.json.return_value = {"message": "User registered successfully.", "user": {"id": 1}}
        else:
            resp.status_code = 200
            resp.json.return_value = {}
        return resp

    monkeypatch.setattr(requests, "request", _fake_request)
    app_path = Path(__file__).resolve().parents[1] / "frontend" / "app.py"
    at = AppTest.from_file(str(app_path)).run(timeout=15)

    # Verify masked password fields, independent keys, autocomplete, and CSS polish
    login_pw = at.text_input[1].proto
    signup_pw = at.text_input[4].proto
    confirm_pw = at.text_input[5].proto
    assert login_pw.type == 1 and login_pw.autocomplete == "current-password"
    assert signup_pw.type == 1 and signup_pw.autocomplete == "new-password"
    assert confirm_pw.type == 1 and confirm_pw.autocomplete == "new-password"
    assert len({login_pw.id, signup_pw.id, confirm_pw.id}) == 3
    assert login_pw.form_id == "login_form"
    assert signup_pw.form_id == "signup_form"
    assert confirm_pw.form_id == "signup_form"

    css_text = (ASSETS_DIR / "styles.css").read_text(encoding="utf-8")
    assert '[data-testid="stTextInputRootElement"]' in css_text
    assert '[data-testid="InputInstructions"]' in css_text
    assert 'button[aria-label*="password" i]' in css_text
    assert "::-ms-reveal" in css_text

    # Mismatched passwords -> error
    at.text_input[2].set_value("Ava Patel")
    at.text_input[3].set_value("ava@example.com")
    at.text_input[4].set_value("StrongPass123!")
    at.text_input[5].set_value("Different123!")
    at.button[1].click().run(timeout=15)
    assert any("do not match" in err.value.lower() for err in at.error)

    # Matching passwords -> success
    at.text_input[5].set_value("StrongPass123!")
    at.button[1].click().run(timeout=15)
    assert not at.exception
    assert any("account created successfully" in s.value.lower() for s in at.success)


def test_dashboard_renders_live_metrics_and_empty_or_unavailable_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app_path = Path(__file__).resolve().parents[1] / "frontend" / "app.py"

    # Case 1: Populated history + loaded model info
    def _fake_populated(method, url, headers=None, json=None, params=None, timeout=None):
        resp = MagicMock()
        if url.endswith("/health"):
            resp.status_code = 200
            resp.json.return_value = {"status": "ok"}
        elif url.endswith("/auth/me"):
            resp.status_code = 200
            resp.json.return_value = {"id": 1, "name": "Ava Patel", "email": "ava@example.com"}
        elif "/history" in url:
            resp.status_code = 200
            resp.json.return_value = {
                "total": 2,
                "limit": 100,
                "offset": 0,
                "items": [
                    {
                        "prediction_id": 2,
                        "prediction": "Approved",
                        "approval_probability": 0.85,
                        "created_at": "2026-11-29T10:00:00+00:00",
                    },
                    {
                        "prediction_id": 1,
                        "prediction": "Rejected",
                        "approval_probability": 0.25,
                        "created_at": "2026-11-29T09:50:00+00:00",
                    },
                ],
            }
        elif url.endswith("/model-info"):
            resp.status_code = 200
            resp.json.return_value = {
                "model_loaded": True,
                "model_name": "Random Forest",
                "algorithm": "RandomForestClassifier",
                "supports_probability": True,
                "dataset_id": "altruistdelhite04/loan-prediction-problem-dataset",
                "dataset_version": "1",
                "target_column": "Loan_Status",
                "excluded_identifier": "Loan_ID",
                "validation_metrics": {"accuracy": 0.8374, "precision": 0.8283, "recall": 0.9647, "f1": 0.8913, "roc_auc": 0.8068},
                "cv_metrics": {"roc_auc": 0.7623},
                "top_shap_features": ["Credit_History", "Property_Area"],
                "selection_rationale": "Highest CV ROC-AUC.",
            }
        else:
            resp.status_code = 200
            resp.json.return_value = {}
        return resp

    monkeypatch.setattr(requests, "request", _fake_populated)
    at = AppTest.from_file(str(app_path))
    at.session_state["access_token"] = "tok-123"
    at.run(timeout=15)
    assert not at.exception
    assert len(at.dataframe) == 1
    all_md = " ".join(md.value for md in at.markdown)
    for expected_label in [
        "Total Assessments",
        "Approved",
        "Rejected",
        "Approval Rate",
        "Avg Probability",
        "Active Model",
        "Validation Accuracy",
        "Validation ROC-AUC",
        "5-Fold CV ROC-AUC",
    ]:
        assert expected_label in all_md

    # Verify Model Details & Technical Information expander and technical text are removed
    assert not any(exp.label == "Model Details & Technical Information" for exp in at.expander)
    assert "RandomForestClassifier" not in all_md
    assert "Top Global SHAP Drivers" not in all_md
    assert "Highest CV ROC-AUC" not in " ".join(c.value for c in at.caption)

    # Verify zero 4-space indented HTML lines in dashboard markdown
    for md in at.markdown:
        if "<div" in md.value:
            assert "\n" not in md.value
            assert not md.value.startswith("    ")

    # Case 2: Empty history + 503 model unavailable
    def _fake_empty_503(method, url, headers=None, json=None, params=None, timeout=None):
        resp = MagicMock()
        if url.endswith("/health"):
            resp.status_code = 200
            resp.json.return_value = {"status": "ok"}
        elif url.endswith("/auth/me"):
            resp.status_code = 200
            resp.json.return_value = {"id": 1, "name": "Ava Patel", "email": "ava@example.com"}
        elif "/history" in url:
            resp.status_code = 200
            resp.json.return_value = {"total": 0, "limit": 100, "offset": 0, "items": []}
        elif url.endswith("/model-info"):
            resp.status_code = 503
            resp.json.return_value = {"detail": "Model unavailable."}
        else:
            resp.status_code = 200
            resp.json.return_value = {}
        return resp

    monkeypatch.setattr(requests, "request", _fake_empty_503)
    at2 = AppTest.from_file(str(app_path))
    at2.session_state["access_token"] = "tok-123"
    at2.run(timeout=15)
    assert not at2.exception
    assert any("No loan assessments recorded yet" in info.value for info in at2.info)
    assert any("Model unavailable" in warn.value for warn in at2.warning)


def test_eligibility_page_prediction_and_error_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_payloads = []

    def _fake_predict_api(method, url, headers=None, json=None, params=None, timeout=None):
        resp = MagicMock()
        if url.endswith("/health"):
            resp.status_code = 200
            resp.json.return_value = {"status": "ok"}
        elif url.endswith("/auth/me"):
            resp.status_code = 200
            resp.json.return_value = {"id": 1, "name": "Ava Patel", "email": "ava@example.com"}
        elif url.endswith("/predict"):
            captured_payloads.append(json)
            if json and json.get("ApplicantIncome") == 0.0:
                resp.status_code = 503
                resp.json.return_value = {"detail": "Model unavailable."}
            else:
                resp.status_code = 200
                resp.json.return_value = {
                    "prediction_id": 42,
                    "prediction": "Approved",
                    "loan_status": "Y",
                    "approved": True,
                    "approval_probability": 0.87,
                    "message": "Loan application is predicted to be approved.",
                }
        else:
            resp.status_code = 200
            resp.json.return_value = {}
        return resp

    monkeypatch.setattr(requests, "request", _fake_predict_api)
    elig_path = Path(__file__).resolve().parents[1] / "frontend" / "pages" / "eligibility.py"
    at = AppTest.from_file(str(elig_path))
    at.session_state["access_token"] = "tok-123"
    at.run(timeout=15)
    assert not at.exception

    # Submit default valid Dataset 1 form
    at.button[0].click().run(timeout=15)
    assert not at.exception
    assert len(captured_payloads) == 1
    assert "Loan_ID" not in captured_payloads[0]
    assert set(captured_payloads[0].keys()) == {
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
    }
    assert at.session_state["last_prediction"]["prediction_id"] == 42
    assert at.session_state["explain_prediction_id"] == 42

    # Verify View AI Explanation action button & clean HTML blocks
    assert any("View AI Explanation" in b.label for b in at.button)
    for md in at.markdown:
        if "<div" in md.value:
            assert "\n" not in md.value
            assert not md.value.startswith("    ")

    # 503 error surfaces cleanly via st.error (ApplicantIncome is number_input[0])
    at.number_input[0].set_value(0.0)
    at.button[0].click().run(timeout=15)
    assert not at.exception
    assert any("Prediction failed" in err.value for err in at.error)


def test_explanations_page_renders_shap_drivers_and_handles_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    explain_calls = []

    def _fake_explain_api(method, url, headers=None, json=None, params=None, timeout=None):
        resp = MagicMock()
        if "/history" in url:
            resp.status_code = 200
            resp.json.return_value = {
                "total": 1,
                "limit": 50,
                "offset": 0,
                "items": [
                    {
                        "prediction_id": 42,
                        "prediction": "Approved",
                        "approval_probability": 0.87,
                        "created_at": "2026-11-29T10:00:00+00:00",
                    }
                ],
            }
        elif url.endswith("/explain"):
            explain_calls.append(json)
            if json == {"prediction_id": 42}:
                resp.status_code = 200
                resp.json.return_value = {
                    "prediction_id": 42,
                    "explainer_type": "TreeExplainer",
                    "prediction": "Approved",
                    "loan_status": "Y",
                    "approved": True,
                    "approval_probability": 0.87,
                    "base_value": 0.684,
                    "positive_contributions": [
                        {"feature": "Credit_History", "transformed_value": 1.0, "shap_value": 0.15, "direction": "positive"}
                    ],
                    "negative_contributions": [
                        {"feature": "LoanAmount", "transformed_value": 140.0, "shap_value": -0.02, "direction": "negative"}
                    ],
                    "all_contributions": [
                        {"feature": "Credit_History", "transformed_value": 1.0, "shap_value": 0.15, "direction": "positive"},
                        {"feature": "LoanAmount", "transformed_value": 140.0, "shap_value": -0.02, "direction": "negative"},
                    ],
                    "summary": "Predicted 'Approved'. Top factors increasing approval score: Credit_History (+0.150).",
                    "disclaimer": "SHAP attributions do not establish causal relationships.",
                }
            else:
                resp.status_code = 400
                resp.json.return_value = {"detail": "Unsupported model type."}
        else:
            resp.status_code = 200
            resp.json.return_value = {}
        return resp

    monkeypatch.setattr(requests, "request", _fake_explain_api)
    exp_path = Path(__file__).resolve().parents[1] / "frontend" / "pages" / "explanations.py"
    at = AppTest.from_file(str(exp_path))
    at.session_state["access_token"] = "tok-123"
    at.session_state["explain_prediction_id"] = 42
    at.run(timeout=15)

    assert not at.exception
    assert explain_calls[0] == {"prediction_id": 42}
    assert len(at.dataframe) == 2
    assert any("causal" in md.value.lower() for md in at.markdown)

    # Custom input returning 400 surfaces cleanly
    at.button[1].click().run(timeout=15)
    assert not at.exception
    assert any("Could not generate explanation" in err.value for err in at.error)


def test_history_page_renders_records_detail_and_error_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fake_history_api(method, url, headers=None, json=None, params=None, timeout=None):
        resp = MagicMock()
        if url.endswith("/history"):
            resp.status_code = 200
            resp.json.return_value = {
                "total": 1,
                "limit": 10,
                "offset": 0,
                "items": [
                    {
                        "prediction_id": 15,
                        "prediction": "Approved",
                        "approval_probability": 0.91,
                        "created_at": "2026-11-29T10:05:00+00:00",
                    }
                ],
            }
        elif url.endswith("/history/15"):
            resp.status_code = 200
            resp.json.return_value = {
                "prediction_id": 15,
                "prediction": "Approved",
                "approval_probability": 0.91,
                "created_at": "2026-11-29T10:05:00+00:00",
                "applicant_input": {
                    "Gender": "Male",
                    "Married": "Yes",
                    "Education": "Graduate",
                    "ApplicantIncome": 6000.0,
                    "Credit_History": 1.0,
                    "Property_Area": "Semiurban",
                },
            }
        else:
            resp.status_code = 200
            resp.json.return_value = {}
        return resp

    monkeypatch.setattr(requests, "request", _fake_history_api)
    hist_path = Path(__file__).resolve().parents[1] / "frontend" / "pages" / "history.py"
    at = AppTest.from_file(str(hist_path))
    at.session_state["access_token"] = "tok-123"
    at.run(timeout=15)

    assert not at.exception
    assert len(at.dataframe) == 2  # history summary table + applicant input detail table

    # Click "Load Prediction #15 for SHAP Explanation"
    at.button[0].click().run(timeout=15)
    assert not at.exception
    assert at.session_state["explain_prediction_id"] == 15
    assert any("queued" in s.value.lower() for s in at.success)

    # Empty state
    def _fake_empty(method, url, headers=None, json=None, params=None, timeout=None):
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"total": 0, "limit": 10, "offset": 0, "items": []}
        return resp

    monkeypatch.setattr(requests, "request", _fake_empty)
    at2 = AppTest.from_file(str(hist_path))
    at2.session_state["access_token"] = "tok-123"
    at2.run(timeout=15)
    assert not at2.exception
    assert any("no saved loan assessments" in info.value.lower() for info in at2.info)


def test_frontend_api_client_end_to_end_with_actual_backend_and_ml(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify LoanWiseApiClient end-to-end against real FastAPI, SQLite, ML model, and SHAP."""
    from fastapi.testclient import TestClient
    from sqlalchemy.orm import sessionmaker

    from backend.database import Base, create_db_engine, get_db
    from backend.main import app
    from backend.services.explanation import clear_explanation_cache
    from backend.services.prediction import clear_model_cache

    db_file = tmp_path / "test_fe_be_e2e.db"
    test_engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    Base.metadata.create_all(bind=test_engine)
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=test_engine, future=True)

    def _override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    monkeypatch.setattr("backend.main.init_db", lambda: None)
    app.dependency_overrides[get_db] = _override_get_db
    clear_model_cache()
    clear_explanation_cache()

    try:
        with TestClient(app) as test_client:
            def _bridge_request(method, url, headers=None, json=None, params=None, timeout=None):
                path = url.replace("http://127.0.0.1:8000", "")
                return test_client.request(method=method, url=path, headers=headers, json=json, params=params)

            monkeypatch.setattr(requests, "request", _bridge_request)
            api = LoanWiseApiClient(base_url="http://127.0.0.1:8000")

            assert api.health_check()["status"] == "ok"
            api.signup("E2E User", "e2e@example.com", "StrongPass123!")
            token = api.login("e2e@example.com", "StrongPass123!")["access_token"]
            assert api.get_me(token)["email"] == "e2e@example.com"

            model_info = api.get_model_info()
            assert model_info["model_loaded"] is True
            assert model_info["algorithm"] == "RandomForestClassifier"

            applicant = {
                "Gender": "Male",
                "Married": "Yes",
                "Dependents": "1",
                "Education": "Graduate",
                "Self_Employed": "No",
                "ApplicantIncome": 5500.0,
                "CoapplicantIncome": 1800.0,
                "LoanAmount": 140.0,
                "Loan_Amount_Term": 360.0,
                "Credit_History": 1.0,
                "Property_Area": "Semiurban",
            }
            pred = api.predict(token, applicant)
            pid = pred["prediction_id"]
            assert pred["prediction"] in {"Approved", "Rejected"}
            assert 0.0 <= pred["approval_probability"] <= 1.0

            exp = api.explain(token, prediction_id=pid)
            assert exp["prediction_id"] == pid
            assert exp["explainer_type"] == "TreeExplainer"
            assert len(exp["all_contributions"]) > 0

            hist = api.get_history(token)
            assert hist["total"] == 1
            assert hist["items"][0]["prediction_id"] == pid

            detail = api.get_history_detail(token, pid)
            assert detail["applicant_input"]["Property_Area"] == "Semiurban"
    finally:
        clear_model_cache()
        clear_explanation_cache()
        app.dependency_overrides.clear()
        test_engine.dispose()
