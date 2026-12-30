"""The API module imports, and its app carries the security headers and CORS list."""

import importlib
import sys

import pytest
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient

MODULE = "src.api.prediction_api"
DASHBOARD_ORIGINS = ["http://localhost:8050", "http://127.0.0.1:8050"]


@pytest.fixture
def api(monkeypatch):
    """Import the module afresh with the default configuration, ignoring any local .env."""
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.delenv("API_CORS_ORIGINS", raising=False)
    monkeypatch.delitem(sys.modules, MODULE, raising=False)
    return importlib.import_module(MODULE)


def test_responses_carry_security_headers(api):
    response = TestClient(api.app).get("/")

    assert response.status_code == 200
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["Referrer-Policy"] == "no-referrer"


def test_cors_allows_only_the_dashboard_origins(api):
    cors = [m for m in api.app.user_middleware if m.cls is CORSMiddleware]

    assert len(cors) == 1
    assert cors[0].kwargs["allow_origins"] == DASHBOARD_ORIGINS
    assert cors[0].kwargs["allow_credentials"] is False
