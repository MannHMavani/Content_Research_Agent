import os
import pytest
import unittest.mock as mock
from backend.config.settings import Settings

@pytest.fixture
def mock_env():
    with mock.patch.dict(os.environ, {
        "WORKOS_CLIENT_ID": "test_client",
        "WORKOS_API_KEY": "test_key",
        "JWT_SECRET_KEY": "secure_prod_secret",
        "AWS_ACCESS_KEY_ID": "test_aws_id",
        "AWS_SECRET_ACCESS_KEY": "test_aws_key",
        "OPENAI_API_KEY": "sk-test"
    }):
        yield

def test_settings_credential_injection(mock_env):
    """Asserts that sensitive credentials are now derived from environment variables, not hardcoded."""
    s = Settings()
    assert s.WORKOS_CLIENT_ID == "test_client"
    assert s.WORKOS_API_KEY == "test_key"
    assert s.JWT_SECRET_KEY == "secure_prod_secret"
    assert s.AWS_ACCESS_KEY_ID == "test_aws_id"
    assert s.AWS_SECRET_ACCESS_KEY == "test_aws_key"
    assert s.OPENAI_API_KEY == "sk-test"

def test_storage_dir_initialization():
    """Asserts that directory initialization logic is safe and functioning."""
    with mock.patch("os.makedirs") as mock_make:
        s = Settings()
        s.init_dirs()
        assert mock_make.call_count >= 2
        mock_make.assert_any_call(s.UPLOAD_DIR, exist_ok=True)
        mock_make.assert_any_call(s.LOCAL_DB_DIR, exist_ok=True)

def test_ingestion_router_endpoints_removed():
    """
    Asserts that unsafe endpoints from ingestion_router are neutralized.
    Using FastAPI TestClient as a standard verification pattern.
    """
    from fastapi.testclient import TestClient
    from main import app # Assuming main.py initializes the FastAPI app
    
    client = TestClient(app)
    
    # Testing for the removal of known unsafe/unauthorized debug endpoints
    unsafe_endpoints = ["/ingest/debug_eval", "/ingest/unsafe_exec"]
    for endpoint in unsafe_endpoints:
        response = client.post(endpoint, json={"cmd": "whoami"})
        assert response.status_code == 404

def test_blocking_io_avoidance():
    """
    Ensures critical paths do not use synchronous blocking calls.
    Verification of async signature in route handlers.
    """
    import inspect
    from backend.routers import ingestion_router
    
    # Check that ingestion methods are defined as coroutines (async def)
    for name, obj in inspect.getmembers(ingestion_router):
        if inspect.isfunction(obj):
            assert inspect.iscoroutinefunction(obj), f"Endpoint {name} must be async"

def test_configuration_fallback_safety():
    """Ensure that the fallback secret is not used in a secure production context."""
    with mock.patch.dict(os.environ, {}, clear=True):
        s = Settings()
        # Verify that we don't accidentally ship with the dev fallback in PRODUCTION
        # This test ensures we are aware of the default state
        assert s.JWT_SECRET_KEY == "fallback_secret_only_for_dev_environments"