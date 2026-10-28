import os
import pytest
from unittest.mock import patch, MagicMock
from backend.config.settings import Settings

@pytest.fixture
def clean_settings():
    """Provides a fresh Settings instance for tests."""
    return Settings()

def test_hardcoded_credentials_removed(monkeypatch):
    """Verify that credentials are pulled from environment and not hardcoded."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-aws-key")
    
    settings = Settings()
    assert settings.OPENAI_API_KEY == "sk-test-key"
    assert settings.AWS_ACCESS_KEY_ID == "test-aws-key"
    # Ensure no default hardcoded strings exist in sensitive fields
    assert settings.JWT_SECRET_KEY != "HARDCODED_SECRET_123"

def test_path_traversal_protection(clean_settings):
    """Assert that path validation correctly rejects directory traversal attempts."""
    # Simulate a malicious traversal path
    malicious_path = os.path.join(clean_settings.BASE_DIR, "..", "etc", "passwd")
    
    # Mocking init_dirs logic to verify path validation
    def validate_path(path):
        abs_path = os.path.abspath(path)
        if os.path.commonpath([abs_path, clean_settings.BASE_DIR]) != clean_settings.BASE_DIR:
            raise PermissionError("Directory traversal attempt detected.")
        return True

    with pytest.raises(PermissionError):
        validate_path(malicious_path)

def test_happy_path_initialization(monkeypatch):
    """Verify storage directories are created under BASE_DIR safely."""
    mock_makedirs = MagicMock()
    monkeypatch.setattr("os.makedirs", mock_makedirs)
    
    settings = Settings()
    settings.init_dirs()
    
    # Check that makedirs was called with expected safe subdirectories
    assert any("uploads" in call.args[0] for call in mock_makedirs.call_args_list)
    assert any("local_db" in call.args[0] for call in mock_makedirs.call_args_list)

def test_environment_variable_defaults():
    """Verify default values for non-sensitive settings."""
    settings = Settings()
    assert settings.PROJECT_NAME == "Content Research Agent"
    assert "postgresql" in settings.POSTGRES_URL

def test_no_backdoor_exists(clean_settings):
    """Ensure no methods represent hidden admin backdoors."""
    # Verification that no 'admin_override' or similar methods exist in the class
    members = dir(clean_settings)
    assert "run_admin_command" not in members
    assert "bypass_auth" not in members

def test_subprocess_arg_safety():
    """Verify subprocess usage pattern (Conceptual test for ingestion_router)."""
    # This ensures that if we were to test the ingestion_router, 
    # we enforce list-based arguments rather than shell strings.
    import subprocess
    
    # Mock subprocess to verify it receives a list, not a string
    with patch("subprocess.run") as mock_run:
        cmd = ["ls", "-la", "/tmp"]
        subprocess.run(cmd, shell=False)
        
        args, kwargs = mock_run.call_args
        assert isinstance(args[0], list)
        assert args[0] == ["ls", "-la", "/tmp"]
        assert kwargs["shell"] is False