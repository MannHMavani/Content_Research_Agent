from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from urllib.parse import parse_qs, urlencode, urlparse
from unittest.mock import AsyncMock, MagicMock

import jwt
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend.config.settings import Settings, settings
from backend.routers import auth_router
import main as app_main


def _make_jwt(
    workspace_id: int | None = 1,
    user_id: int = 1,
    exp_delta: timedelta = timedelta(hours=1),
) -> str:
    payload = {
        "id": user_id,
        "email": f"user{user_id}@example.com",
        "exp": datetime.now(timezone.utc) + exp_delta,
    }
    if workspace_id is not None:
        payload["workspace_id"] = workspace_id
    return jwt.encode(payload, settings.JWT_SECRET_KEY, algorithm="HS256")


def _get_set_cookie_headers(response) -> list[str]:
    return response.headers.get_list("set-cookie")


def _find_cookie_header(response, name: str) -> str | None:
    prefix = f"{name}="
    for header in _get_set_cookie_headers(response):
        if header.startswith(prefix):
            return header
    return None


def test_cors_allows_configured_origin_and_rejects_unknown_origin():
    client = TestClient(app_main.app)

    allowed = client.options(
        "/auth/me",
        headers={
            "Origin": "https://app.example.com",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "Authorization, Content-Type",
        },
    )
    assert allowed.status_code == 200
    assert allowed.headers.get("access-control-allow-origin") == "https://app.example.com"
    assert allowed.headers.get("access-control-allow-credentials") == "true"

    rejected = client.options(
        "/auth/me",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "GET",
        },
    )
    allow_origin = rejected.headers.get("access-control-allow-origin")
    assert allow_origin not in ("https://evil.example", "*")


def test_get_current_user_rejects_query_param_token():
    client = TestClient(app_main.app)
    valid_token = _make_jwt(workspace_id=1)

    resp = client.get(f"/tools/conversations?token={valid_token}")
    assert resp.status_code == 401


def test_auth_login_sets_oauth_state_cookie_and_passes_state_param(monkeypatch):
    monkeypatch.setattr(settings, "WORKOS_CLIENT_ID", "client_test_123")
    monkeypatch.setattr(settings, "WORKOS_API_KEY", "sk_test_123")

    captured = {}

    def fake_get_authorization_url(*, redirect_uri, provider, state=None):
        captured["redirect_uri"] = redirect_uri
        captured["provider"] = provider
        captured["state"] = state
        params = {"redirect_uri": redirect_uri, "provider": provider}
        if state is not None:
            params["state"] = state
        return f"https://api.workos.com/user_management/authorize?{urlencode(params)}"

    monkeypatch.setattr(
        auth_router.workos_client.user_management,
        "get_authorization_url",
        fake_get_authorization_url,
    )

    client = TestClient(app_main.app)
    resp = client.get("/auth/login", follow_redirects=False)

    assert resp.status_code in (302, 307)
    location = resp.headers.get("location", "")
    query = parse_qs(urlparse(location).query)
    assert "state" in query and len(query["state"][0]) >= 32
    assert captured["state"] == query["state"][0]

    state_cookie = _find_cookie_header(resp, "oauth_state")
    assert state_cookie is not None
    cookie_lower = state_cookie.lower()
    assert f"oauth_state={captured['state']}".lower() in cookie_lower
    assert "httponly" in cookie_lower
    assert "samesite=lax" in cookie_lower
    assert "max-age=600" in cookie_lower


@pytest.mark.parametrize(
    "query_string,cookie_value",
    [
        ("code=abc", None),
        ("code=abc&state=wrong", "expected"),
        ("code=abc&state=expected", None),
        ("code=abc&state=%C3%A9%C3%A9%C3%A9", "expected"),
    ],
)
def test_auth_callback_rejects_missing_or_mismatched_state(
    monkeypatch, query_string, cookie_value
):
    auth_mock = MagicMock()
    monkeypatch.setattr(
        auth_router.workos_client.user_management,
        "authenticate_with_code",
        auth_mock,
    )

    client = TestClient(app_main.app)
    if cookie_value is not None:
        client.cookies.set("oauth_state", cookie_value)

    resp = client.get(f"/auth/callback?{query_string}", follow_redirects=False)

    assert resp.status_code == 400
    auth_mock.assert_not_called()

    cleared_cookie = _find_cookie_header(resp, "oauth_state")
    assert cleared_cookie is not None
    assert "max-age=0" in cleared_cookie.lower()


def test_auth_callback_sets_secure_flag_when_configured(monkeypatch):
    monkeypatch.setattr(settings, "COOKIE_SECURE", True)

    fake_access_token = jwt.encode(
        {"sid": "workos_sess_123"},
        "test-workos-access-token-signing-secret-32b",
        algorithm="HS256",
    )
    fake_auth_response = SimpleNamespace(
        user=SimpleNamespace(
            id="user_workos_1",
            email="alice@example.com",
            first_name="Alice",
            last_name="Smith",
        ),
        access_token=fake_access_token,
    )
    monkeypatch.setattr(
        auth_router.workos_client.user_management,
        "authenticate_with_code",
        MagicMock(return_value=fake_auth_response),
    )
    monkeypatch.setattr(
        auth_router,
        "get_or_create_user",
        AsyncMock(
            return_value=SimpleNamespace(
                id=42,
                email="alice@example.com",
                first_name="Alice",
                last_name="Smith",
            )
        ),
    )
    monkeypatch.setattr(
        auth_router,
        "get_user_workspace",
        AsyncMock(return_value=SimpleNamespace(id=7)),
    )

    client = TestClient(app_main.app)
    client.cookies.set("oauth_state", "matching-state-value")

    resp = client.get(
        "/auth/callback?code=valid_code&state=matching-state-value",
        follow_redirects=False,
    )

    assert resp.status_code in (302, 307)
    assert resp.headers.get("location") == "/"

    session_cookie = _find_cookie_header(resp, "session_token")
    assert session_cookie is not None
    session_lower = session_cookie.lower()
    assert "httponly" in session_lower
    assert "samesite=lax" in session_lower
    assert "secure" in session_lower

    state_cookie = _find_cookie_header(resp, "oauth_state")
    assert state_cookie is not None
    state_lower = state_cookie.lower()
    assert "max-age=0" in state_lower
    assert "httponly" in state_lower
    assert "samesite=lax" in state_lower
    assert "secure" in state_lower


def test_websocket_rejects_unauthenticated_with_1008():
    client = TestClient(app_main.app)

    # Missing session cookie
    with pytest.raises(WebSocketDisconnect) as exc_missing:
        with client.websocket_connect("/tools/ws/chat"):
            pass
    assert exc_missing.value.code == 1008

    # Expired JWT
    expired_client = TestClient(app_main.app)
    expired_client.cookies.set(
        "session_token", _make_jwt(workspace_id=1, exp_delta=timedelta(minutes=-5))
    )
    with pytest.raises(WebSocketDisconnect) as exc_expired:
        with expired_client.websocket_connect("/tools/ws/chat"):
            pass
    assert exc_expired.value.code == 1008

    # Invalid JWT
    invalid_client = TestClient(app_main.app)
    invalid_client.cookies.set("session_token", "not-a-valid-jwt")
    with pytest.raises(WebSocketDisconnect) as exc_invalid:
        with invalid_client.websocket_connect("/tools/ws/chat"):
            pass
    assert exc_invalid.value.code == 1008


def test_websocket_missing_workspace_id_still_closes_with_4001():
    client = TestClient(app_main.app)
    client.cookies.set("session_token", _make_jwt(workspace_id=None))

    with client.websocket_connect("/tools/ws/chat") as ws:
        with pytest.raises(WebSocketDisconnect) as exc_info:
            ws.receive_json()
    assert exc_info.value.code == 4001


def test_auth_logout_sets_cookie_flags_on_delete(monkeypatch):
    monkeypatch.setattr(settings, "COOKIE_SECURE", True)
    client = TestClient(app_main.app)

    resp = client.get("/auth/logout", follow_redirects=False)
    assert resp.status_code == 303
    session_cookie = _find_cookie_header(resp, "session_token")
    assert session_cookie is not None
    session_lower = session_cookie.lower()
    assert "max-age=0" in session_lower
    assert "httponly" in session_lower
    assert "samesite=lax" in session_lower
    assert "secure" in session_lower


def test_settings_rejects_wildcard_allowed_origins(monkeypatch):
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://app.example.com, *")
    candidate = Settings()
    with pytest.raises(RuntimeError):
        candidate.validate_secrets()


def test_settings_defaults_and_cookie_secure_derivation(monkeypatch):
    monkeypatch.delenv("ALLOWED_ORIGINS", raising=False)
    monkeypatch.delenv("COOKIE_SECURE", raising=False)
    monkeypatch.setenv("WORKOS_REDIRECT_URI", "https://app.example.com/auth/callback")

    https_settings = Settings()
    assert https_settings.ALLOWED_ORIGINS == [
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ]
    assert https_settings.COOKIE_SECURE is True

    monkeypatch.setenv("WORKOS_REDIRECT_URI", "http://localhost:8000/auth/callback")
    http_settings = Settings()
    assert http_settings.COOKIE_SECURE is False

    monkeypatch.setenv("WORKOS_REDIRECT_URI", "https://app.example.com/auth/callback")
    monkeypatch.setenv("COOKIE_SECURE", "false")
    override_false = Settings()
    assert override_false.COOKIE_SECURE is False

    monkeypatch.setenv("WORKOS_REDIRECT_URI", "http://localhost:8000/auth/callback")
    monkeypatch.setenv("COOKIE_SECURE", "true")
    override_true = Settings()
    assert override_true.COOKIE_SECURE is True


def test_settings_parse_bool_fails_closed(monkeypatch):
    for truthy in ("1", "true", "TRUE", "yes", "on"):
        monkeypatch.setenv("COOKIE_SECURE", truthy)
        assert Settings().COOKIE_SECURE is True

    for falsy in ("0", "false", "FALSE", "no", "off"):
        monkeypatch.setenv("COOKIE_SECURE", falsy)
        assert Settings().COOKIE_SECURE is False

    for invalid in ("treu", "maybe", "2"):
        monkeypatch.setenv("COOKIE_SECURE", invalid)
        with pytest.raises(ValueError):
            Settings()
