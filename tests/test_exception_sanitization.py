import logging
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import jwt
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import main as app_main
from backend.config.settings import settings
from backend.database import database
from backend.routers import auth_router, chat_router, ingestion_router
from backend.services import ingestion

SECRET_ERR = "SECRET_DB_PASSWORD=/etc/secrets"


def _make_jwt(workspace_id: int = 1, user_id: int = 1) -> str:
    payload = {
        "id": user_id,
        "email": f"user{user_id}@example.com",
        "workspace_id": workspace_id,
        "exp": datetime.now(timezone.utc) + timedelta(hours=1),
    }
    return jwt.encode(payload, settings.JWT_SECRET_KEY, algorithm="HS256")


def _auth_client(workspace_id: int = 1) -> TestClient:
    client = TestClient(app_main.app)
    client.cookies.set("session_token", _make_jwt(workspace_id=workspace_id))
    return client


def test_chat_endpoint_hides_internal_exception(monkeypatch, caplog):
    monkeypatch.setattr(
        chat_router.research_agent,
        "ainvoke",
        AsyncMock(side_effect=RuntimeError(SECRET_ERR)),
    )

    client = _auth_client(workspace_id=1)
    with caplog.at_level(logging.ERROR):
        resp = client.post("/tools/chat", json={"message": "hello"})

    assert resp.status_code == 500
    assert "SECRET_DB_PASSWORD" not in resp.text
    assert "/etc/secrets" not in resp.text
    assert resp.json()["message"] == "Failed to process request."
    assert any(SECRET_ERR in rec.getMessage() or (rec.exc_text and SECRET_ERR in rec.exc_text) for rec in caplog.records)


def test_websocket_chat_hides_internal_exception(monkeypatch, caplog):
    async def failing_astream(*args, **kwargs):
        raise RuntimeError(SECRET_ERR)
        yield  # pragma: no cover

    monkeypatch.setattr(chat_router.research_agent, "astream_events", failing_astream)

    client = _auth_client(workspace_id=1)
    with caplog.at_level(logging.ERROR):
        with client.websocket_connect("/tools/ws/chat") as ws:
            ws.send_json({"message": "hello"})
            start_msg = ws.receive_json()
            assert start_msg == {"type": "start"}
            err_msg = ws.receive_json()

    assert err_msg == {
        "type": "error",
        "message": "An internal error occurred while processing your request.",
    }
    assert "SECRET_DB_PASSWORD" not in str(err_msg)
    assert "/etc/secrets" not in str(err_msg)
    assert any(SECRET_ERR in rec.getMessage() or (rec.exc_text and SECRET_ERR in rec.exc_text) for rec in caplog.records)


def test_ingestion_endpoints_hide_internal_exceptions(tmp_path, monkeypatch):
    storage_dir = tmp_path / "storage"
    upload_dir = storage_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "STORAGE_DIR", str(storage_dir))
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(upload_dir))

    client = _auth_client(workspace_id=1)

    # 1. POST /ingestion/paste
    monkeypatch.setattr(ingestion_router, "check_content_duplicate", AsyncMock(return_value=None))
    monkeypatch.setattr(
        ingestion_router,
        "create_document_task",
        AsyncMock(side_effect=RuntimeError(SECRET_ERR)),
    )
    paste_resp = client.post(
        "/ingestion/paste",
        json={"text": "some text", "filename": "note"},
    )
    assert paste_resp.status_code == 500
    assert "SECRET_DB_PASSWORD" not in paste_resp.text
    assert "/etc/secrets" not in paste_resp.text

    # 2. POST /ingestion/reset
    monkeypatch.setattr(
        ingestion_router,
        "reset_database",
        AsyncMock(side_effect=RuntimeError(SECRET_ERR)),
    )
    reset_resp = client.post("/ingestion/reset")
    assert reset_resp.status_code == 500
    assert "SECRET_DB_PASSWORD" not in reset_resp.text
    assert "/etc/secrets" not in reset_resp.text

    # 3. DELETE /ingestion/file
    monkeypatch.setattr(
        ingestion_router,
        "get_document_paths_for_file",
        AsyncMock(side_effect=RuntimeError(SECRET_ERR)),
    )
    delete_resp = client.delete("/ingestion/file", params={"filename": "report.pdf"})
    assert delete_resp.status_code == 500
    assert "SECRET_DB_PASSWORD" not in delete_resp.text
    assert "/etc/secrets" not in delete_resp.text

    # 4. GET /ingestion/files/1
    monkeypatch.setattr(
        ingestion_router,
        "verify_conversation_owner",
        AsyncMock(return_value=True),
    )
    monkeypatch.setattr(
        ingestion_router,
        "get_files_for_workspace",
        AsyncMock(side_effect=RuntimeError(SECRET_ERR)),
    )
    files_resp = client.get("/ingestion/files/1")
    assert files_resp.status_code == 500
    assert "SECRET_DB_PASSWORD" not in files_resp.text
    assert "/etc/secrets" not in files_resp.text


def test_auth_callback_hides_internal_exception(monkeypatch, caplog):
    monkeypatch.setattr(settings, "COOKIE_SECURE", True)
    monkeypatch.setattr(
        auth_router.workos_client.user_management,
        "authenticate_with_code",
        MagicMock(side_effect=RuntimeError(SECRET_ERR)),
    )

    client = TestClient(app_main.app)
    client.cookies.set("oauth_state", "matching-state")

    with caplog.at_level(logging.ERROR):
        resp = client.get(
            "/auth/callback?code=abc&state=matching-state",
            follow_redirects=False,
        )

    assert resp.status_code == 400
    assert resp.json()["message"] == "Authentication failed."
    assert "SECRET_DB_PASSWORD" not in resp.text
    assert "/etc/secrets" not in resp.text
    assert any(SECRET_ERR in rec.getMessage() or (rec.exc_text and SECRET_ERR in rec.exc_text) for rec in caplog.records)

    cleared_cookie = next(
        (h for h in resp.headers.get_list("set-cookie") if h.startswith("oauth_state=")),
        None,
    )
    assert cleared_cookie is not None
    cleared_lower = cleared_cookie.lower()
    assert "max-age=0" in cleared_lower
    assert "httponly" in cleared_lower
    assert "samesite=lax" in cleared_lower
    assert "secure" in cleared_lower


def test_auth_callback_reraises_http_exception(monkeypatch):
    monkeypatch.setattr(
        auth_router.workos_client.user_management,
        "authenticate_with_code",
        MagicMock(side_effect=HTTPException(status_code=403, detail="Account disabled.")),
    )

    client = TestClient(app_main.app)
    client.cookies.set("oauth_state", "matching-state")

    resp = client.get(
        "/auth/callback?code=abc&state=matching-state",
        follow_redirects=False,
    )

    assert resp.status_code == 403
    assert resp.json()["message"] == "Account disabled."


@pytest.mark.asyncio
async def test_background_ingestion_failure_hides_internal_exception(monkeypatch, caplog):
    update_status_mock = AsyncMock()
    publish_mock = AsyncMock()

    monkeypatch.setattr(database, "update_document_task_status", update_status_mock)
    monkeypatch.setattr(ingestion.progress_manager, "publish", publish_mock)
    monkeypatch.setattr(
        ingestion,
        "process_document",
        AsyncMock(side_effect=RuntimeError(SECRET_ERR)),
    )

    with caplog.at_level(logging.ERROR):
        await ingestion.process_document_background(
            task_id=77,
            file_path="/tmp/fake.pdf",
            workspace_id=1,
            conversation_id=2,
        )

    # Verify update_document_task_status received sanitized error_message
    failed_db_calls = [
        call for call in update_status_mock.await_args_list
        if call.kwargs.get("status") == "FAILED"
    ]
    assert len(failed_db_calls) == 1
    assert failed_db_calls[0].kwargs.get("error_message") == "Document processing failed."
    assert "SECRET_DB_PASSWORD" not in repr(update_status_mock.await_args_list)
    assert "/etc/secrets" not in repr(update_status_mock.await_args_list)

    # Verify progress_manager.publish received sanitized error_message and message
    failed_publish_calls = [
        call for call in publish_mock.await_args_list
        if call.kwargs.get("status") == "FAILED"
    ]
    assert len(failed_publish_calls) == 1
    assert failed_publish_calls[0].kwargs.get("error_message") == "Document processing failed."
    assert "SECRET_DB_PASSWORD" not in repr(publish_mock.await_args_list)
    assert "/etc/secrets" not in repr(publish_mock.await_args_list)

    assert any(SECRET_ERR in rec.getMessage() or (rec.exc_text and SECRET_ERR in rec.exc_text) for rec in caplog.records)


@pytest.mark.asyncio
async def test_github_extractor_hides_internal_exception(monkeypatch, caplog):
    from backend.services.extractors import github_extractor

    fake_client = AsyncMock()
    fake_client.get.side_effect = RuntimeError(SECRET_ERR)
    fake_cm = AsyncMock()
    fake_cm.__aenter__.return_value = fake_client
    fake_cm.__aexit__.return_value = False
    monkeypatch.setattr(github_extractor.httpx, "AsyncClient", lambda **kwargs: fake_cm)

    with caplog.at_level(logging.WARNING):
        with pytest.raises(HTTPException) as exc_info:
            await github_extractor.extract_github_repo_docs("https://github.com/octocat/hello-world")

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == "Failed to connect to GitHub."
    assert "SECRET_DB_PASSWORD" not in exc_info.value.detail
    assert "/etc/secrets" not in exc_info.value.detail
    assert any(
        rec.levelno == logging.WARNING
        and "octocat/hello-world" in rec.getMessage()
        and SECRET_ERR in rec.getMessage()
        for rec in caplog.records
    )
