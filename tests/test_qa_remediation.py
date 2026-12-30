import asyncio
import json
import math
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import jwt
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

import main as app_main
from backend.agent import nodes
from backend.config.settings import settings
from backend.routers import auth_router, chat_router, ingestion_router
from backend.services import auto_titling, deduplication, ingestion
from backend.services.extractors import github_extractor, youtube_extractor
from backend.services.multimodal import audio_processor, image_processor
from backend.services.progress_manager import IngestionProgressManager
from backend.utils.dependencies import get_current_user, parse_workspace_id

ROOT = Path(__file__).resolve().parents[1]


def _make_jwt(payload: dict) -> str:
    return jwt.encode(payload, settings.JWT_SECRET_KEY, algorithm="HS256")


def test_parse_workspace_id_rejects_invalid_values():
    for bad in [None, "", "abc", "0", "-1", 0, -5, True, False, 1.5]:
        with pytest.raises(ValueError):
            parse_workspace_id({"workspace_id": bad})
    assert parse_workspace_id({"workspace_id": 4}) == 4
    assert parse_workspace_id({"workspace_id": "12"}) == 12


def test_auth_me_bearer_and_workspace_validation():
    client = TestClient(app_main.app)

    good_tok = _make_jwt({"id": 1, "email": "a@b.com", "workspace_id": 7})
    r_bearer = client.get("/auth/me", headers={"Authorization": f"Bearer {good_tok}"})
    assert r_bearer.status_code == 200
    assert r_bearer.json()["workspace_id"] == 7

    bad_tok = _make_jwt({"id": 1, "email": "a@b.com", "workspace_id": "abc"})
    client.cookies.set("session_token", bad_tok)
    assert client.get("/auth/me").status_code == 401
    assert client.get("/tools/conversations").status_code == 401

    no_ws_tok = _make_jwt({"id": 1, "email": "a@b.com"})
    client.cookies.set("session_token", no_ws_tok)
    assert client.get("/auth/me").status_code == 401


def test_auth_logout_blocks_cross_site_get_and_allows_post():
    client = TestClient(app_main.app, follow_redirects=False)
    assert client.get("/auth/logout", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert client.get("/auth/logout", headers={"Sec-Fetch-Site": "same-origin"}).status_code == 303
    assert client.post("/auth/logout").status_code == 303


def test_auth_callback_missing_code_returns_400_not_422():
    client = TestClient(app_main.app)
    client.cookies.set("oauth_state", "goodstate")
    resp = client.get("/auth/callback?error=access_denied&state=goodstate")
    assert resp.status_code == 400
    assert "cancelled" in resp.json()["message"].lower()


def test_security_headers_present_on_home():
    client = TestClient(app_main.app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.headers.get("x-content-type-options") == "nosniff"
    assert resp.headers.get("x-frame-options") == "DENY"
    assert resp.headers.get("referrer-policy") == "strict-origin-when-cross-origin"


def test_api_models_reject_whitespace_and_overlong_inputs():
    client = TestClient(app_main.app)
    app_main.app.dependency_overrides[get_current_user] = lambda: {"user_id": 1, "workspace_id": 1}
    try:
        for ep in [
            "/tools/chat",
            "/tools/summarize",
            "/tools/compare",
            "/tools/extract",
            "/tools/insight",
            "/tools/deep-research",
        ]:
            assert client.post(ep, json={"message": "   "}).status_code == 422

        assert client.post("/tools/conversations", json={"title": "A" * 201}).status_code == 422
        assert client.put("/tools/conversations/1", json={"title": "   "}).status_code == 422
        assert client.put("/tools/conversations/1", json={"title": "B" * 201}).status_code == 422
    finally:
        app_main.app.dependency_overrides.pop(get_current_user, None)


def test_reset_endpoint_scopes_to_conversation_id(monkeypatch):
    client = TestClient(app_main.app)
    app_main.app.dependency_overrides[get_current_user] = lambda: {"user_id": 1, "workspace_id": 3}
    reset_mock = AsyncMock()
    monkeypatch.setattr(ingestion_router, "verify_conversation_owner", AsyncMock(return_value=True))
    monkeypatch.setattr(ingestion_router, "reset_database", reset_mock)
    try:
        r = client.post("/ingestion/reset?conversation_id=42")
        assert r.status_code == 200
        reset_mock.assert_awaited_once_with(3, conversation_id=42)

        r0 = client.post("/ingestion/reset?conversation_id=0")
        assert r0.status_code == 200 or r0.status_code == 403
        # conversation_id=0 must NOT be treated as falsy workspace reset
        for call in reset_mock.await_args_list:
            assert call.args != (3,) or call.kwargs.get("conversation_id") is not None
    finally:
        app_main.app.dependency_overrides.pop(get_current_user, None)


def test_delete_file_rejects_ambiguous_basename_and_allows_double_dot(monkeypatch):
    client = TestClient(app_main.app)
    app_main.app.dependency_overrides[get_current_user] = lambda: {"user_id": 1, "workspace_id": 1}
    monkeypatch.setattr(
        ingestion_router,
        "get_document_paths_for_file",
        AsyncMock(return_value=[
            "/tmp/uploads/ws_1/slotA/report.pdf",
            "/tmp/uploads/ws_1/slotB/report.pdf",
        ]),
    )
    delete_mock = AsyncMock(return_value=1)
    monkeypatch.setattr(ingestion_router, "delete_document_chunks", delete_mock)
    try:
        r_conflict = client.delete("/ingestion/file", params={"filename": "report.pdf"})
        assert r_conflict.status_code == 409
        delete_mock.assert_not_awaited()

        monkeypatch.setattr(
            ingestion_router,
            "get_document_paths_for_file",
            AsyncMock(return_value=[]),
        )
        monkeypatch.setattr(ingestion_router, "delete_document_chunks", AsyncMock(return_value=0))
        r_dots = client.delete("/ingestion/file", params={"filename": "my..notes.pdf"})
        assert r_dots.status_code == 404  # passes filename validation (not 400)
    finally:
        app_main.app.dependency_overrides.pop(get_current_user, None)


def test_upload_rejects_empty_file(monkeypatch):
    client = TestClient(app_main.app)
    app_main.app.dependency_overrides[get_current_user] = lambda: {"user_id": 1, "workspace_id": 1}
    try:
        r = client.post(
            "/ingestion/upload",
            files={"file": ("empty.txt", b"", "text/plain")},
        )
        assert r.status_code == 400
        assert "empty" in r.json()["message"].lower()
    finally:
        app_main.app.dependency_overrides.pop(get_current_user, None)


def test_sse_terminal_event_names_match_frontend(monkeypatch):
    client = TestClient(app_main.app)
    app_main.app.dependency_overrides[get_current_user] = lambda: {"user_id": 1, "workspace_id": 1}
    try:
        monkeypatch.setattr(
            ingestion_router,
            "get_document_task",
            AsyncMock(return_value={"id": 10, "status": "COMPLETED", "chunks_processed": 5}),
        )
        r_ok = client.get("/ingestion/stream/10")
        assert r_ok.status_code == 200
        assert "event: complete\n" in r_ok.text

        monkeypatch.setattr(
            ingestion_router,
            "get_document_task",
            AsyncMock(return_value={"id": 11, "status": "FAILED", "error_message": "boom"}),
        )
        r_fail = client.get("/ingestion/stream/11")
        assert r_fail.status_code == 200
        assert "event: error\n" in r_fail.text
    finally:
        app_main.app.dependency_overrides.pop(get_current_user, None)


def test_ws_rejects_malformed_json_non_dict_whitespace_and_bad_conv_id(monkeypatch):
    from backend.utils.dependencies import get_current_user_ws

    client = TestClient(app_main.app)
    app_main.app.dependency_overrides[get_current_user_ws] = lambda: {"workspace_id": 1}
    try:
        with client.websocket_connect("/tools/ws/chat") as ws:
            ws.send_text("{bad json")
            assert ws.receive_json()["type"] == "error"

            ws.send_json(["not", "a", "dict"])
            assert ws.receive_json()["type"] == "error"

            ws.send_json({"message": "   "})
            assert ws.receive_json()["type"] == "error"

            ws.send_json({"message": "hello", "conversation_id": "abc"})
            assert ws.receive_json()["type"] == "error"

            ws.send_json({"message": "hello", "conversation_id": 0})
            assert ws.receive_json()["type"] == "error"
    finally:
        app_main.app.dependency_overrides.pop(get_current_user_ws, None)


def test_ws_extract_chunk_text_handles_list_blocks():
    chunk = MagicMock()
    chunk.content = [{"type": "text", "text": "Hello "}, "world!"]
    assert chat_router._extract_chunk_text(chunk) == "Hello world!"
    assert chat_router._extract_chunk_text(MagicMock(content=None)) == ""


def test_url_canonicalization_and_extractor_validation_strict():
    assert deduplication.normalize_canonical_url("https://evil-github.com/a/b") == "https://evil-github.com/a/b"
    assert deduplication.normalize_canonical_url("https://not-youtu.be.example.com/xyz") == "https://not-youtu.be.example.com/xyz"
    assert deduplication.normalize_canonical_url("https://youtu.be/dQw4w9WgXcQ/extra") == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    assert deduplication.normalize_canonical_url("https://www.youtube.com/embed/dQw4w9WgXcQ") == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    assert deduplication.normalize_canonical_url("https://github.com/owner/repo.git/tree/main") == "https://github.com/owner/repo"

    with pytest.raises(Exception):
        youtube_extractor.extract_youtube_video_id("https://evil.com/?v=dQw4w9WgXcQ")
    assert youtube_extractor.extract_youtube_video_id("https://youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    with pytest.raises(Exception):
        github_extractor.parse_github_repo("https://evil.com/github.com/owner/repo")
    with pytest.raises(Exception):
        github_extractor.parse_github_repo("https://github.com/../secret")
    assert github_extractor.parse_github_repo("https://github.com/tiangolo/fastapi.git") == ("tiangolo", "fastapi")


def test_audio_chunks_handles_null_text():
    res = {"text": None, "segments": [{"start": 1.0, "text": None}, {"start": 2.0, "text": " ok "}]}
    chunks = audio_processor._chunks_from_whisper_result(res, "/tmp/a.mp3", "a.mp3", 10.0)
    assert len(chunks) == 1
    assert "ok" in chunks[0]["content"]

    res_empty = {"text": None, "segments": []}
    assert audio_processor._chunks_from_whisper_result(res_empty, "/tmp/a.mp3", "a.mp3", 10.0) == []


def test_image_processor_rejects_corrupt_image(tmp_path):
    bad_img = tmp_path / "corrupt.png"
    bad_img.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="Invalid or corrupted image"):
        image_processor.process_image_file(str(bad_img))


def test_agent_helpers_dedup_json_and_history():
    # H-14: distinct chunks sharing long (>90 char) headers must NOT collapse
    long_hdr = "Source: very_long_video_recording_name_2026.mp4 (Video Segment at 00:00, Media URL: /storage/uploads/ws_1/abc12345/very_long_video_recording_name_2026.mp4)"
    d1 = f"{long_hdr}\nContent: First transcript excerpt discussing pricing."
    d2 = f"{long_hdr}\nContent: Second frame description with architecture diagram."
    packed = nodes.budget_and_deduplicate_evidence([d1, d2], max_chars=7500)
    assert "First transcript excerpt" in packed
    assert "Second frame description" in packed

    # M-14: nested JSON & '}' inside strings parse cleanly
    resp = MagicMock(content='<think>reasoning {foo}</think> Here is result: {"outer": {"a": 1}, "note": "brace } ok"} trailing')
    assert nodes.parse_llm_json(resp) == {"outer": {"a": 1}, "note": "brace } ok"}

    # H-10: chat history bounded to max_chars
    msgs = [HumanMessage(content="x" * 2000), AIMessage(content="y" * 2000), HumanMessage(content="latest q")]
    hist = nodes._format_bounded_chat_history(msgs, max_messages=8, max_chars=1200)
    assert len(hist) <= 1300
    assert "latest q" in hist


@pytest.mark.asyncio
async def test_auto_titling_preserves_custom_title_starting_with_new_chat(monkeypatch):
    monkeypatch.setattr(
        auto_titling,
        "get_conversation",
        AsyncMock(return_value={"id": 1, "title": "New Chat for Q4 Budget"}),
    )
    rename_mock = AsyncMock()
    monkeypatch.setattr(auto_titling, "rename_conversation", rename_mock)
    assert await auto_titling.maybe_auto_title_conversation(1, 1, "hello") is None
    rename_mock.assert_not_awaited()


def test_prepare_markdown_text_preserves_multiple_fenced_blocks():
    runner = f"""
    const assert = require('node:assert/strict');
    const fs = require('node:fs');
    const src = fs.readFileSync({json.dumps(str(ROOT / "frontend" / "script.js"))}, 'utf8');
    function extractFn(name) {{
        const start = src.indexOf('function ' + name + '(');
        assert.ok(start >= 0);
        let depth = 0, inBody = false;
        for (let i = start; i < src.length; i++) {{
            if (src[i] === '{{') {{ depth++; inBody = true; }}
            else if (src[i] === '}}') {{ depth--; if (inBody && depth === 0) return src.slice(start, i + 1); }}
        }}
        throw new Error('unterminated');
    }}
    eval(extractFn('sanitizeUrl'));
    eval(extractFn('prepareMarkdownText'));

    const multi = "```python\\nprint(1)\\n```\\n\\nMiddle prose\\n\\n```js\\nconsole.log(2)\\n```";
    const out = prepareMarkdownText(multi);
    assert.ok(out.startsWith("```python"), "must not strip first fence: " + out);
    assert.ok(out.includes("Middle prose"));
    assert.ok(out.endsWith("```"), "must not strip last fence: " + out);
    console.log("OK");
    """
    proc = subprocess.run(["node", "-e", runner], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "OK"
