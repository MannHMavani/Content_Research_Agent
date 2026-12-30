import io
import os
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import jwt
import pytest
from fastapi.testclient import TestClient

import main as app_main
from backend.config.settings import settings
from backend.database import database
from backend.routers import ingestion_router
from backend.services import ingestion


def _make_jwt(workspace_id: int = 1, user_id: int = 1) -> str:
    payload = {
        "id": user_id,
        "email": f"user{user_id}@example.com",
        "workspace_id": workspace_id,
        "exp": datetime.now(timezone.utc) + timedelta(hours=1),
    }
    return jwt.encode(payload, settings.JWT_SECRET_KEY, algorithm="HS256")


def _client_with_ws(workspace_id: int = 1) -> TestClient:
    client = TestClient(app_main.app)
    client.cookies.set("session_token", _make_jwt(workspace_id=workspace_id))
    return client


@pytest.fixture
def isolated_storage(tmp_path, monkeypatch):
    storage_dir = tmp_path / "storage"
    upload_dir = storage_dir / "uploads"
    frames_dir = storage_dir / "extracted_frames"
    local_db_dir = storage_dir / "local_db"

    for d in (upload_dir, frames_dir, local_db_dir):
        d.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(settings, "STORAGE_DIR", str(storage_dir))
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(upload_dir))
    monkeypatch.setattr(settings, "LOCAL_DB_DIR", str(local_db_dir))

    return {
        "tmp_path": tmp_path,
        "storage_dir": storage_dir,
        "upload_dir": upload_dir,
        "frames_dir": frames_dir,
        "local_db_dir": local_db_dir,
    }


class _FakeScalars(list):
    def all(self):
        return list(self)


def _mock_session_with_rows(rows):
    fake_result = MagicMock()
    fake_result.scalars.return_value = _FakeScalars(rows)
    fake_session = AsyncMock()
    fake_session.execute.return_value = fake_result
    fake_cm = AsyncMock()
    fake_cm.__aenter__.return_value = fake_session
    fake_cm.__aexit__.return_value = False
    return fake_cm


def test_upload_sanitizes_traversal_filename_and_isolates_workspace(isolated_storage, monkeypatch):
    captured = {}

    async def fake_create_task(ws_id, filename, conversation_id=None):
        captured["ws_id"] = ws_id
        captured["filename"] = filename
        return 42

    async def fake_bg(task_id, file_path, ws_id, conversation_id=None, **kwargs):
        captured["file_path"] = file_path
        if kwargs.get("on_complete"):
            await kwargs["on_complete"]()

    monkeypatch.setattr(ingestion_router, "check_content_duplicate", AsyncMock(return_value=None))
    monkeypatch.setattr(ingestion_router, "create_document_task", fake_create_task)
    monkeypatch.setattr(ingestion_router, "process_document_background", fake_bg)

    client = _client_with_ws(workspace_id=1)
    resp = client.post(
        "/ingestion/upload",
        files={"file": ("../../evil.txt", io.BytesIO(b"hello world"), "text/plain")},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["data"]["filename"] == "evil.txt"
    assert captured["filename"] == "evil.txt"

    saved_path = captured["file_path"]
    real_saved = os.path.realpath(saved_path)
    real_ws1 = os.path.realpath(isolated_storage["upload_dir"] / "ws_1")
    assert os.path.commonpath([real_ws1, real_saved]) == real_ws1
    assert os.path.basename(real_saved) == "evil.txt"
    assert os.path.isfile(real_saved)
    assert not (isolated_storage["tmp_path"] / "evil.txt").exists()
    assert not (isolated_storage["storage_dir"] / "evil.txt").exists()
    assert not (isolated_storage["upload_dir"] / "evil.txt").exists()


@pytest.mark.asyncio
async def test_upload_streams_and_aborts_when_exceeding_max_size(isolated_storage, monkeypatch):
    from fastapi import BackgroundTasks, HTTPException, UploadFile

    monkeypatch.setattr(ingestion_router, "MAX_FILE_SIZE_BYTES", 1024)
    monkeypatch.setattr(ingestion_router, "check_content_duplicate", AsyncMock(return_value=None))
    create_task_mock = AsyncMock(return_value=99)
    monkeypatch.setattr(ingestion_router, "create_document_task", create_task_mock)

    # 1. HTTP path (Starlette populates file.size)
    client = _client_with_ws(workspace_id=1)
    resp = client.post(
        "/ingestion/upload",
        files={"file": ("big.txt", io.BytesIO(b"x" * 2048), "text/plain")},
    )
    assert resp.status_code == 413, resp.text
    create_task_mock.assert_not_awaited()

    # 2. Direct streaming path (no Content-Length / file.size is None)
    upload = UploadFile(file=io.BytesIO(b"y" * 2048), filename="stream_big.txt", size=None)
    monkeypatch.setattr(ingestion_router, "_UPLOAD_CHUNK_SIZE", 512)
    with pytest.raises(HTTPException) as exc_info:
        await ingestion_router.upload_file(
            background_tasks=BackgroundTasks(),
            file=upload,
            conversation_id=None,
            current_user={"workspace_id": 1},
        )
    assert exc_info.value.status_code == 413
    create_task_mock.assert_not_awaited()

    remaining_entries = list(isolated_storage["upload_dir"].rglob("*"))
    assert all(p.is_dir() for p in remaining_entries)
    assert not any(p.is_file() for p in remaining_entries)
    assert not list((isolated_storage["upload_dir"] / "ws_1").glob("*")) if (isolated_storage["upload_dir"] / "ws_1").exists() else True


def test_paste_sanitizes_traversal_filename(isolated_storage, monkeypatch):
    captured = {}

    async def fake_create_task(ws_id, filename, conversation_id=None):
        captured["filename"] = filename
        return 7

    async def fake_bg(task_id, file_path, ws_id, conversation_id=None, **kwargs):
        captured["file_path"] = file_path
        if kwargs.get("on_complete"):
            await kwargs["on_complete"]()

    monkeypatch.setattr(ingestion_router, "check_content_duplicate", AsyncMock(return_value=None))
    monkeypatch.setattr(ingestion_router, "create_document_task", fake_create_task)
    monkeypatch.setattr(ingestion_router, "process_document_background", fake_bg)

    client = _client_with_ws(workspace_id=1)
    resp = client.post(
        "/ingestion/paste",
        json={"text": "safe note content", "filename": "../../pwn"},
    )
    assert resp.status_code == 200, resp.text
    saved_name = resp.json()["data"]["filename"]
    assert saved_name.startswith("pwn_") and saved_name.endswith(".txt")
    assert "/" not in saved_name and ".." not in saved_name

    real_saved = os.path.realpath(captured["file_path"])
    real_ws1 = os.path.realpath(isolated_storage["upload_dir"] / "ws_1")
    assert os.path.commonpath([real_ws1, real_saved]) == real_ws1
    assert os.path.basename(real_saved) == saved_name
    assert os.path.isfile(real_saved)
    assert not list(isolated_storage["tmp_path"].glob("pwn_*.txt"))


def test_delete_file_blocks_traversal_and_cross_workspace_delete(isolated_storage, monkeypatch):
    secret = isolated_storage["tmp_path"] / "secret.txt"
    secret.write_text("top-secret", encoding="utf-8")

    ws2_file = isolated_storage["upload_dir"] / "ws_2" / "slot2" / "report.pdf"
    ws2_file.parent.mkdir(parents=True, exist_ok=True)
    ws2_file.write_bytes(b"ws2-report")

    # Workspace 1 has no docs matching report.pdf; workspace 2 owns ws2_file.
    ws2_rows = [{"source": str(ws2_file)}]
    monkeypatch.setattr(
        database,
        "AsyncSessionLocal",
        lambda: _mock_session_with_rows([]),
    )

    client = _client_with_ws(workspace_id=1)
    with patch("backend.database.vector_db.delete_vector_store_sources"):
        resp_trav = client.delete("/ingestion/file", params={"filename": "../../secret.txt"})
        assert resp_trav.status_code in (400, 404), resp_trav.text
        assert secret.exists()

        resp_backslash = client.delete("/ingestion/file", params={"filename": "..\\secret.txt"})
        assert resp_backslash.status_code in (400, 404), resp_backslash.text
        assert secret.exists()

        # Also simulate a legacy flat file owned only by workspace 2
        legacy_ws2 = isolated_storage["upload_dir"] / "report.pdf"
        legacy_ws2.write_bytes(b"legacy-ws2-report")

        resp_cross = client.delete("/ingestion/file", params={"filename": "report.pdf"})
        assert resp_cross.status_code == 404, resp_cross.text
        assert ws2_file.exists()
        assert legacy_ws2.exists()

        # Ensure workspace 2's scoped path returned by metadata cannot be deleted by ws_1 even if mismatched
        monkeypatch.setattr(
            database,
            "AsyncSessionLocal",
            lambda: _mock_session_with_rows(ws2_rows),
        )
        monkeypatch.setattr(ingestion_router, "delete_document_chunks", AsyncMock(return_value=1))
        # Simulate corrupted DB row in ws_1 pointing to ws_2's file
        resp_corrupt = client.delete("/ingestion/file", params={"filename": "report.pdf"})
        assert ws2_file.exists()
        assert resp_corrupt.status_code in (200, 404)

        # Ensure a ws_1 row pointing to a shared legacy flat file does not delete it
        monkeypatch.setattr(
            database,
            "AsyncSessionLocal",
            lambda: _mock_session_with_rows([{"source": str(legacy_ws2)}]),
        )
        resp_shared_legacy = client.delete("/ingestion/file", params={"filename": "report.pdf"})
        assert resp_shared_legacy.status_code == 200
        assert legacy_ws2.exists()


@pytest.mark.asyncio
async def test_reset_database_only_wipes_target_workspace(isolated_storage, monkeypatch):
    ws1_upload = isolated_storage["upload_dir"] / "ws_1" / "a" / "one.txt"
    ws2_upload = isolated_storage["upload_dir"] / "ws_2" / "b" / "two.txt"
    ws1_frame = isolated_storage["frames_dir"] / "ws_1" / "f1.jpg"
    ws2_frame = isolated_storage["frames_dir"] / "ws_2" / "f2.jpg"

    for p in (ws1_upload, ws2_upload, ws1_frame, ws2_frame):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"data")

    monkeypatch.setattr(database, "AsyncSessionLocal", lambda: _mock_session_with_rows([]))
    monkeypatch.setattr(database, "delete_all_documents", AsyncMock())
    monkeypatch.setattr(
        "backend.database.vector_db.delete_all_vector_store_documents",
        MagicMock(),
    )

    await ingestion.reset_database(1)

    assert not (isolated_storage["upload_dir"] / "ws_1").exists()
    assert not (isolated_storage["frames_dir"] / "ws_1").exists()
    assert ws2_upload.exists()
    assert ws2_frame.exists()


@pytest.mark.asyncio
async def test_reset_database_cleans_legacy_files_only_if_unshared(isolated_storage, monkeypatch):
    unshared_legacy = isolated_storage["upload_dir"] / "legacy.txt"
    shared_legacy = isolated_storage["upload_dir"] / "shared.txt"
    unshared_frame = isolated_storage["frames_dir"] / "old_frame.jpg"
    shared_frame = isolated_storage["frames_dir"] / "shared_frame.jpg"

    for p in (unshared_legacy, shared_legacy, unshared_frame, shared_frame):
        p.write_bytes(b"legacy-data")

    ws1_rows = [
        {"source": str(unshared_legacy), "frame_path": str(unshared_frame)},
        {"source": str(shared_legacy), "frame_path": str(shared_frame)},
    ]
    ws2_rows = [
        {"source": "uploads/shared.txt", "frame_path": str(shared_frame)},
    ]

    call_count = {"n": 0}

    def fake_session_factory():
        # 1st query: get_document_paths_for_workspace(1)
        # Subsequent queries: is_storage_path_referenced_by_other_workspace(..., exclude_workspace_id=1)
        call_count["n"] += 1
        if call_count["n"] == 1:
            return _mock_session_with_rows(ws1_rows)
        return _mock_session_with_rows(ws2_rows)

    monkeypatch.setattr(database, "AsyncSessionLocal", fake_session_factory)
    monkeypatch.setattr(database, "delete_all_documents", AsyncMock())
    monkeypatch.setattr(
        "backend.database.vector_db.delete_all_vector_store_documents",
        MagicMock(),
    )

    await ingestion.reset_database(1)

    assert not unshared_legacy.exists()
    assert not unshared_frame.exists()
    assert shared_legacy.exists()
    assert shared_frame.exists()


@pytest.mark.asyncio
async def test_delete_conversation_guards_paths_and_cross_workspace_refs(isolated_storage, monkeypatch):
    outside = isolated_storage["tmp_path"] / "outside.txt"
    outside.write_text("keep", encoding="utf-8")

    ws2_file = isolated_storage["upload_dir"] / "ws_2" / "slot" / "secret.txt"
    ws2_file.parent.mkdir(parents=True, exist_ok=True)
    ws2_file.write_text("ws2", encoding="utf-8")

    ws1_file = isolated_storage["upload_dir"] / "ws_1" / "slot" / "mine.txt"
    ws1_file.parent.mkdir(parents=True, exist_ok=True)
    ws1_file.write_text("ws1", encoding="utf-8")

    shared_legacy = isolated_storage["upload_dir"] / "shared_legacy.txt"
    shared_legacy.write_text("shared", encoding="utf-8")

    symlink_escape = isolated_storage["upload_dir"] / "ws_1" / "slot" / "link.txt"
    symlink_escape.symlink_to(ws2_file)

    docs = [
        SimpleNamespace(id=1, metadata_json={"conversation_id": 10, "source": str(outside)}),
        SimpleNamespace(id=2, metadata_json={"conversation_id": 10, "source": str(ws2_file)}),
        SimpleNamespace(id=3, metadata_json={"conversation_id": 10, "source": str(symlink_escape)}),
        SimpleNamespace(id=4, metadata_json={"conversation_id": 10, "source": str(ws1_file)}),
        SimpleNamespace(id=5, metadata_json={"conversation_id": 10, "source": str(shared_legacy)}),
    ]

    session_calls = {"n": 0}

    def fake_session_factory():
        session_calls["n"] += 1
        if session_calls["n"] == 1:
            return _mock_session_with_rows(docs)
        return _mock_session_with_rows([{"source": str(shared_legacy)}])

    monkeypatch.setattr(database, "AsyncSessionLocal", fake_session_factory)
    monkeypatch.setattr(
        "backend.database.vector_db.delete_vector_store_sources",
        MagicMock(),
    )

    await database.delete_conversation(10, workspace_id=1)

    assert outside.exists()
    assert ws2_file.exists()
    assert shared_legacy.exists()
    assert not ws1_file.exists()


@pytest.mark.asyncio
async def test_extractors_allocate_workspace_scoped_paths(isolated_storage, monkeypatch):
    from backend.services.extractors import web_extractor, youtube_extractor, github_extractor

    # Web extractor
    monkeypatch.setattr(web_extractor, "validate_public_url_async", AsyncMock(side_effect=lambda url: url))
    html_bytes = (
        "<html><title>Test Article</title><body><article><p>"
        + ("content " * 40)
        + "</p></article></body></html>"
    ).encode("utf-8")

    async def _aiter_html():
        yield html_bytes

    web_resp = MagicMock(
        status_code=200,
        headers={"content-type": "text/html; charset=utf-8"},
        encoding="utf-8",
    )
    web_resp.aiter_bytes = _aiter_html
    stream_ctx = AsyncMock()
    stream_ctx.__aenter__.return_value = web_resp
    stream_ctx.__aexit__.return_value = False
    fake_client = AsyncMock()
    fake_client.__aenter__.return_value = fake_client
    fake_client.__aexit__.return_value = False
    fake_client.stream = MagicMock(return_value=stream_ctx)
    with patch.object(web_extractor.httpx, "AsyncClient", return_value=fake_client):
        web_name, web_path = await web_extractor.extract_web_article("https://example.com/post", workspace_id=3)
    real_ws3 = os.path.realpath(isolated_storage["upload_dir"] / "ws_3")
    assert os.path.commonpath([real_ws3, os.path.realpath(web_path)]) == real_ws3
    assert os.path.basename(web_path) == web_name
    assert os.path.isfile(web_path)

    # YouTube extractor
    monkeypatch.setattr(
        youtube_extractor,
        "fetch_youtube_metadata",
        AsyncMock(return_value={"title": "Demo Video", "author": "Tester"}),
    )
    fake_api = MagicMock()
    fake_api.fetch.return_value = [{"text": "This is a long enough transcript sentence for testing.", "start": 0.0}]
    fake_yt_mod = SimpleNamespace(YouTubeTranscriptApi=lambda: fake_api)
    with patch.dict("sys.modules", {"youtube_transcript_api": fake_yt_mod}):
        yt_name, yt_path = await youtube_extractor.extract_youtube_transcript(
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            workspace_id=3,
        )
    assert os.path.commonpath([real_ws3, os.path.realpath(yt_path)]) == real_ws3
    assert os.path.basename(yt_path) == yt_name
    assert os.path.isfile(yt_path)

    # GitHub extractor
    repo_resp = MagicMock(status_code=200)
    repo_resp.json.return_value = {
        "description": "Repo desc",
        "stargazers_count": 1,
        "forks_count": 0,
        "language": "Python",
        "default_branch": "main",
        "topics": [],
    }
    readme_resp = MagicMock(status_code=404)
    tree_resp = MagicMock(status_code=200)
    tree_resp.json.return_value = {"tree": []}
    gh_client = AsyncMock()
    gh_client.__aenter__.return_value = gh_client
    gh_client.__aexit__.return_value = False
    gh_client.get.side_effect = [repo_resp, readme_resp, tree_resp]
    with patch.object(github_extractor.httpx, "AsyncClient", return_value=gh_client):
        gh_name, gh_path = await github_extractor.extract_github_repo_docs(
            "https://github.com/octocat/hello-world",
            workspace_id=3,
        )
    assert os.path.commonpath([real_ws3, os.path.realpath(gh_path)]) == real_ws3
    assert os.path.basename(gh_path) == gh_name
    assert os.path.isfile(gh_path)


def test_delete_file_preserves_shared_intra_workspace_file_across_path_formats(isolated_storage, monkeypatch):
    legacy_file = isolated_storage["upload_dir"] / "report.pdf"
    legacy_file.write_bytes(b"legacy-shared-in-ws1")

    scoped_file = isolated_storage["upload_dir"] / "ws_1" / "abc12345" / "notes.pdf"
    scoped_file.parent.mkdir(parents=True, exist_ok=True)
    scoped_file.write_bytes(b"scoped-shared-in-ws1")

    monkeypatch.setattr(ingestion_router, "verify_conversation_owner", AsyncMock(return_value=True))
    monkeypatch.setattr(ingestion_router, "delete_document_chunks", AsyncMock(return_value=1))
    monkeypatch.setattr(ingestion_router, "is_storage_path_referenced_by_other_workspace", AsyncMock(return_value=False))

    client = _client_with_ws(workspace_id=1)
    with patch("backend.database.vector_db.delete_vector_store_sources"):
        # Case 1: legacy flat file referenced as bare "report.pdf" in conv 1, absolute path in conv 2.
        monkeypatch.setattr(ingestion_router, "get_document_paths_for_file", AsyncMock(return_value=["report.pdf"]))
        monkeypatch.setattr(ingestion_router, "get_document_paths_for_workspace", AsyncMock(return_value=[str(legacy_file)]))
        resp_legacy = client.delete("/ingestion/file", params={"filename": "report.pdf", "conversation_id": 1})
        assert resp_legacy.status_code == 200, resp_legacy.text
        assert legacy_file.exists()

        # Case 2: workspace-scoped file referenced relatively in conv 1, absolute path in conv 2.
        monkeypatch.setattr(ingestion_router, "get_document_paths_for_file", AsyncMock(return_value=["uploads/ws_1/abc12345/notes.pdf"]))
        monkeypatch.setattr(ingestion_router, "get_document_paths_for_workspace", AsyncMock(return_value=[str(scoped_file)]))
        resp_scoped = client.delete("/ingestion/file", params={"filename": "notes.pdf", "conversation_id": 1})
        assert resp_scoped.status_code == 200, resp_scoped.text
        assert scoped_file.exists()

