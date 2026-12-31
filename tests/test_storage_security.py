import os
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import jwt
import pytest
from fastapi.testclient import TestClient

from backend.config.settings import settings
import main as app_main


def _make_jwt(workspace_id: int | None = 1, user_id: int = 1) -> str:
    payload = {
        "id": user_id,
        "email": f"user{user_id}@example.com",
        "exp": datetime.now(timezone.utc) + timedelta(hours=1),
    }
    if workspace_id is not None:
        payload["workspace_id"] = workspace_id
    return jwt.encode(payload, settings.JWT_SECRET_KEY, algorithm="HS256")


@pytest.fixture
def isolated_storage(tmp_path, monkeypatch):
    storage_dir = tmp_path / "storage"
    upload_dir = storage_dir / "uploads"
    frames_dir = storage_dir / "extracted_frames"
    local_db_dir = storage_dir / "local_db"
    vector_db_dir = storage_dir / "vector_db"
    temp_dir = storage_dir / "temp"

    for d in (upload_dir, frames_dir, local_db_dir, vector_db_dir, temp_dir):
        d.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(settings, "STORAGE_DIR", str(storage_dir))
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(upload_dir))
    monkeypatch.setattr(settings, "LOCAL_DB_DIR", str(local_db_dir))

    (local_db_dir / "documents.db").write_bytes(b"sqlite-secret")
    (vector_db_dir / "chroma.sqlite3").write_bytes(b"chroma-secret")
    (temp_dir / "a.wav").write_bytes(b"audio-secret")

    return {
        "storage_dir": storage_dir,
        "upload_dir": upload_dir,
        "frames_dir": frames_dir,
        "local_db_dir": local_db_dir,
        "vector_db_dir": vector_db_dir,
        "temp_dir": temp_dir,
    }


def _client_with_ws(workspace_id: int | None = 1) -> TestClient:
    client = TestClient(app_main.app)
    if workspace_id is not None:
        client.cookies.set("session_token", _make_jwt(workspace_id=workspace_id))
    return client


def test_storage_requires_auth(isolated_storage):
    doc = isolated_storage["upload_dir"] / "ws_1" / "abc" / "doc.pdf"
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_bytes(b"%PDF-1.4")

    client = TestClient(app_main.app)
    resp = client.get("/storage/uploads/ws_1/abc/doc.pdf")
    assert resp.status_code == 401


def test_storage_blocks_local_db_and_vector_db_even_when_authenticated(isolated_storage):
    client = _client_with_ws(workspace_id=1)

    for path in [
        "/storage/local_db/documents.db",
        "/storage/vector_db/chroma.sqlite3",
        "/storage/temp/a.wav",
        "/storage/%2e%2e/main.py",
        "/storage/uploads/other/ws_1/secret.pdf",
    ]:
        resp = client.get(path)
        assert resp.status_code == 403, f"Expected 403 for {path}, got {resp.status_code}"


def test_storage_blocks_cross_workspace_file(isolated_storage):
    ws1_upload = isolated_storage["upload_dir"] / "ws_1" / "abc12345" / "secret.pdf"
    ws1_upload.parent.mkdir(parents=True, exist_ok=True)
    ws1_upload.write_bytes(b"ws1-upload-secret")

    ws1_frame = isolated_storage["frames_dir"] / "ws_1" / "frame_001.jpg"
    ws1_frame.parent.mkdir(parents=True, exist_ok=True)
    ws1_frame.write_bytes(b"ws1-frame-secret")

    client = _client_with_ws(workspace_id=2)

    resp_upload = client.get("/storage/uploads/ws_1/abc12345/secret.pdf")
    assert resp_upload.status_code == 403

    resp_frame = client.get("/storage/extracted_frames/ws_1/frame_001.jpg")
    assert resp_frame.status_code == 403

    resp_dir = client.get("/storage/uploads/ws_1")
    assert resp_dir.status_code == 403


def test_storage_allows_owner_workspace_file_with_security_headers(isolated_storage):
    doc = isolated_storage["upload_dir"] / "ws_1" / "abc12345" / "doc.pdf"
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_bytes(b"owner-pdf-bytes")

    frame = isolated_storage["frames_dir"] / "ws_1" / "frame_001.jpg"
    frame.parent.mkdir(parents=True, exist_ok=True)
    frame.write_bytes(b"owner-frame-bytes")

    client = _client_with_ws(workspace_id=1)

    resp = client.get("/storage/uploads/ws_1/abc12345/doc.pdf")
    assert resp.status_code == 200
    assert resp.content == b"owner-pdf-bytes"
    assert resp.headers.get("x-content-type-options") == "nosniff"
    assert resp.headers.get("cache-control") == "private, no-store"

    resp_frame = client.get("/storage/extracted_frames/ws_1/frame_001.jpg")
    assert resp_frame.status_code == 200
    assert resp_frame.content == b"owner-frame-bytes"
    assert resp_frame.headers.get("x-content-type-options") == "nosniff"
    assert resp_frame.headers.get("cache-control") == "private, no-store"


def test_storage_no_fuzzy_walk_cross_file_leak(isolated_storage):
    other_ws_file = isolated_storage["upload_dir"] / "ws_2" / "xyz" / "other_frame_001.jpg"
    other_ws_file.parent.mkdir(parents=True, exist_ok=True)
    other_ws_file.write_bytes(b"other-workspace-data")

    client = _client_with_ws(workspace_id=1)
    resp = client.get("/storage/uploads/ws_1/missing/frame_001.jpg")
    assert resp.status_code == 404


def test_storage_blocks_symlink_escape(isolated_storage):
    slot_dir = isolated_storage["upload_dir"] / "ws_1" / "abc"
    slot_dir.mkdir(parents=True, exist_ok=True)
    link = slot_dir / "link.pdf"
    link.symlink_to(isolated_storage["local_db_dir"] / "documents.db")

    client = _client_with_ws(workspace_id=1)
    resp = client.get("/storage/uploads/ws_1/abc/link.pdf")
    assert resp.status_code == 403

    legacy_link = isolated_storage["upload_dir"] / "legacy_link.pdf"
    legacy_link.symlink_to(isolated_storage["local_db_dir"] / "documents.db")
    resp_legacy = client.get("/storage/uploads/legacy_link.pdf")
    assert resp_legacy.status_code == 403

    ws2_upload = isolated_storage["upload_dir"] / "ws_2" / "abc" / "secret.pdf"
    ws2_upload.parent.mkdir(parents=True, exist_ok=True)
    ws2_upload.write_bytes(b"ws2-secret")
    cross_ws_upload_link = isolated_storage["upload_dir"] / "cross_ws_link.pdf"
    cross_ws_upload_link.symlink_to(ws2_upload)
    assert client.get("/storage/uploads/cross_ws_link.pdf").status_code == 403

    ws2_frame = isolated_storage["frames_dir"] / "ws_2" / "secret_frame_001.jpg"
    ws2_frame.parent.mkdir(parents=True, exist_ok=True)
    ws2_frame.write_bytes(b"ws2-frame-secret")
    cross_ws_frame_link = isolated_storage["frames_dir"] / "cross_ws_frame.jpg"
    cross_ws_frame_link.symlink_to(ws2_frame)
    assert client.get("/storage/extracted_frames/cross_ws_frame.jpg").status_code == 403


def test_storage_blocks_legacy_flat_symlink_to_sibling_legacy_file(isolated_storage, monkeypatch):
    sibling_upload = isolated_storage["upload_dir"] / "ws2_legacy.pdf"
    sibling_upload.write_bytes(b"ws2-legacy-secret")
    alias_upload = isolated_storage["upload_dir"] / "ws1_alias.pdf"
    alias_upload.symlink_to(sibling_upload)

    sibling_frame = isolated_storage["frames_dir"] / "ws2_legacy_frame.jpg"
    sibling_frame.write_bytes(b"ws2-legacy-frame-secret")
    alias_frame = isolated_storage["frames_dir"] / "ws1_alias_frame.jpg"
    alias_frame.symlink_to(sibling_frame)

    # Even if workspace 1 owns the alias filename in DB metadata, symlinks must be rejected with 403.
    mock_allow = AsyncMock(return_value=True)
    monkeypatch.setattr(app_main, "workspace_owns_storage_file", mock_allow)

    client = _client_with_ws(workspace_id=1)
    assert client.get("/storage/uploads/ws1_alias.pdf").status_code == 403
    assert client.get("/storage/ws1_alias.pdf").status_code == 403
    assert client.get("/storage/extracted_frames/ws1_alias_frame.jpg").status_code == 403
    mock_allow.assert_not_awaited()


def test_storage_legacy_flat_file_checks_db_ownership(isolated_storage, monkeypatch):
    legacy_upload = isolated_storage["upload_dir"] / "old_doc.pdf"
    legacy_upload.write_bytes(b"legacy-pdf")

    legacy_frame = isolated_storage["frames_dir"] / "old_frame.jpg"
    legacy_frame.write_bytes(b"legacy-frame")

    client = _client_with_ws(workspace_id=1)

    mock_deny = AsyncMock(return_value=False)
    monkeypatch.setattr(app_main, "workspace_owns_storage_file", mock_deny)

    assert client.get("/storage/uploads/old_doc.pdf").status_code == 404
    assert client.get("/storage/extracted_frames/old_frame.jpg").status_code == 404
    assert client.get("/storage/old_doc.pdf").status_code == 404

    mock_allow = AsyncMock(return_value=True)
    monkeypatch.setattr(app_main, "workspace_owns_storage_file", mock_allow)

    resp_upload = client.get("/storage/uploads/old_doc.pdf")
    assert resp_upload.status_code == 200
    assert resp_upload.content == b"legacy-pdf"
    assert resp_upload.headers.get("x-content-type-options") == "nosniff"
    assert resp_upload.headers.get("cache-control") == "private, no-store"

    resp_frame = client.get("/storage/extracted_frames/old_frame.jpg")
    assert resp_frame.status_code == 200
    assert resp_frame.content == b"legacy-frame"

    resp_bare = client.get("/storage/old_doc.pdf")
    assert resp_bare.status_code == 200
    assert resp_bare.content == b"legacy-pdf"

    assert mock_allow.await_args_list[0].args == (1, "old_doc.pdf", "uploads")
    assert mock_allow.await_args_list[1].args == (1, "old_frame.jpg", "extracted_frames")
    assert mock_allow.await_args_list[2].args == (1, "old_doc.pdf", "uploads")


def test_storage_rejects_token_without_workspace_id(isolated_storage):
    client = TestClient(app_main.app)
    client.cookies.set("session_token", _make_jwt(workspace_id=None))
    resp = client.get("/storage/uploads/ws_1/abc/doc.pdf")
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_workspace_owns_storage_file_matches_metadata(isolated_storage):
    from backend.database import database

    legacy_upload_path = str(isolated_storage["upload_dir"] / "report.pdf")
    legacy_frame_path = str(isolated_storage["frames_dir"] / "clip_frame_002.jpg")
    scoped_upload_path = str(isolated_storage["upload_dir"] / "ws_1" / "abc" / "scoped.pdf")
    scoped_frame_path = str(isolated_storage["frames_dir"] / "ws_1" / "scoped_frame_002.jpg")

    rows = [
        {"source": legacy_upload_path},
        {"source": "relative_legacy.pdf"},
        {"source": "uploads/uploads_rel.pdf"},
        {"source": scoped_upload_path},
        {"source": "uploads/ws_1/abc/rel_scoped.pdf"},
        {
            "source": str(isolated_storage["upload_dir"] / "ws_1" / "def" / "clip.mp4"),
            "frame_url": "/storage/extracted_frames/ws_1/my%20clip_frame_001.jpg",
            "frame_path": scoped_frame_path,
        },
        {
            "frame_url": "/storage/extracted_frames/legacy%20clip_frame_001.jpg",
            "frame_path": legacy_frame_path,
        },
        None,
        "not-a-dict",
    ]
    fake_result = MagicMock()
    fake_result.scalars.return_value = rows
    fake_session = AsyncMock()
    fake_session.execute.return_value = fake_result
    fake_cm = AsyncMock()
    fake_cm.__aenter__.return_value = fake_session
    fake_cm.__aexit__.return_value = False

    with patch.object(database, "AsyncSessionLocal", return_value=fake_cm):
        # Genuine legacy flat entries return True
        assert await database.workspace_owns_storage_file(1, "report.pdf", "uploads") is True
        assert await database.workspace_owns_storage_file(1, "relative_legacy.pdf", "uploads") is True
        assert await database.workspace_owns_storage_file(1, "uploads_rel.pdf", "uploads") is True
        assert await database.workspace_owns_storage_file(1, "legacy clip_frame_001.jpg", "extracted_frames") is True
        assert await database.workspace_owns_storage_file(1, "clip_frame_002.jpg", "extracted_frames") is True

        # Workspace-scoped entries must NEVER authorize legacy flat access
        assert await database.workspace_owns_storage_file(1, "scoped.pdf", "uploads") is False
        assert await database.workspace_owns_storage_file(1, "rel_scoped.pdf", "uploads") is False
        assert await database.workspace_owns_storage_file(1, "my clip_frame_001.jpg", "extracted_frames") is False
        assert await database.workspace_owns_storage_file(1, "scoped_frame_002.jpg", "extracted_frames") is False

        # Negative / empty checks
        assert await database.workspace_owns_storage_file(1, "other.pdf", "uploads") is False
        assert await database.workspace_owns_storage_file(1, "report.pdf", "extracted_frames") is False
        assert await database.workspace_owns_storage_file(1, "", "uploads") is False


def test_storage_legacy_flat_denies_workspace_scoped_metadata_collision(isolated_storage):
    from backend.database import database

    # Workspace 1 owns genuine legacy flat files on disk.
    ws1_legacy_upload = isolated_storage["upload_dir"] / "report.pdf"
    ws1_legacy_upload.write_bytes(b"ws1-legacy-report")
    ws1_legacy_frame = isolated_storage["frames_dir"] / "demo_frame_001.jpg"
    ws1_legacy_frame.write_bytes(b"ws1-legacy-frame")

    # Workspace 2 uploaded its own scoped files with matching basenames.
    ws2_rows = [
        {"source": str(isolated_storage["upload_dir"] / "ws_2" / "slot99" / "report.pdf")},
        {
            "source": str(isolated_storage["upload_dir"] / "ws_2" / "slot99" / "demo.mp4"),
            "frame_url": "/storage/extracted_frames/ws_2/demo_frame_001.jpg",
            "frame_path": str(isolated_storage["frames_dir"] / "ws_2" / "demo_frame_001.jpg"),
        },
    ]
    ws1_rows = [
        {"source": str(ws1_legacy_upload)},
        {
            "frame_url": "/storage/extracted_frames/demo_frame_001.jpg",
            "frame_path": str(ws1_legacy_frame),
        },
    ]

    def _mock_session_for(rows):
        fake_result = MagicMock()
        fake_result.scalars.return_value = rows
        fake_session = AsyncMock()
        fake_session.execute.return_value = fake_result
        fake_cm = AsyncMock()
        fake_cm.__aenter__.return_value = fake_session
        fake_cm.__aexit__.return_value = False
        return fake_cm

    ws2_client = _client_with_ws(workspace_id=2)
    with patch.object(database, "AsyncSessionLocal", side_effect=lambda: _mock_session_for(ws2_rows)):
        assert ws2_client.get("/storage/uploads/report.pdf").status_code == 404
        assert ws2_client.get("/storage/extracted_frames/demo_frame_001.jpg").status_code == 404

    ws1_client = _client_with_ws(workspace_id=1)
    with patch.object(database, "AsyncSessionLocal", side_effect=lambda: _mock_session_for(ws1_rows)):
        r_up = ws1_client.get("/storage/uploads/report.pdf")
        assert r_up.status_code == 200
        assert r_up.content == b"ws1-legacy-report"
        r_fr = ws1_client.get("/storage/extracted_frames/demo_frame_001.jpg")
        assert r_fr.status_code == 200
        assert r_fr.content == b"ws1-legacy-frame"


def test_video_processor_emits_workspace_scoped_frame_url(isolated_storage, monkeypatch):
    from backend.services.multimodal import video_processor

    video_file = isolated_storage["upload_dir"] / "ws_7" / "slot" / "demo clip.mp4"
    video_file.parent.mkdir(parents=True, exist_ok=True)
    video_file.write_bytes(b"fake-video")

    def fake_run(cmd, **kwargs):
        # Create a frame file when ffmpeg frame extraction runs
        if "-vf" in cmd:
            pattern = cmd[-1]
            frame_path = pattern.replace("%03d", "001")
            os.makedirs(os.path.dirname(frame_path), exist_ok=True)
            with open(frame_path, "wb") as f:
                f.write(b"fake-jpg")
        return MagicMock(returncode=0)

    monkeypatch.setattr(video_processor, "get_ffmpeg_path", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(video_processor.subprocess, "run", fake_run)
    monkeypatch.setattr(video_processor, "process_audio_file", lambda _p: [])
    monkeypatch.setattr(video_processor, "caption_image_with_vision", lambda _p: "A slide")

    import re
    chunks = video_processor.process_video_file(str(video_file), workspace_id=7)
    assert len(chunks) == 1
    meta = chunks[0]["metadata"]
    assert re.fullmatch(
        r"/storage/extracted_frames/ws_7/[0-9a-f]{8}/demo%20clip_frame_001\.jpg",
        meta["frame_url"],
    ), meta["frame_url"]
    assert f"{os.sep}extracted_frames{os.sep}ws_7{os.sep}" in meta["frame_path"]
    assert os.path.exists(meta["frame_path"])


@pytest.mark.asyncio
async def test_nodes_emit_workspace_scoped_media_urls(isolated_storage, monkeypatch):
    from langchain_core.documents import Document
    from backend.agent import nodes

    img_path = isolated_storage["upload_dir"] / "ws_3" / "u1234567" / "chart 1.png"
    img_path.parent.mkdir(parents=True, exist_ok=True)
    img_path.write_bytes(b"png")

    docs = [
        Document(page_content="scoped chart", metadata={"source": str(img_path), "media_type": "image"}),
        Document(page_content="legacy img", metadata={"source": "legacy.png", "media_type": "image"}),
        Document(
            page_content="video frame",
            metadata={
                "source": str(isolated_storage["upload_dir"] / "ws_3" / "u9" / "clip.mp4"),
                "media_type": "video",
                "timestamp": "00:10",
                "frame_url": "/storage/extracted_frames/ws_3/clip_frame_001.jpg",
            },
        ),
    ]

    fake_retriever = AsyncMock()
    fake_retriever.ainvoke.return_value = docs
    monkeypatch.setattr(nodes, "get_retriever", lambda **_kw: fake_retriever)
    monkeypatch.setattr(nodes, "execute_web_search", AsyncMock(return_value=[]))
    monkeypatch.setattr(nodes, "safe_dispatch_step", AsyncMock())

    res = await nodes.retrieve_node({"question": "show chart", "workspace_id": 3, "conversation_id": 1})
    assert "/storage/uploads/ws_3/u1234567/chart%201.png" in res["documents"][0]
    assert "/storage/legacy.png" in res["documents"][1]
    assert "/storage/extracted_frames/ws_3/clip_frame_001.jpg" in res["documents"][2]

    deep_res = await nodes.parallel_investigator_node(
        {"question": "show chart", "sub_questions": ["q1"], "workspace_id": 3, "conversation_id": 1, "documents": []}
    )
    assert "/storage/uploads/ws_3/u1234567/chart%201.png" in deep_res["documents"][0]
    assert "/storage/legacy.png" in deep_res["documents"][1]
    assert "/storage/extracted_frames/ws_3/clip_frame_001.jpg" in deep_res["documents"][2]
