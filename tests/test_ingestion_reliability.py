import io
import threading
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import jwt
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

import main as app_main
from backend.config.settings import settings
from backend.routers import ingestion_router
from backend.services import ingestion
from backend.services.deduplication import compute_text_sha256, compute_url_sha256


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


def _assert_no_files_or_slots(upload_dir, workspace_id: int) -> None:
    ws_dir = upload_dir / f"ws_{workspace_id}"
    if ws_dir.exists():
        assert list(ws_dir.rglob("*")) == []


@pytest.mark.asyncio
async def test_process_document_offloads_hash_and_passes_conversation_id(tmp_path, monkeypatch):
    sample_file = tmp_path / "sample.txt"
    sample_file.write_text("Hello world content for indexing.", encoding="utf-8")

    main_thread_id = threading.get_ident()
    observed = {}

    def fake_hash(path: str) -> str:
        observed["hash_thread_id"] = threading.get_ident()
        observed["hash_path"] = path
        return "abc123hash"

    class FakeLoader:
        def load(self):
            return [Document(page_content="Hello world content for indexing.", metadata={"source": str(sample_file)})]

    add_docs_mock = AsyncMock(return_value=[101])
    vector_add_mock = MagicMock()

    monkeypatch.setattr(ingestion, "compute_file_sha256", fake_hash)
    monkeypatch.setattr(ingestion, "get_loader_for_file", lambda _path: FakeLoader())
    monkeypatch.setattr(ingestion, "add_documents", add_docs_mock)
    monkeypatch.setattr(ingestion, "async_extract_triplets_from_text", AsyncMock(return_value=[]))
    monkeypatch.setattr("backend.database.vector_db.add_documents_to_vector_store", vector_add_mock)

    count = await ingestion.process_document(str(sample_file), workspace_id=7, conversation_id=42)

    assert count == 1
    assert observed["hash_path"] == str(sample_file)
    assert observed["hash_thread_id"] != main_thread_id
    add_docs_mock.assert_awaited_once()
    args, kwargs = add_docs_mock.await_args
    assert args[1] == 7
    assert kwargs.get("conversation_id") == 42
    assert args[0][0].metadata["content_hash"] == "abc123hash"
    assert args[0][0].metadata["conversation_id"] == 42
    vector_add_mock.assert_called_once()


@pytest.mark.asyncio
async def test_process_document_rolls_back_postgres_and_reraises_on_chroma_failure(tmp_path, monkeypatch):
    sample_file = tmp_path / "broken.txt"
    sample_file.write_text("Some text to fail vectorization.", encoding="utf-8")

    class FakeLoader:
        def load(self):
            return [Document(page_content="Some text to fail vectorization.", metadata={"source": str(sample_file)})]

    add_docs_mock = AsyncMock(return_value=[201, 202])
    delete_ids_mock = AsyncMock(return_value=2)
    triplets_mock = AsyncMock(return_value=[])

    def exploding_vector_add(_splits, _ws_id):
        raise RuntimeError("secret chroma internal boom")

    monkeypatch.setattr(ingestion, "compute_file_sha256", lambda _p: "deadbeef")
    monkeypatch.setattr(ingestion, "get_loader_for_file", lambda _path: FakeLoader())
    monkeypatch.setattr(ingestion, "add_documents", add_docs_mock)
    monkeypatch.setattr(ingestion, "delete_documents_by_ids", delete_ids_mock, raising=False)
    monkeypatch.setattr(ingestion, "async_extract_triplets_from_text", triplets_mock)
    monkeypatch.setattr("backend.database.vector_db.add_documents_to_vector_store", exploding_vector_add)

    with pytest.raises(RuntimeError, match="secret chroma internal boom"):
        await ingestion.process_document(str(sample_file), workspace_id=5, conversation_id=19)

    delete_ids_mock.assert_awaited_once_with([201, 202], 5)
    triplets_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_process_document_preserves_chroma_error_if_rollback_fails(tmp_path, monkeypatch):
    sample_file = tmp_path / "double_fail.txt"
    sample_file.write_text("Double failure test.", encoding="utf-8")

    class FakeLoader:
        def load(self):
            return [Document(page_content="Double failure test.", metadata={"source": str(sample_file)})]

    monkeypatch.setattr(ingestion, "compute_file_sha256", lambda _p: "cafebabe")
    monkeypatch.setattr(ingestion, "get_loader_for_file", lambda _path: FakeLoader())
    monkeypatch.setattr(ingestion, "add_documents", AsyncMock(return_value=[301]))
    monkeypatch.setattr(
        ingestion,
        "delete_documents_by_ids",
        AsyncMock(side_effect=OSError("db cleanup failed")),
        raising=False,
    )
    monkeypatch.setattr(
        "backend.database.vector_db.add_documents_to_vector_store",
        MagicMock(side_effect=RuntimeError("original chroma error")),
    )

    with pytest.raises(RuntimeError, match="original chroma error"):
        await ingestion.process_document(str(sample_file), workspace_id=5, conversation_id=19)


@pytest.mark.asyncio
async def test_process_document_background_marks_failed_when_chroma_raises(tmp_path, monkeypatch):
    sample_file = tmp_path / "bg_fail.txt"
    sample_file.write_text("Background chroma failure.", encoding="utf-8")

    class FakeLoader:
        def load(self):
            return [Document(page_content="Background chroma failure.", metadata={"source": str(sample_file)})]

    update_status_mock = AsyncMock()
    publish_mock = AsyncMock()
    delete_ids_mock = AsyncMock(return_value=1)

    monkeypatch.setattr(ingestion, "compute_file_sha256", lambda _p: "hash1")
    monkeypatch.setattr(ingestion, "get_loader_for_file", lambda _path: FakeLoader())
    monkeypatch.setattr(ingestion, "add_documents", AsyncMock(return_value=[401]))
    monkeypatch.setattr(ingestion, "delete_documents_by_ids", delete_ids_mock, raising=False)
    monkeypatch.setattr(
        "backend.database.vector_db.add_documents_to_vector_store",
        MagicMock(side_effect=RuntimeError("secret sqlite traceback detail")),
    )
    monkeypatch.setattr("backend.database.database.update_document_task_status", update_status_mock)
    monkeypatch.setattr(ingestion.progress_manager, "publish", publish_mock)

    await ingestion.process_document_background(77, str(sample_file), workspace_id=3, conversation_id=12)

    statuses = [call.kwargs.get("status") for call in update_status_mock.await_args_list]
    assert "COMPLETED" not in statuses
    assert statuses[-1] == "FAILED"
    last_call = update_status_mock.await_args_list[-1]
    assert last_call.kwargs.get("error_message") == "Document processing failed."
    assert "secret sqlite traceback" not in (last_call.kwargs.get("error_message") or "")
    last_publish = publish_mock.await_args_list[-1]
    assert last_publish.kwargs.get("status") == "FAILED"
    assert last_publish.kwargs.get("message") == "Document processing failed."
    delete_ids_mock.assert_awaited_once_with([401], 3)


def test_upload_file_offloads_hash_and_links_duplicate(isolated_storage, monkeypatch):
    main_thread_id = threading.get_ident()
    observed = {}

    def fake_hash(path: str) -> str:
        observed["hash_thread_id"] = threading.get_ident()
        observed["hash_path"] = path
        return "dupfilehash"

    link_mock = AsyncMock(return_value={"linked": True, "filename": "existing.txt", "chunks_count": 3, "newly_linked": 3})

    monkeypatch.setattr(ingestion_router, "verify_conversation_owner", AsyncMock(return_value=True))
    monkeypatch.setattr(ingestion_router, "compute_file_sha256", fake_hash)
    monkeypatch.setattr(
        ingestion_router,
        "check_content_duplicate",
        AsyncMock(return_value={"duplicate": True, "filename": "existing.txt", "chunks_count": 3}),
    )
    monkeypatch.setattr(ingestion_router, "link_document_to_conversation", link_mock, raising=False)

    client = _client_with_ws(workspace_id=1)
    resp = client.post(
        "/ingestion/upload",
        files={"file": ("dup.txt", io.BytesIO(b"hello duplicate"), "text/plain")},
        data={"conversation_id": "11"},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["data"]["already_indexed"] is True
    assert observed["hash_thread_id"] != main_thread_id
    link_mock.assert_awaited_once_with(
        workspace_id=1,
        content_hash="dupfilehash",
        canonical_url=None,
        filename="dup.txt",
        target_conversation_id=11,
    )
    _assert_no_files_or_slots(isolated_storage["upload_dir"], workspace_id=1)


@pytest.mark.parametrize("fail_step", ["hash", "dedup"])
def test_upload_file_cleans_up_file_and_slot_on_hash_or_dedup_error(isolated_storage, monkeypatch, fail_step):
    monkeypatch.setattr(ingestion_router, "verify_conversation_owner", AsyncMock(return_value=True))
    if fail_step == "hash":
        monkeypatch.setattr(
            ingestion_router,
            "compute_file_sha256",
            MagicMock(side_effect=RuntimeError("sensitive disk failure")),
        )
        monkeypatch.setattr(ingestion_router, "check_content_duplicate", AsyncMock(return_value=None))
    else:
        monkeypatch.setattr(ingestion_router, "compute_file_sha256", lambda _p: "somehash")
        monkeypatch.setattr(
            ingestion_router,
            "check_content_duplicate",
            AsyncMock(side_effect=RuntimeError("sensitive db failure")),
        )

    client = _client_with_ws(workspace_id=1)
    resp = client.post(
        "/ingestion/upload",
        files={"file": ("fail.txt", io.BytesIO(b"cleanup me"), "text/plain")},
        data={"conversation_id": "11"},
    )
    assert resp.status_code == 500, resp.text
    assert "sensitive" not in resp.text
    _assert_no_files_or_slots(isolated_storage["upload_dir"], workspace_id=1)


@pytest.mark.parametrize(
    "endpoint,payload,expected_type",
    [
        ("/ingestion/paste", {"text": "Repeated note", "filename": "note", "conversation_id": 22}, "paste"),
        ("/ingestion/url", {"url": "https://example.com/article", "conversation_id": 22}, "url"),
        ("/ingestion/youtube", {"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "conversation_id": 22}, "url"),
        ("/ingestion/github", {"url": "https://github.com/octocat/hello-world", "conversation_id": 22}, "url"),
    ],
)
def test_dedup_routes_link_duplicate_to_conversation(monkeypatch, endpoint, payload, expected_type):
    link_mock = AsyncMock(return_value={"linked": True, "filename": "existing.txt", "chunks_count": 4, "newly_linked": 4})

    monkeypatch.setattr(ingestion_router, "verify_conversation_owner", AsyncMock(return_value=True))
    monkeypatch.setattr(
        ingestion_router,
        "check_content_duplicate",
        AsyncMock(return_value={"duplicate": True, "filename": "existing.txt", "chunks_count": 4}),
    )
    monkeypatch.setattr(ingestion_router, "link_document_to_conversation", link_mock, raising=False)

    client = _client_with_ws(workspace_id=1)
    resp = client.post(endpoint, json=payload)
    assert resp.status_code == 200, resp.text
    assert resp.json()["data"]["already_indexed"] is True

    if expected_type == "paste":
        expected_hash = compute_text_sha256(payload["text"])
        expected_url = None
    else:
        expected_url, expected_hash = compute_url_sha256(payload["url"])

    link_mock.assert_awaited_once_with(
        workspace_id=1,
        content_hash=expected_hash,
        canonical_url=expected_url,
        filename=None,
        target_conversation_id=22,
    )


def test_dedup_routes_skip_linking_without_conversation_id(isolated_storage, monkeypatch):
    link_mock = AsyncMock()
    monkeypatch.setattr(ingestion_router, "compute_file_sha256", lambda _p: "no_conv_hash")
    monkeypatch.setattr(
        ingestion_router,
        "check_content_duplicate",
        AsyncMock(return_value={"duplicate": True, "filename": "existing.txt", "chunks_count": 2}),
    )
    monkeypatch.setattr(ingestion_router, "link_document_to_conversation", link_mock, raising=False)

    client = _client_with_ws(workspace_id=1)
    resp_upload = client.post(
        "/ingestion/upload",
        files={"file": ("dup.txt", io.BytesIO(b"hello"), "text/plain")},
    )
    resp_paste = client.post("/ingestion/paste", json={"text": "hello", "filename": "n"})
    assert resp_upload.status_code == 200
    assert resp_paste.status_code == 200
    link_mock.assert_not_awaited()


def test_delete_file_preserves_vectors_when_shared_by_other_conversation(isolated_storage, monkeypatch):
    shared_file = isolated_storage["upload_dir"] / "ws_1" / "slot1" / "shared.pdf"
    shared_file.parent.mkdir(parents=True, exist_ok=True)
    shared_file.write_bytes(b"shared pdf bytes")

    monkeypatch.setattr(ingestion_router, "verify_conversation_owner", AsyncMock(return_value=True))
    monkeypatch.setattr(ingestion_router, "delete_document_chunks", AsyncMock(return_value=2))
    monkeypatch.setattr(ingestion_router, "is_storage_path_referenced_by_other_workspace", AsyncMock(return_value=False))

    delete_sources_mock = MagicMock()
    delete_docs_mock = MagicMock()
    client = _client_with_ws(workspace_id=1)

    with (
        patch("backend.database.vector_db.delete_vector_store_sources", delete_sources_mock),
        patch("backend.database.vector_db.delete_vector_store_documents", delete_docs_mock),
    ):
        # Exact path still referenced by Conversation 2
        monkeypatch.setattr(ingestion_router, "get_document_paths_for_file", AsyncMock(return_value=[str(shared_file)]))
        monkeypatch.setattr(ingestion_router, "get_document_paths_for_workspace", AsyncMock(return_value=[str(shared_file)]))
        resp_exact = client.delete("/ingestion/file", params={"filename": "shared.pdf", "conversation_id": 1})
        assert resp_exact.status_code == 200, resp_exact.text
        assert shared_file.exists()
        delete_sources_mock.assert_not_called()
        delete_docs_mock.assert_not_called()

        # Different path format resolving to the same physical file
        monkeypatch.setattr(
            ingestion_router,
            "get_document_paths_for_file",
            AsyncMock(return_value=["uploads/ws_1/slot1/shared.pdf"]),
        )
        monkeypatch.setattr(ingestion_router, "get_document_paths_for_workspace", AsyncMock(return_value=[str(shared_file)]))
        resp_alias = client.delete("/ingestion/file", params={"filename": "shared.pdf", "conversation_id": 1})
        assert resp_alias.status_code == 200, resp_alias.text
        assert shared_file.exists()
        delete_sources_mock.assert_not_called()
        delete_docs_mock.assert_not_called()


def test_delete_file_deletes_only_orphaned_sources_when_unreferenced(isolated_storage, monkeypatch):
    orphan_file = isolated_storage["upload_dir"] / "ws_1" / "slot2" / "orphan.pdf"
    orphan_file.parent.mkdir(parents=True, exist_ok=True)
    orphan_file.write_bytes(b"orphan pdf bytes")

    shared_source = str(isolated_storage["upload_dir"] / "ws_1" / "extracted_frames" / "orphan.pdf")
    # Distinct upload paths with identical basename now fail safely with 409 Conflict (H-04).
    # Verify a non-upload/shared ref in remaining_ws_paths is preserved and never deleted from Chroma.
    orphan_frame_source = str(isolated_storage["storage_dir"] / "extracted_frames" / "ws_1" / "slot2" / "orphan_frame_001.jpg")

    monkeypatch.setattr(ingestion_router, "verify_conversation_owner", AsyncMock(return_value=True))
    monkeypatch.setattr(ingestion_router, "delete_document_chunks", AsyncMock(return_value=3))
    monkeypatch.setattr(
        ingestion_router,
        "get_document_paths_for_file",
        AsyncMock(return_value=[str(orphan_file), orphan_frame_source]),
    )
    monkeypatch.setattr(
        ingestion_router,
        "get_document_paths_for_workspace",
        AsyncMock(return_value=[orphan_frame_source]),
    )
    monkeypatch.setattr(ingestion_router, "is_storage_path_referenced_by_other_workspace", AsyncMock(return_value=False))

    delete_sources_mock = MagicMock()
    delete_docs_mock = MagicMock()
    client = _client_with_ws(workspace_id=1)

    with (
        patch("backend.database.vector_db.delete_vector_store_sources", delete_sources_mock),
        patch("backend.database.vector_db.delete_vector_store_documents", delete_docs_mock),
    ):
        resp = client.delete("/ingestion/file", params={"filename": "orphan.pdf", "conversation_id": 1})

    assert resp.status_code == 200, resp.text
    assert not orphan_file.exists()
    delete_docs_mock.assert_not_called()
    delete_sources_mock.assert_called_once_with([str(orphan_file)], workspace_id=1)


def test_delete_file_workspace_wide_deletes_orphaned_sources_without_legacy_helper(isolated_storage, monkeypatch):
    ws_file = isolated_storage["upload_dir"] / "ws_1" / "slot4" / "solo.txt"
    ws_file.parent.mkdir(parents=True, exist_ok=True)
    ws_file.write_bytes(b"solo")

    monkeypatch.setattr(ingestion_router, "delete_document_chunks", AsyncMock(return_value=1))
    monkeypatch.setattr(ingestion_router, "get_document_paths_for_file", AsyncMock(return_value=[str(ws_file)]))
    monkeypatch.setattr(ingestion_router, "is_storage_path_referenced_by_other_workspace", AsyncMock(return_value=False))

    delete_sources_mock = MagicMock()
    delete_docs_mock = MagicMock()
    client = _client_with_ws(workspace_id=1)

    with (
        patch("backend.database.vector_db.delete_vector_store_sources", delete_sources_mock),
        patch("backend.database.vector_db.delete_vector_store_documents", delete_docs_mock),
    ):
        resp = client.delete("/ingestion/file", params={"filename": "solo.txt"})

    assert resp.status_code == 200, resp.text
    assert not ws_file.exists()
    delete_docs_mock.assert_not_called()
    delete_sources_mock.assert_called_once_with([str(ws_file)], workspace_id=1)


@pytest.mark.asyncio
async def test_delete_file_offloads_vector_delete_and_surfaces_chroma_error(isolated_storage, monkeypatch):
    from fastapi import HTTPException

    ws_file = isolated_storage["upload_dir"] / "ws_1" / "slot5" / "offload.txt"
    ws_file.parent.mkdir(parents=True, exist_ok=True)
    ws_file.write_bytes(b"offload")

    main_thread_id = threading.get_ident()
    observed = {}

    def fake_delete_sources(sources, workspace_id=None):
        observed["thread_id"] = threading.get_ident()
        observed["args"] = (sources, workspace_id)

    monkeypatch.setattr(ingestion_router, "delete_document_chunks", AsyncMock(return_value=1))
    monkeypatch.setattr(ingestion_router, "get_document_paths_for_file", AsyncMock(return_value=[str(ws_file)]))
    monkeypatch.setattr(ingestion_router, "is_storage_path_referenced_by_other_workspace", AsyncMock(return_value=False))

    with patch("backend.database.vector_db.delete_vector_store_sources", side_effect=fake_delete_sources):
        resp = await ingestion_router.delete_file(
            filename="offload.txt",
            conversation_id=None,
            current_user={"workspace_id": 1},
        )

    assert resp.status == 200
    assert observed["thread_id"] != main_thread_id
    assert observed["args"] == ([str(ws_file)], 1)
    assert not ws_file.exists()

    # Chroma error stops physical deletion and returns HTTP 500
    ws_file.parent.mkdir(parents=True, exist_ok=True)
    ws_file.write_bytes(b"keep-on-error")
    with patch("backend.database.vector_db.delete_vector_store_sources", side_effect=RuntimeError("chroma boom")):
        with pytest.raises(HTTPException) as exc_info:
            await ingestion_router.delete_file(
                filename="offload.txt",
                conversation_id=None,
                current_user={"workspace_id": 1},
            )
    assert exc_info.value.status_code == 500
    assert ws_file.exists()
