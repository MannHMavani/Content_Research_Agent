import asyncio
import importlib.util
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.documents import Document as LCDocument
from sqlalchemy import UniqueConstraint
from sqlalchemy.dialects import postgresql

from backend.config.settings import settings
from backend.database import database, models, retriever, vector_db


def _compile_pg(stmt) -> str:
    return str(stmt.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}))


class _FakeScalars(list):
    def all(self):
        return list(self)


def _make_result(scalars=None, rows=None, scalar=None):
    res = MagicMock()
    res.scalar_one_or_none.return_value = scalar
    if scalars is not None:
        res.scalars.return_value = _FakeScalars(scalars)
    else:
        res.scalars.return_value = _FakeScalars([])
    if rows is not None:
        res.all.return_value = list(rows)
        res.__iter__.return_value = iter(rows)
    else:
        res.all.return_value = []
        res.__iter__.return_value = iter([])
    return res


def _session_factory_from(session):
    cm = AsyncMock()
    cm.__aenter__.return_value = session
    cm.__aexit__.return_value = False
    return lambda: cm


def test_conversation_document_model_metadata():
    assert hasattr(models, "ConversationDocument"), "ConversationDocument ORM model missing"
    cls = models.ConversationDocument
    table = cls.__table__

    assert table.name == "conversation_documents"
    assert {"id", "conversation_id", "document_id", "created_at"}.issubset(table.c.keys())

    conv_col = table.c.conversation_id
    doc_col = table.c.document_id
    assert conv_col.nullable is False
    assert doc_col.nullable is False
    assert conv_col.index is True
    assert doc_col.index is True

    conv_fks = list(conv_col.foreign_keys)
    doc_fks = list(doc_col.foreign_keys)
    assert len(conv_fks) == 1
    assert conv_fks[0].target_fullname == "conversations.id"
    assert conv_fks[0].ondelete == "CASCADE"
    assert len(doc_fks) == 1
    assert doc_fks[0].target_fullname == "documents.id"
    assert doc_fks[0].ondelete == "CASCADE"

    unique_constraints = [
        c for c in table.constraints
        if isinstance(c, UniqueConstraint) and c.name == "uq_conversation_document"
    ]
    assert len(unique_constraints) == 1
    assert [col.name for col in unique_constraints[0].columns] == ["conversation_id", "document_id"]


def test_alembic_migration_imports_and_defines_upgrade_downgrade():
    mig_path = (
        Path(__file__).resolve().parent.parent
        / "alembic"
        / "versions"
        / "f3a7b9c1d2e5_add_conversation_documents.py"
    )
    assert mig_path.exists(), f"Missing migration file: {mig_path}"

    spec = importlib.util.spec_from_file_location("mig_conversation_documents", mig_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod.revision == "f3a7b9c1d2e5"
    assert mod.down_revision == "e8c91a72b3d4"

    fake_op = MagicMock()
    with patch.object(mod, "op", fake_op):
        mod.upgrade()
        fake_op.create_table.assert_called_once()
        assert fake_op.create_table.call_args.args[0] == "conversation_documents"
        assert fake_op.create_index.call_count == 2
        fake_op.execute.assert_called_once()
        sql_text = str(fake_op.execute.call_args.args[0])
        assert "INSERT INTO conversation_documents" in sql_text
        assert "^[1-9][0-9]{0,8}$" in sql_text
        assert "ON CONFLICT" in sql_text.upper()

        fake_op.reset_mock()
        mod.downgrade()
        fake_op.drop_table.assert_called_once_with("conversation_documents")


def test_search_vector_store_scoping(monkeypatch):
    fake_db = MagicMock()
    fake_db.similarity_search.return_value = [LCDocument(page_content="hit", metadata={"source": "a.pdf"})]
    get_vs = MagicMock(return_value=fake_db)
    monkeypatch.setattr(vector_db, "get_vector_store", get_vs)

    # Empty allowed_sources must short-circuit without touching Chroma
    assert vector_db.search_vector_store("q", workspace_id=1, k=5, allowed_sources=[]) == []
    get_vs.assert_not_called()

    # Single source -> exact match filter
    vector_db.search_vector_store("q", workspace_id=1, k=3, allowed_sources=["a.pdf"])
    fake_db.similarity_search.assert_called_with("q", k=3, filter={"source": "a.pdf"})

    # Multiple sources -> $in filter
    fake_db.reset_mock()
    vector_db.search_vector_store("q", workspace_id=1, k=4, allowed_sources=["a.pdf", "b.pdf"])
    fake_db.similarity_search.assert_called_with("q", k=4, filter={"source": {"$in": ["a.pdf", "b.pdf"]}})

    # Fallback to conversation_id when allowed_sources is None
    fake_db.reset_mock()
    vector_db.search_vector_store("q", workspace_id=1, k=5, conversation_id=7, allowed_sources=None)
    fake_db.similarity_search.assert_called_with("q", k=5, filter={"conversation_id": 7})

    # Workspace-wide -> no filter
    fake_db.reset_mock()
    vector_db.search_vector_store("q", workspace_id=1, k=5)
    fake_db.similarity_search.assert_called_with("q", k=5)


@pytest.mark.asyncio
async def test_search_documents_empty_tokens_and_no_fallback(monkeypatch):
    session = AsyncMock()
    factory_calls = 0

    def counting_factory():
        nonlocal factory_calls
        factory_calls += 1
        cm = AsyncMock()
        cm.__aenter__.return_value = session
        cm.__aexit__.return_value = False
        return cm

    monkeypatch.setattr(database, "AsyncSessionLocal", counting_factory)

    # Empty / punctuation-only queries return [] without querying DB
    assert await database.search_documents("", workspace_id=1, limit=5, conversation_id=10) == []
    assert await database.search_documents("!!! ??? ...", workspace_id=1, limit=5) == []
    assert factory_calls == 0

    # Zero FTS matches must return [] and NOT fall back to "newest 5 docs"
    executed_compiled = []

    async def fake_execute(stmt):
        compiled = stmt.compile(dialect=postgresql.dialect())
        executed_compiled.append((str(compiled), dict(compiled.params)))
        return _make_result(rows=[])

    session.execute.side_effect = fake_execute
    results = await database.search_documents("nonexistentterm", workspace_id=1, limit=5, conversation_id=10)

    assert results == []
    assert len(executed_compiled) == 1
    sql, params = executed_compiled[0]
    assert "to_tsquery" in sql
    assert "conversation_documents" in sql
    assert "conversation_documents.conversation_id =" in sql
    assert 10 in params.values()

    # Workspace-wide search omits conversation_documents join
    executed_compiled.clear()
    await database.search_documents("alpha", workspace_id=1, limit=5, conversation_id=None)
    assert len(executed_compiled) == 1
    assert "conversation_documents" not in executed_compiled[0][0]


@pytest.mark.asyncio
async def test_hybrid_retriever_offloads_vector_search_and_scopes_conversation(monkeypatch):
    main_thread_id = threading.get_ident()
    observed = {}

    def fake_search_vector(query, workspace_id=None, k=5, conversation_id=None, allowed_sources=None):
        observed["vector_thread_id"] = threading.get_ident()
        observed["vector_args"] = (query, workspace_id, k, conversation_id, allowed_sources)
        return [LCDocument(page_content="vec", metadata={"source": "doc1.pdf"})]

    fake_sources = AsyncMock(return_value=["doc1.pdf", "doc2.pdf"])
    fake_search_docs = AsyncMock(return_value=[("kw", {"source": "doc1.pdf"})])
    fake_search_kg = AsyncMock(return_value=[])

    monkeypatch.setattr(retriever, "search_vector_store", fake_search_vector)
    monkeypatch.setattr(retriever, "get_conversation_document_sources", fake_sources)
    monkeypatch.setattr(retriever, "search_documents", fake_search_docs)
    monkeypatch.setattr(retriever, "search_knowledge_graph", fake_search_kg)

    # Scoped conversation
    r = retriever.HybridRetriever(k=4, conversation_id=5, workspace_id=2)
    docs = await r._aget_relevant_documents("test query")
    assert len(docs) == 2
    assert observed["vector_thread_id"] != main_thread_id
    assert observed["vector_args"] == ("test query", 2, 4, 5, ["doc1.pdf", "doc2.pdf"])
    fake_sources.assert_awaited_once_with(2, 5)
    fake_search_docs.assert_awaited_once_with("test query", workspace_id=2, limit=4, conversation_id=5)
    fake_search_kg.assert_awaited_once_with("test query", conversation_id=5, workspace_id=2, limit=10)

    # conversation_id=0 normalizes to None
    fake_sources.reset_mock()
    fake_search_docs.reset_mock()
    fake_search_kg.reset_mock()
    r0 = retriever.HybridRetriever(k=3, conversation_id=0, workspace_id=2)
    await r0._aget_relevant_documents("workspace query")
    assert observed["vector_thread_id"] != main_thread_id
    assert observed["vector_args"] == ("workspace query", 2, 3, None, None)
    fake_sources.assert_not_awaited()
    fake_search_docs.assert_awaited_once_with("workspace query", workspace_id=2, limit=3, conversation_id=None)
    fake_search_kg.assert_awaited_once_with("workspace query", conversation_id=None, workspace_id=2, limit=10)

    # Failing source lookup fails closed (does not run unfiltered vector search)
    called_after_fail = {"flag": False}

    def fail_guard(*_args, **_kwargs):
        called_after_fail["flag"] = True
        return []

    monkeypatch.setattr(retriever, "search_vector_store", fail_guard)
    monkeypatch.setattr(retriever, "get_conversation_document_sources", AsyncMock(side_effect=RuntimeError("db down")))
    docs_fail = await r._aget_relevant_documents("secret query")
    assert called_after_fail["flag"] is False
    assert all(d.page_content != "vec" for d in docs_fail)


@pytest.mark.asyncio
async def test_delete_document_chunks_preserves_shared_document_until_last_unlink(monkeypatch):
    # Shared state representing DB tables in-memory
    db_docs = {101: SimpleNamespace(id=101, workspace_id=1, metadata_json={"source": "/u/shared.pdf", "conversation_id": 1})}
    db_links = {(1, 101), (2, 101)}
    deleted_doc_ids = []
    deleted_kg_chunk_ids = []

    class _StatefulSession(AsyncMock):
        async def execute(self, stmt):
            sql = _compile_pg(stmt)
            if sql.startswith("SELECT documents.id"):
                # Docs linked to the queried conversation_id
                target_conv = 1 if "conversation_documents.conversation_id = 1" in sql else 2
                matched = [doc for did, doc in db_docs.items() if (target_conv, did) in db_links]
                return _make_result(scalars=matched)
            if sql.startswith("DELETE FROM conversation_documents"):
                target_conv = 1 if "conversation_documents.conversation_id = 1" in sql else 2
                for key in list(db_links):
                    if key[0] == target_conv and key[1] in db_docs:
                        db_links.remove(key)
                return _make_result()
            if sql.startswith("SELECT conversation_documents.document_id"):
                remaining = [did for (_cid, did) in db_links]
                return _make_result(scalars=remaining)
            if sql.startswith("DELETE FROM knowledge_graph"):
                deleted_kg_chunk_ids.append(sql)
                return _make_result()
            if sql.startswith("DELETE FROM documents"):
                deleted_doc_ids.append(sql)
                db_docs.pop(101, None)
                return _make_result()
            raise AssertionError(f"Unexpected SQL: {sql}")

    monkeypatch.setattr(database, "AsyncSessionLocal", _session_factory_from(_StatefulSession()))

    # Deleting from Conv 1 only unlinks Conv 1; Document 101 survives
    count1 = await database.delete_document_chunks("shared.pdf", workspace_id=1, conversation_id=1)
    assert count1 == 1
    assert (1, 101) not in db_links
    assert (2, 101) in db_links
    assert 101 in db_docs
    assert deleted_doc_ids == []
    assert deleted_kg_chunk_ids == []

    # Deleting from Conv 2 removes the last link and deletes KG + Document 101
    count2 = await database.delete_document_chunks("shared.pdf", workspace_id=1, conversation_id=2)
    assert count2 == 1
    assert db_links == set()
    assert 101 not in db_docs
    assert len(deleted_kg_chunk_ids) == 1
    assert len(deleted_doc_ids) == 1


@pytest.mark.asyncio
async def test_link_document_to_conversation_idempotent(monkeypatch):
    docs_rows = [
        (10, {"source": "/uploads/ws_1/report.pdf", "content_hash": "abc123", "conversation_id": 1}),
        (11, {"source": "/uploads/ws_1/report.pdf", "content_hash": "abc123", "conversation_id": 1}),
        (12, {"source": "/uploads/ws_1/other.pdf", "content_hash": "xyz999", "conversation_id": 1}),
    ]
    existing_links = {(1, 10), (1, 11)}
    inserted_sqls = []

    class _LinkSession(AsyncMock):
        async def execute(self, stmt):
            sql = _compile_pg(stmt)
            if sql.startswith("SELECT conversations.id"):
                return _make_result(scalar=2)
            if sql.startswith("SELECT documents.id, documents.metadata_json"):
                return _make_result(rows=docs_rows)
            if sql.startswith("SELECT conversation_documents.document_id"):
                conv_id = 2 if "conversation_documents.conversation_id = 2" in sql else 1
                ids = [did for (cid, did) in existing_links if cid == conv_id]
                return _make_result(scalars=ids)
            if sql.startswith("INSERT INTO conversation_documents"):
                inserted_sqls.append(sql)
                assert "ON CONFLICT" in sql.upper()
                if "(2, 10)" in sql:
                    existing_links.add((2, 10))
                if "(2, 11)" in sql:
                    existing_links.add((2, 11))
                return _make_result()
            raise AssertionError(f"Unexpected SQL: {sql}")

    monkeypatch.setattr(database, "AsyncSessionLocal", _session_factory_from(_LinkSession()))

    # No match -> None
    miss = await database.link_document_to_conversation(
        workspace_id=1, content_hash="missing", target_conversation_id=2
    )
    assert miss is None

    # First link -> creates 2 new links
    res1 = await database.link_document_to_conversation(
        workspace_id=1, content_hash="abc123", target_conversation_id=2
    )
    assert res1 == {
        "linked": True,
        "filename": "report.pdf",
        "chunks_count": 2,
        "newly_linked": 2,
    }
    assert len(inserted_sqls) == 1

    # Second link -> idempotent, newly_linked == 0, no duplicate INSERT
    res2 = await database.link_document_to_conversation(
        workspace_id=1, content_hash="abc123", target_conversation_id=2
    )
    assert res2 == {
        "linked": True,
        "filename": "report.pdf",
        "chunks_count": 2,
        "newly_linked": 0,
    }
    assert len(inserted_sqls) == 1

    # Partial existing link -> only inserts the missing row
    existing_links.remove((2, 11))
    res3 = await database.link_document_to_conversation(
        workspace_id=1, canonical_url=None, filename="report.pdf", target_conversation_id=2
    )
    assert res3 == {
        "linked": True,
        "filename": "report.pdf",
        "chunks_count": 2,
        "newly_linked": 1,
    }
    assert len(inserted_sqls) == 2


@pytest.mark.asyncio
async def test_add_documents_and_delete_documents_by_ids(monkeypatch):
    added_objects = []
    next_id = {"val": 50}

    class _AddSession(AsyncMock):
        def add(self, obj):
            added_objects.append(obj)

        async def flush(self):
            for obj in added_objects:
                if isinstance(obj, models.Document) and obj.id is None:
                    obj.id = next_id["val"]
                    next_id["val"] += 1

    add_session = _AddSession()
    monkeypatch.setattr(database, "AsyncSessionLocal", _session_factory_from(add_session))

    ids = await database.add_documents(
        [
            LCDocument(page_content="chunk 1", metadata={"source": "a.pdf", "conversation_id": 7}),
            LCDocument(page_content="chunk 2", metadata={"source": "a.pdf"}),
        ],
        workspace_id=1,
        conversation_id=None,
    )
    assert ids == [50, 51]
    links = [o for o in added_objects if isinstance(o, models.ConversationDocument)]
    assert len(links) == 1
    assert links[0].conversation_id == 7
    assert links[0].document_id == 50

    # Explicit conversation_id overrides metadata fallback
    added_objects.clear()
    ids2 = await database.add_documents(
        [LCDocument(page_content="chunk 3", metadata={"source": "b.pdf", "conversation_id": 7})],
        workspace_id=1,
        conversation_id=9,
    )
    assert ids2 == [52]
    links2 = [o for o in added_objects if isinstance(o, models.ConversationDocument)]
    assert len(links2) == 1
    assert links2[0].conversation_id == 9
    assert links2[0].document_id == 52

    # delete_documents_by_ids deletes only workspace-owned KG + Document rows
    sql_log = []

    class _DelSession(AsyncMock):
        async def execute(self, stmt):
            sql = _compile_pg(stmt)
            sql_log.append(sql)
            if sql.startswith("SELECT documents.id"):
                return _make_result(scalars=[50, 51])
            return _make_result()

    monkeypatch.setattr(database, "AsyncSessionLocal", _session_factory_from(_DelSession()))
    deleted = await database.delete_documents_by_ids([50, 51, 999], workspace_id=1)
    assert deleted == 2
    assert len(sql_log) == 3
    assert "DELETE FROM knowledge_graph" in sql_log[1]
    assert "DELETE FROM documents" in sql_log[2]


@pytest.mark.asyncio
async def test_get_conversation_document_sources_and_file_queries(monkeypatch):
    executed = []

    class _ReadSession(AsyncMock):
        def __init__(self, responses):
            super().__init__()
            self._responses = list(responses)

        async def execute(self, stmt):
            executed.append(_compile_pg(stmt))
            return self._responses.pop(0)

    # 1. Primary path returns distinct sources from ConversationDocument join
    s1 = _ReadSession([_make_result(scalars=[
        {"source": "/uploads/ws_1/a.pdf"},
        {"source": "/uploads/ws_1/a.pdf"},
        {"source": "/uploads/ws_1/b.pdf"},
    ])])
    monkeypatch.setattr(database, "AsyncSessionLocal", _session_factory_from(s1))
    assert await database.get_conversation_document_sources(1, 5) == [
        "/uploads/ws_1/a.pdf",
        "/uploads/ws_1/b.pdf",
    ]
    assert "conversation_documents" in executed[-1]

    # 2. Fallback path checks unbackfilled rows only (outerjoin IS NULL)
    executed.clear()
    s2 = _ReadSession([
        _make_result(scalars=[]),
        _make_result(scalars=[
            {"source": "/uploads/ws_1/legacy.pdf", "conversation_id": 5},
            {"source": "/uploads/ws_1/other.pdf", "conversation_id": 9},
        ]),
    ])
    monkeypatch.setattr(database, "AsyncSessionLocal", _session_factory_from(s2))
    assert await database.get_conversation_document_sources(1, 5) == ["/uploads/ws_1/legacy.pdf"]
    assert "LEFT OUTER JOIN conversation_documents" in executed[-1]
    assert "conversation_documents.id IS NULL" in executed[-1]

    # 3. get_files_for_workspace & get_document_paths_for_file join ConversationDocument
    executed.clear()
    s3 = _ReadSession([
        _make_result(scalars=[{"source": "/uploads/ws_1/shared.pdf", "conversation_id": 1}]),
    ])
    monkeypatch.setattr(database, "AsyncSessionLocal", _session_factory_from(s3))
    assert await database.get_files_for_workspace(1, conversation_id=2) == ["shared.pdf"]
    assert "JOIN conversation_documents" in executed[-1]
    assert "conversation_documents.conversation_id = 2" in executed[-1]

    executed.clear()
    s4 = _ReadSession([
        _make_result(scalars=[{
            "source": "/uploads/ws_1/video.mp4",
            "frame_path": "/extracted_frames/ws_1/f1.jpg",
        }]),
    ])
    monkeypatch.setattr(database, "AsyncSessionLocal", _session_factory_from(s4))
    assert await database.get_document_paths_for_file("video.mp4", workspace_id=1, conversation_id=2) == [
        "/uploads/ws_1/video.mp4",
        "/extracted_frames/ws_1/f1.jpg",
    ]
    assert "JOIN conversation_documents" in executed[-1]
    assert "conversation_documents.conversation_id = 2" in executed[-1]


@pytest.mark.asyncio
async def test_delete_conversation_preserves_shared_doc_and_file(tmp_path, monkeypatch):
    storage_dir = tmp_path / "storage"
    upload_dir = storage_dir / "uploads"
    ws1_dir = upload_dir / "ws_1" / "slot"
    ws1_dir.mkdir(parents=True, exist_ok=True)
    shared_file = ws1_dir / "shared.pdf"
    shared_file.write_text("shared", encoding="utf-8")
    exclusive_file = ws1_dir / "exclusive.pdf"
    exclusive_file.write_text("exclusive", encoding="utf-8")

    monkeypatch.setattr(settings, "STORAGE_DIR", str(storage_dir))
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(upload_dir))
    mock_delete_conv_vs = MagicMock()
    mock_delete_sources_vs = MagicMock()
    monkeypatch.setattr("backend.database.vector_db.delete_vector_store_conversation", mock_delete_conv_vs)
    monkeypatch.setattr("backend.database.vector_db.delete_vector_store_sources", mock_delete_sources_vs)

    slot_a_report = ws1_dir / "report.pdf"
    slot_a_report.write_text("slot a report", encoding="utf-8")
    slot_b_dir = upload_dir / "ws_1" / "slot_b"
    slot_b_dir.mkdir(parents=True, exist_ok=True)
    slot_b_report = slot_b_dir / "report.pdf"
    slot_b_report.write_text("slot b report", encoding="utf-8")

    docs = [
        SimpleNamespace(id=1, metadata_json={"conversation_id": 10, "source": str(shared_file)}),
        SimpleNamespace(id=2, metadata_json={"conversation_id": 10, "source": str(exclusive_file)}),
        SimpleNamespace(id=3, metadata_json={"conversation_id": 10, "source": str(slot_a_report)}),
        SimpleNamespace(id=4, metadata_json={"conversation_id": 20, "source": str(slot_b_report)}),
    ]
    # Doc 1 shared (Conv 10 & 20); Doc 2 & 3 only Conv 10; Doc 4 only Conv 20 (same basename as Doc 3)
    link_rows = [(10, 1), (20, 1), (10, 2), (10, 3), (20, 4)]
    sql_log = []

    class _ConvDelSession(AsyncMock):
        async def execute(self, stmt):
            sql = _compile_pg(stmt)
            sql_log.append(sql)
            if sql.startswith("SELECT documents.id"):
                return _make_result(scalars=docs)
            if sql.startswith("SELECT conversation_documents.conversation_id"):
                return _make_result(rows=link_rows)
            return _make_result()

    monkeypatch.setattr(database, "AsyncSessionLocal", _session_factory_from(_ConvDelSession()))
    await database.delete_conversation(10, workspace_id=1)

    assert shared_file.exists()
    assert not exclusive_file.exists()
    assert slot_b_report.exists()
    mock_delete_conv_vs.assert_not_called()
    mock_delete_sources_vs.assert_called_once_with(
        sorted([str(exclusive_file), str(slot_a_report)]),
        workspace_id=1,
    )

    unlink_sqls = [s for s in sql_log if s.startswith("DELETE FROM conversation_documents")]
    doc_del_sqls = [s for s in sql_log if s.startswith("DELETE FROM documents")]
    assert len(unlink_sqls) == 1
    assert "1, 2, 3" in unlink_sqls[0]
    assert len(doc_del_sqls) == 1
    assert "documents.id IN (2, 3)" in doc_del_sqls[0]


def test_delete_vector_store_sources_uses_exact_where_filter(monkeypatch):
    fake_collection = MagicMock()
    fake_client = MagicMock()
    fake_client.get_collection.return_value = fake_collection
    monkeypatch.setattr(vector_db, "get_raw_chroma_client", lambda: fake_client)

    vector_db.delete_vector_store_sources(
        ["", None, "/uploads/ws_1/a/report.pdf", "/uploads/ws_1/a/report.pdf", "/uploads/ws_1/b/report.pdf"],
        workspace_id=3,
    )
    fake_client.get_collection.assert_called_once_with("workspace_3")
    assert fake_collection.delete.call_args_list == [
        ((), {"where": {"source": "/uploads/ws_1/a/report.pdf"}}),
        ((), {"where": {"source": "/uploads/ws_1/b/report.pdf"}}),
    ]

    fake_client.reset_mock()
    vector_db.delete_vector_store_sources([], workspace_id=3)
    fake_client.get_collection.assert_not_called()


def test_delete_vector_store_sources_missing_collection_and_error_propagation(monkeypatch):
    import chromadb.errors

    fake_client = MagicMock()
    monkeypatch.setattr(vector_db, "get_raw_chroma_client", lambda: fake_client)

    # Missing collection (NotFoundError) returns cleanly
    fake_client.get_collection.side_effect = chromadb.errors.NotFoundError("Collection [workspace_3] does not exist")
    assert vector_db.delete_vector_store_sources(["/uploads/ws_3/a.pdf"], workspace_id=3) is None

    # Missing collection message (ValueError) returns cleanly
    fake_client.get_collection.side_effect = ValueError("Collection workspace_3 does not exist")
    assert vector_db.delete_vector_store_sources(["/uploads/ws_3/a.pdf"], workspace_id=3) is None

    # Unexpected get_collection error must propagate
    fake_client.get_collection.side_effect = RuntimeError("chroma backend unavailable")
    with pytest.raises(RuntimeError, match="chroma backend unavailable"):
        vector_db.delete_vector_store_sources(["/uploads/ws_3/a.pdf"], workspace_id=3)

    # Unexpected collection.delete error must propagate
    fake_collection = MagicMock()
    fake_collection.delete.side_effect = RuntimeError("chroma delete failed")
    fake_client.get_collection.side_effect = None
    fake_client.get_collection.return_value = fake_collection
    with pytest.raises(RuntimeError, match="chroma delete failed"):
        vector_db.delete_vector_store_sources(["/uploads/ws_3/a.pdf"], workspace_id=3)


@pytest.mark.asyncio
async def test_link_document_to_conversation_priority_matching_and_non_string_source(monkeypatch):
    docs_rows = [
        (201, {"source": "/uploads/ws_1/slot_a/report.pdf", "content_hash": "hash_a", "conversation_id": 1}),
        (202, {"source": "/uploads/ws_1/slot_b/report.pdf", "content_hash": "hash_b", "conversation_id": 1}),
        (203, {"source": None, "content_hash": "hash_null_src", "conversation_id": 1}),
        (204, {"source": 12345, "content_hash": "hash_int_src", "conversation_id": 1}),
    ]
    inserted_sqls = []

    class _PrioritySession(AsyncMock):
        async def execute(self, stmt):
            sql = _compile_pg(stmt)
            if sql.startswith("SELECT conversations.id"):
                return _make_result(scalar=2)
            if sql.startswith("SELECT documents.id, documents.metadata_json"):
                return _make_result(rows=docs_rows)
            if sql.startswith("SELECT conversation_documents.document_id"):
                return _make_result(scalars=[])
            if sql.startswith("INSERT INTO conversation_documents"):
                inserted_sqls.append(sql)
                return _make_result()
            raise AssertionError(f"Unexpected SQL: {sql}")

    monkeypatch.setattr(database, "AsyncSessionLocal", _session_factory_from(_PrioritySession()))

    # Both hash_a and filename="report.pdf" provided: must link ONLY doc 201 (not doc 202)
    res_hash = await database.link_document_to_conversation(
        workspace_id=1,
        content_hash="hash_a",
        filename="report.pdf",
        target_conversation_id=2,
    )
    assert res_hash == {
        "linked": True,
        "filename": "report.pdf",
        "chunks_count": 1,
        "newly_linked": 1,
    }
    assert "(2, 201)" in inserted_sqls[-1]
    assert "(2, 202)" not in inserted_sqls[-1]

    # Non-string metadata["source"] (None / int) must not crash basename check
    res_null = await database.link_document_to_conversation(
        workspace_id=1,
        content_hash="hash_null_src",
        filename="fallback.pdf",
        target_conversation_id=2,
    )
    assert res_null == {
        "linked": True,
        "filename": "fallback.pdf",
        "chunks_count": 1,
        "newly_linked": 1,
    }

    res_int = await database.link_document_to_conversation(
        workspace_id=1,
        filename="report.pdf",
        target_conversation_id=2,
    )
    assert res_int == {
        "linked": True,
        "filename": "report.pdf",
        "chunks_count": 2,
        "newly_linked": 2,
    }

    # Conflicting content_hash must NOT fall back to matching an unrelated doc by filename
    conflict_rows = [
        (301, {"source": "/uploads/ws_1/slot_b/report.pdf", "content_hash": "hash_b", "conversation_id": 1}),
        (302, {"source": "/uploads/ws_1/slot_c/page.txt", "canonical_url": "https://b.example/post", "conversation_id": 1}),
    ]

    class _ConflictSession(AsyncMock):
        async def execute(self, stmt):
            sql = _compile_pg(stmt)
            if sql.startswith("SELECT conversations.id"):
                return _make_result(scalar=2)
            if sql.startswith("SELECT documents.id, documents.metadata_json"):
                return _make_result(rows=conflict_rows)
            raise AssertionError(f"Should not query links or insert on conflict: {sql}")

    monkeypatch.setattr(database, "AsyncSessionLocal", _session_factory_from(_ConflictSession()))
    assert (
        await database.link_document_to_conversation(
            workspace_id=1,
            content_hash="hash_a",
            filename="report.pdf",
            target_conversation_id=2,
        )
        is None
    )
    assert (
        await database.link_document_to_conversation(
            workspace_id=1,
            canonical_url="https://a.example/post",
            filename="page.txt",
            target_conversation_id=2,
        )
        is None
    )
