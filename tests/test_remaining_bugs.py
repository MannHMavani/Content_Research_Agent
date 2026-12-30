import importlib.util
import json
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import HTTPException

from backend.agent import nodes
from backend.config.settings import Settings
from backend.database import database, vector_db
from backend.database.models import Conversation, Document, DocumentTask, KnowledgeGraph, Message
from backend.services.extractors import web_extractor
from backend.utils import ssrf_guard

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.asyncio
async def test_run_tool_budgets_context_and_sanitizes_exception(monkeypatch, caplog):
    captured = {}

    class FakeChain:
        async def ainvoke(self, payload):
            captured.update(payload)
            return "ok"

    huge_docs = [f"Doc {i}: " + ("x" * 2000) for i in range(6)]
    res = await nodes.run_tool({"documents": huge_docs, "question": "summarize"}, FakeChain(), "qa")
    assert res == {"generation": "ok"}
    assert len(captured["context"]) < 8200

    class BoomChain:
        async def ainvoke(self, payload):
            raise RuntimeError("SECRET_INTERNAL_TOKEN=/etc/secret")

    res_err = await nodes.run_tool({"documents": ["a"], "question": "q"}, BoomChain(), "qa")
    assert res_err == {"generation": "Error generating response. Please try again."}
    assert "SECRET_INTERNAL_TOKEN" not in res_err["generation"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "question",
    [
        "Is my spelling correct?",
        "What is your opinion on this paragraph?",
    ],
)
async def test_router_node_does_not_misroute_correct_or_opinion_to_insight(monkeypatch, question):
    fake_llm = object()
    monkeypatch.setattr(nodes, "get_llm", lambda streaming=False: fake_llm)

    class FakeResp:
        content = '{"category": "qa"}'

    class FakeChain:
        async def ainvoke(self, payload):
            return FakeResp()

    monkeypatch.setattr(nodes.PromptTemplate, "from_template", lambda _t: MagicMock(__or__=lambda _self, _llm: FakeChain()))
    res = await nodes.router_node({"question": question})
    assert res == {"generation": "qa"}


def test_ssrf_guard_rejects_port_zero():
    with pytest.raises(HTTPException) as exc:
        ssrf_guard.validate_public_url("http://example.com:0/path")
    assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_web_extractor_falls_back_to_utf8_on_unknown_charset(monkeypatch):
    monkeypatch.setattr(web_extractor, "validate_public_url_async", AsyncMock(return_value="https://example.com/page"))

    class FakeResponse:
        status_code = 200
        headers = {"content-type": "text/html; charset=nonexistent-encoding-xyz"}
        encoding = "nonexistent-encoding-xyz"

        async def aiter_bytes(self):
            yield b"<html><body><p>Hello world</p></body></html>"

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def stream(self, method, url, headers=None):
            return FakeResponse()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)
    final_url, html = await web_extractor.fetch_html_safely("https://example.com/page", headers={})
    assert final_url == "https://example.com/page"
    assert "Hello world" in html


def test_settings_expose_configurable_model_defaults():
    s = Settings()
    assert s.FALLBACK_LLM_MODEL
    assert s.TITLE_LLM_MODEL
    assert len(s.GEMINI_VISION_MODELS) >= 1


@pytest.mark.asyncio
async def test_check_content_duplicate_prioritizes_hash_and_guards_non_string_source(monkeypatch):
    fake_rows = [
        {"source": None, "content_hash": "hash_old", "conversation_id": 1},
        {"source": "/storage/uploads/ws_1/a/report.pdf", "content_hash": "hash_old", "conversation_id": 1},
    ]

    class FakeScalarResult:
        def scalars(self):
            return iter(fake_rows)

    class FakeSession:
        async def execute(self, stmt):
            return FakeScalarResult()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    monkeypatch.setattr(database, "AsyncSessionLocal", lambda: FakeSession())

    # Conflicting content_hash must NOT match older report.pdf by basename
    res = await database.check_content_duplicate(
        workspace_id=1,
        content_hash="hash_new",
        filename="report.pdf",
        conversation_id=1,
    )
    assert res is None

    # Exact content_hash matches cleanly even when a non-string source row is present
    res_match = await database.check_content_duplicate(
        workspace_id=1,
        content_hash="hash_old",
        filename="other.pdf",
        conversation_id=1,
    )
    assert res_match is not None
    assert res_match["duplicate"] is True
    assert res_match["chunks_count"] == 2
    assert res_match["filename"] == "report.pdf"


@pytest.mark.parametrize(
    "fn_name,args",
    [
        ("delete_vector_store_documents", ("doc.pdf", 1, 2)),
        ("delete_vector_store_conversation", (2, 1)),
        ("delete_all_vector_store_documents", (1,)),
    ],
)
def test_vector_db_delete_helpers_quiet_on_missing_and_propagate_errors(monkeypatch, fn_name, args):
    fn = getattr(vector_db, fn_name)

    missing_client = MagicMock()
    missing_client.get_collection.side_effect = ValueError("Collection does not exist")
    missing_client.delete_collection.side_effect = ValueError("Collection does not exist")
    monkeypatch.setattr(vector_db, "get_raw_chroma_client", lambda: missing_client)
    fn(*args)  # Quiet no-op on missing collection

    boom_client = MagicMock()
    boom_client.get_collection.side_effect = RuntimeError("disk I/O failure")
    boom_client.delete_collection.side_effect = RuntimeError("disk I/O failure")
    monkeypatch.setattr(vector_db, "get_raw_chroma_client", lambda: boom_client)
    with pytest.raises(RuntimeError, match="disk I/O failure"):
        fn(*args)


def test_models_and_missing_indexes_migration():
    assert Conversation.__table__.c.workspace_id.index is True
    assert Message.__table__.c.conversation_id.index is True
    assert Document.__table__.c.workspace_id.index is True
    assert KnowledgeGraph.__table__.c.conversation_id.index is True
    assert KnowledgeGraph.__table__.c.chunk_id.index is True
    assert DocumentTask.__table__.c.workspace_id.index is True
    assert DocumentTask.__table__.c.conversation_id.index is True
    assert any(idx.name == "ix_documents_search_vector" for idx in Document.__table__.indexes)

    mig_path = ROOT / "alembic" / "versions" / "a4b8c2d9e1f0_add_missing_indexes.py"
    spec = importlib.util.spec_from_file_location("mig_indexes", mig_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.down_revision == "f3a7b9c1d2e5"
    assert callable(mod.upgrade) and callable(mod.downgrade)


def test_frontend_honest_badges_multifile_and_media_timestamps():
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    script = (ROOT / "frontend" / "script.js").read_text(encoding="utf-8")

    assert "SOC 2 Compliant" not in html
    assert "Enterprise Security Certified" not in html
    assert "WorkOS SSO Authentication" in html
    assert 'id="file-upload" multiple' in html
    assert "Notification.requestPermission()" not in script
    assert "copyMessageText" in script
    assert "applyKnowledgeGraphTheme" in script

    # Extract and test parseMediaHref edge cases in Node
    runner = f"""
    const assert = require('node:assert/strict');
    const fs = require('node:fs');
    const src = fs.readFileSync({json.dumps(str(ROOT / "frontend" / "script.js"))}, 'utf8');
    function extractFn(name) {{
        const start = src.indexOf('function ' + name + '(');
        assert.ok(start >= 0, 'missing ' + name);
        let depth = 0, inBody = false;
        for (let i = start; i < src.length; i++) {{
            if (src[i] === '{{') {{ depth++; inBody = true; }}
            else if (src[i] === '}}') {{ depth--; if (inBody && depth === 0) return src.slice(start, i + 1); }}
        }}
        throw new Error('unterminated ' + name);
    }}
    const VIDEO_MEDIA_EXTENSIONS = new Set([".mp4", ".mov", ".mkv", ".webm"]);
    eval(extractFn('sanitizeUrl'));
    eval(extractFn('parseMediaHref'));

    assert.equal(parseMediaHref("media://uploads/ws_1/abc/clip.mp4#t=01:20").startSeconds, 80);
    assert.equal(parseMediaHref("media://uploads/ws_1/abc/clip.mp4#t=45s").startSeconds, 45);
    assert.equal(parseMediaHref("media://uploads/ws_1/./clip.mp4#t=10"), null);
    console.log("OK");
    """
    proc = subprocess.run(["node", "-e", runner], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "OK"


def test_login_overlay_dark_mode_pill_and_theme_toggle():
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    assert 'id="login-theme-toggle"' in html
    assert "handleThemeToggle" in html
    assert "left-[calc(50%+94px)]" in html
    assert "top-0 -right-32" not in html
    assert 'color:#0f172a;letter-spacing:-0.5px' not in html
    assert 'color:#0f172a;" class="dark:text-white"' not in html
    assert 'text-slate-900 dark:text-white' in html


def test_paste_strips_duplicate_extension_and_hashes_utf8_bytes(tmp_path):
    from unittest.mock import AsyncMock, patch
    from fastapi.testclient import TestClient
    import main as app_main
    from backend.services.deduplication import compute_bytes_sha256, compute_file_sha256
    from backend.utils.dependencies import get_current_user

    client = TestClient(app_main.app)
    app_main.app.dependency_overrides[get_current_user] = lambda: {"user_id": 1, "workspace_id": 1}
    try:
        saved_paths = []
        raw_text = "Hello world\n  second line  \n"
        expected_hash = compute_bytes_sha256(raw_text.encode("utf-8"))

        def _fake_alloc(ws_id, name):
            p = tmp_path / name
            saved_paths.append((name, p))
            return name, str(p)

        seen_hashes = []

        async def _fake_dup(workspace_id, content_hash=None, canonical_url=None, filename=None, conversation_id=None):
            seen_hashes.append(content_hash)
            return None

        with (
            patch("backend.routers.ingestion_router.verify_conversation_owner", new=AsyncMock(return_value=True)),
            patch("backend.routers.ingestion_router.check_content_duplicate", side_effect=_fake_dup),
            patch("backend.routers.ingestion_router.allocate_workspace_upload_path", side_effect=_fake_alloc),
            patch("backend.routers.ingestion_router.create_document_task", new=AsyncMock(return_value=123)),
            patch("backend.routers.ingestion_router.process_document_background", new=AsyncMock()),
        ):
            r = client.post(
                "/ingestion/paste",
                json={"filename": "notes.txt", "text": raw_text, "conversation_id": 1},
            )

        assert r.status_code == 200
        stored_name, stored_path = saved_paths[0]
        assert stored_name.startswith("notes_") and stored_name.endswith(".txt")
        assert ".txt_" not in stored_name
        assert seen_hashes[0] == expected_hash
        assert compute_file_sha256(str(stored_path)) == expected_hash
    finally:
        app_main.app.dependency_overrides.pop(get_current_user, None)
