import asyncio
import json
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from langchain_core.documents import Document as LCDocument
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

import main as app_main
from backend.agent import nodes
from backend.database import database, retriever
from backend.routers import chat_router, ingestion_router
from backend.schemas.api_models import ChatRequest
from backend.services import auto_titling, deduplication
from backend.services.extractors import github_extractor, web_extractor, youtube_extractor
from backend.services.progress_manager import IngestionProgressManager
from backend.utils.dependencies import get_current_user, get_current_user_ws

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.asyncio
async def test_idn_punycode_dns_pinning():
    calls = []

    class _SpyBackend:
        async def connect_tcp(self, host, port, **kw):
            calls.append((host, port))
            raise RuntimeError("stop")

    backend = web_extractor._PinnedNetworkBackend("bücher.example", ["93.184.216.34"], _SpyBackend())
    punycode = "bücher.example".encode("idna").decode("ascii")
    with pytest.raises(RuntimeError, match="stop"):
        await backend.connect_tcp(punycode, 443)
    assert calls == [("93.184.216.34", 443)]


def test_malformed_ipv6_url_and_github_subpaths():
    with pytest.raises(HTTPException) as exc:
        deduplication.normalize_canonical_url("http://[invalid")
    assert exc.value.status_code == 400

    with pytest.raises(HTTPException) as exc_yt:
        youtube_extractor.extract_youtube_video_id("http://[invalid")
    assert exc_yt.value.status_code == 400

    with pytest.raises(HTTPException) as exc_gh:
        github_extractor.parse_github_repo("http://[invalid")
    assert exc_gh.value.status_code == 400

    # GitHub subpaths like /issues/123 must NOT collapse to repo root
    assert deduplication.normalize_canonical_url("https://github.com/owner/repo/issues/123") == "https://github.com/owner/repo/issues/123"
    assert deduplication.normalize_canonical_url("https://github.com/owner/repo.git") == "https://github.com/owner/repo"


@pytest.mark.asyncio
async def test_int32_overflow_conversation_id_returns_none():
    assert await database.get_conversation(999999999999999999999) is None
    assert await database.get_conversation(0) is None
    assert await database.get_conversation(-5) is None


def test_chat_request_message_length_and_mode_validation():
    with pytest.raises(ValueError):
        ChatRequest(message="x" * 20000)
    with pytest.raises(ValueError):
        ChatRequest(message="hello", mode="evil_mode")
    req = ChatRequest(message="hello", mode="Deep_Research")
    assert req.mode == "deep_research"


def test_ws_rejects_oversized_message_and_invalid_mode():
    client = TestClient(app_main.app)
    app_main.app.dependency_overrides[get_current_user_ws] = lambda: {"workspace_id": 1}
    try:
        with client.websocket_connect("/tools/ws/chat") as ws:
            ws.send_json({"message": "x" * 20000})
            assert ws.receive_json()["type"] == "error"

            ws.send_json({"message": "hello", "mode": "bad_mode"})
            assert ws.receive_json()["type"] == "error"
    finally:
        app_main.app.dependency_overrides.pop(get_current_user_ws, None)


def test_evidence_dedup_truncated_twins_collisions_and_budget_footer():
    # 1. Truncated twin from parallel_investigator_node must dedup with full chunk from retrieve_node
    body = "Repeated sentence about quarterly revenue metrics. " * 20
    full_doc = f"Source: report.pdf (Page 1)\nContent: {body}"
    trunc_doc = f"Source: report.pdf (Page 1)\nContent: {body[:650]}..."
    out = nodes.budget_and_deduplicate_evidence([full_doc, trunc_doc], max_chars=7500)
    assert out.count("Repeated sentence") == body.count("Repeated sentence")
    assert "[Context Budget:" not in out

    # 2. Distinct pages/files with long shared headers & shared 125-char boilerplate must NOT collide
    shared_prefix = "This document contains standard enterprise financial disclosures and mandatory compliance statements for FY2025. " * 2
    p1 = f"Source: quarterly_financial_report_2025_v2.pdf (Page 1)\nContent: {shared_prefix}NORTH $10M"
    p2 = f"Source: quarterly_financial_report_2025_v2.pdf (Page 2)\nContent: {shared_prefix}SOUTH $99M"
    out2 = nodes.budget_and_deduplicate_evidence([p1, p2], max_chars=7500)
    assert "NORTH $10M" in out2 and "SOUTH $99M" in out2

    # 3. Hitting an oversized 2nd doc must skip it and still pack a smaller 3rd doc
    d_small1 = "Source: a.txt (Page 1)\nContent: First short doc."
    d_huge = "Source: b.txt (Page 1)\nContent: " + ("H" * 1000)
    d_small2 = "Source: c.txt (Page 1)\nContent: revenue=42"
    out3 = nodes.budget_and_deduplicate_evidence([d_small1, d_huge, d_small2], max_chars=260)
    assert "First short doc." in out3
    assert "revenue=42" in out3


def test_format_bounded_chat_history_strict_cap_roles_and_blanks():
    msgs = [
        SystemMessage(content="sys note"),
        HumanMessage(content="   "),
        AIMessage(content="a" * 900),
    ]
    out = nodes._format_bounded_chat_history(msgs, max_messages=8, max_chars=300)
    assert len(out) <= 300
    assert "User: \n" not in out

    sys_only = nodes._format_bounded_chat_history([SystemMessage(content="rules")], max_messages=4, max_chars=500)
    assert sys_only.startswith("System: ")


def test_parse_llm_json_list_think_fences_and_prose_braces():
    r1 = MagicMock(content=[{"type": "text", "text": '<THINK>unclosed reasoning {"bad": 1}'}, {"type": "text", "text": ""}])
    with pytest.raises(json.JSONDecodeError):
        nodes.parse_llm_json(r1)

    r2 = MagicMock(content='```python\nd = {}\n```\n```json\n{"ok": true, "n": 2}\n```')
    assert nodes.parse_llm_json(r2) == {"ok": True, "n": 2}

    r3 = MagicMock(content='Note {not json} then {"category": "compare"}')
    assert nodes.parse_llm_json(r3) == {"category": "compare"}


@pytest.mark.asyncio
async def test_gap_analyzer_handles_non_list_follow_up_queries(monkeypatch):
    fake_llm = MagicMock()
    monkeypatch.setattr(nodes, "get_llm", lambda **kw: fake_llm)
    monkeypatch.setattr(
        "backend.agent.nodes.PromptTemplate.from_template",
        lambda tpl: MagicMock(__or__=lambda self, other: MagicMock(ainvoke=AsyncMock(return_value=MagicMock(content='{"is_complete": false, "follow_up_queries": 123, "gaps": "missing pricing"}')))),
    )
    res = await nodes.gap_analyzer_node({
        "question": "q",
        "documents": ["d1", "d2"],
        "research_hop": 0,
        "max_hops": 2,
    })
    assert res["generation"] == "synthesize"


@pytest.mark.asyncio
async def test_auto_titling_strips_uppercase_and_unclosed_think(monkeypatch):
    class _FakeLLM:
        def __init__(self, content):
            self._content = content

        async def ainvoke(self, messages):
            return MagicMock(content=self._content)

    monkeypatch.setattr(auto_titling, "get_llm", lambda **kw: _FakeLLM("<THINK>reasoning</THINK>RAG Architecture Overview"))
    assert await auto_titling.generate_conversation_title("tell me about rag") == "Rag Architecture Overview"

    monkeypatch.setattr(auto_titling, "get_llm", lambda **kw: _FakeLLM("<think>The user is asking about Q4 revenue"))
    title = await auto_titling.generate_conversation_title("Q4 revenue drivers")
    assert "<think>" not in title.lower()


def test_reciprocal_rank_fusion_distinct_keys_and_no_double_count():
    d_p1 = LCDocument(page_content="same", metadata={"source": "a.pdf", "page": 1})
    d_p2 = LCDocument(page_content="same", metadata={"source": "b.pdf", "page": 2})
    fused = retriever.reciprocal_rank_fusion([d_p1, d_p1, d_p2], [], k=60, top_n=5)
    assert len(fused) == 2


@pytest.mark.asyncio
async def test_progress_manager_unsubscribes_on_initial_terminal_yield():
    pm = IngestionProgressManager()
    await pm.publish(99, stage="COMPLETED", progress=100, message="done", status="COMPLETED")
    gen = pm.subscribe(99)
    first = await gen.__anext__()
    assert first["status"] == "COMPLETED"
    await gen.aclose()
    assert 99 not in pm._subscribers


def test_frontend_prepare_markdown_and_sanitize_url_round2():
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
    eval(extractFn('hasUnsafePathTraversal'));
    eval(extractFn('sanitizeUrl'));
    eval(extractFn('prepareMarkdownText'));

    // H-R2-01: Block same-origin logout CSRF via Markdown image path traversal
    assert.equal(sanitizeUrl('/storage/../auth/logout'), '');
    assert.equal(sanitizeUrl('/storage/%2e%2e/auth/logout'), '');
    assert.equal(prepareMarkdownText('![x](/storage/../auth/logout)'), '');
    assert.equal(prepareMarkdownText('![x](../auth/logout)'), '');
    assert.equal(prepareMarkdownText('![ok](/storage/uploads/ws_1/abc/img.png)'), '![ok](/storage/uploads/ws_1/abc/img.png)');

    // M-R2-12: Unclosed <think> hidden, plain code block preserved, code spans not rewritten
    assert.equal(prepareMarkdownText('<think>secret chain of thought'), '');
    const plainBlock = '```\\nconst x = 1;\\n```';
    assert.equal(prepareMarkdownText(plainBlock), plainBlock);
    assert.equal(prepareMarkdownText('Use `![foo](bar)` in markdown'), 'Use `![foo](bar)` in markdown');
    console.log('OK');
    """
    proc = subprocess.run(["node", "-e", runner], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "OK"
