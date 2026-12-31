import logging
import threading
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import jwt
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

import main as app_main
from backend.agent import nodes, tools
from backend.config.settings import settings
from backend.routers import chat_router

SECRET_ERR = "SECRET_API_KEY=/etc/secret-provider"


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


def test_all_prompt_templates_include_chat_history_and_media_url_guidance():
    prompts = [
        tools.summarize_prompt,
        tools.qa_prompt,
        tools.compare_prompt,
        tools.extract_prompt,
        tools.insight_prompt,
        tools.deep_research_prompt,
    ]
    for prompt in prompts:
        assert "{chat_history}" in prompt.template
        assert "chat_history" in prompt.input_variables
        assert "media://" in prompt.template
        assert "Media URL" in prompt.template
        assert "/storage/" in prompt.template

    assert tools.deep_research_llm.max_tokens == 3072


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    ["summarize", "compare", "extract", "insight", "qa", "deep_research"],
)
async def test_router_node_honors_forced_mode_without_llm(monkeypatch, mode):
    def _fail_llm(*args, **kwargs):
        raise AssertionError("get_llm must not be called when forced_mode is set")

    monkeypatch.setattr(nodes, "get_llm", _fail_llm)
    # Intentionally pick a question that triggers a different heuristic ("compare").
    question = "summarize and compare everything in detail" if mode != "compare" else "hello there"
    result = await nodes.router_node(
        {
            "question": question,
            "forced_mode": mode,
            "is_deep_research": mode == "qa",  # forced_mode should take precedence even over stale flag
        }
    )

    assert result["generation"] == mode
    if mode == "deep_research":
        assert result["is_deep_research"] is True
    else:
        assert "is_deep_research" not in result


@pytest.mark.asyncio
async def test_retrieve_and_parallel_investigator_include_media_url_for_audio_and_video(
    tmp_path, monkeypatch
):
    storage_dir = tmp_path / "storage"
    upload_dir = storage_dir / "uploads" / "ws_1" / "slot"
    upload_dir.mkdir(parents=True, exist_ok=True)
    audio_path = upload_dir / "podcast.mp3"
    video_path = upload_dir / "clip.mp4"
    audio_path.write_bytes(b"mp3")
    video_path.write_bytes(b"mp4")

    monkeypatch.setattr(settings, "STORAGE_DIR", str(storage_dir))

    docs = [
        Document(
            page_content="audio transcript segment",
            metadata={
                "source": str(audio_path),
                "media_type": "audio",
                "timestamp": "01:20",
            },
        ),
        Document(
            page_content="video scene description",
            metadata={
                "source": str(video_path),
                "media_type": "video",
                "timestamp": "00:45",
                "frame_url": "/storage/extracted_frames/ws_1/clip_frame_001.jpg",
            },
        ),
    ]

    fake_retriever = AsyncMock()
    fake_retriever.ainvoke.return_value = docs
    monkeypatch.setattr(nodes, "get_retriever", lambda **_kw: fake_retriever)
    monkeypatch.setattr(nodes, "execute_web_search", AsyncMock(return_value=[]))
    monkeypatch.setattr(nodes, "safe_dispatch_step", AsyncMock())

    ret_res = await nodes.retrieve_node(
        {"question": "media check", "workspace_id": 1, "conversation_id": 1}
    )
    assert "Media URL: /storage/uploads/ws_1/slot/podcast.mp3" in ret_res["documents"][0]
    assert "Media URL: /storage/uploads/ws_1/slot/clip.mp4" in ret_res["documents"][1]
    assert "Frame Image URL: /storage/extracted_frames/ws_1/clip_frame_001.jpg" in ret_res["documents"][1]

    deep_res = await nodes.parallel_investigator_node(
        {
            "question": "media check",
            "sub_questions": ["q1"],
            "workspace_id": 1,
            "conversation_id": 1,
            "documents": [],
        }
    )
    assert "Media URL: /storage/uploads/ws_1/slot/podcast.mp3" in deep_res["documents"][0]
    assert "Media URL: /storage/uploads/ws_1/slot/clip.mp4" in deep_res["documents"][1]
    assert "Frame Image URL: /storage/extracted_frames/ws_1/clip_frame_001.jpg" in deep_res["documents"][1]


@pytest.mark.asyncio
async def test_web_search_node_runs_tavily_off_event_loop(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily-key")
    main_thread_id = threading.get_ident()
    seen_thread_ids = []

    class FakeTavilyClient:
        def __init__(self, api_key: str):
            assert api_key == "test-tavily-key"

        def search(self, query: str, max_results: int = 5):
            seen_thread_ids.append(threading.get_ident())
            return {
                "results": [
                    {
                        "title": "Example Result",
                        "url": "https://example.com/article",
                        "content": "Helpful snippet",
                    }
                ]
            }

    monkeypatch.setattr(nodes, "TavilyClient", FakeTavilyClient)

    result = await nodes.web_search_node({"question": "latest benchmark", "documents": []})

    assert len(seen_thread_ids) == 1
    assert seen_thread_ids[0] != main_thread_id
    assert len(result["documents"]) == 1
    assert "https://example.com/article" in result["documents"][0]


@pytest.mark.asyncio
async def test_deep_synthesizer_tpm_fallback_uses_non_streaming_llm(monkeypatch):
    primary_chain = AsyncMock()
    primary_chain.ainvoke.side_effect = RuntimeError("Error code: 413 - rate_limit_exceeded TPM")
    monkeypatch.setattr(nodes, "deep_research_chain", primary_chain)
    monkeypatch.setattr(nodes, "safe_dispatch_step", AsyncMock())

    captured_llm_kwargs = {}

    class FakeFallbackLLM:
        def __or__(self, other):
            return self

    def fake_get_llm(**kwargs):
        captured_llm_kwargs.update(kwargs)
        return FakeFallbackLLM()

    monkeypatch.setattr(nodes, "get_llm", fake_get_llm)

    # Intercept prompt | fallback_llm | StrOutputParser()
    fake_fallback_chain = AsyncMock()
    fake_fallback_chain.ainvoke.return_value = "Compacted fallback report"
    fake_prompt = MagicMock()
    fake_mid = MagicMock()
    fake_mid.__or__.return_value = fake_fallback_chain
    fake_prompt.__or__.return_value = fake_mid
    monkeypatch.setattr(tools, "deep_research_prompt", fake_prompt)

    result = await nodes.deep_synthesizer_node(
        {"question": "deep topic", "documents": ["Source A"], "sub_questions": ["q1"], "messages": []}
    )

    assert captured_llm_kwargs["streaming"] is False
    assert captured_llm_kwargs["max_tokens"] == 1500
    assert captured_llm_kwargs["model"] == "openai/gpt-oss-20b"
    assert result == {"generation": "Compacted fallback report"}


@pytest.mark.asyncio
async def test_deep_synthesizer_sanitizes_unrecoverable_error(monkeypatch, caplog):
    primary_chain = AsyncMock()
    primary_chain.ainvoke.side_effect = RuntimeError(SECRET_ERR)
    monkeypatch.setattr(nodes, "deep_research_chain", primary_chain)

    dispatch_mock = AsyncMock()
    monkeypatch.setattr(nodes, "safe_dispatch_step", dispatch_mock)

    with caplog.at_level(logging.ERROR):
        result = await nodes.deep_synthesizer_node(
            {"question": "deep topic", "documents": ["Source A"], "sub_questions": [], "messages": []}
        )

    assert result["generation"] == "Error generating deep research report. Please try again."
    assert SECRET_ERR not in result["generation"]
    assert "/etc/secret-provider" not in result["generation"]

    error_step_calls = [
        call for call in dispatch_mock.await_args_list if call.args[1] == "Synthesis Error"
    ]
    assert len(error_step_calls) == 1
    assert error_step_calls[0].args[2] == "Report synthesis failed. Please try again."
    assert SECRET_ERR not in repr(error_step_calls)
    assert any(
        SECRET_ERR in rec.getMessage() or (rec.exc_text and SECRET_ERR in rec.exc_text)
        for rec in caplog.records
    )


@pytest.mark.asyncio
async def test_run_agent_preserves_clean_message_and_passes_forced_mode(monkeypatch):
    captured_states = []

    async def fake_ainvoke(state):
        captured_states.append(dict(state))
        return {"generation": "Summary result"}

    monkeypatch.setattr(chat_router.research_agent, "ainvoke", fake_ainvoke)
    monkeypatch.setattr(chat_router, "verify_conversation_owner", AsyncMock(return_value=True))
    monkeypatch.setattr(chat_router, "get_messages", AsyncMock(return_value=[]))
    add_msg_mock = AsyncMock()
    monkeypatch.setattr(chat_router, "add_message", add_msg_mock)
    auto_title_mock = AsyncMock(return_value="Q3 Earnings")
    monkeypatch.setattr(chat_router, "maybe_auto_title_conversation", auto_title_mock)

    await chat_router.run_agent(
        "Q3 earnings overview",
        force_mode="summarize",
        conversation_id=5,
        workspace_id=2,
    )

    assert captured_states[0]["question"] == "Q3 earnings overview"
    assert captured_states[0]["forced_mode"] == "summarize"
    assert "Summarize this document:" not in captured_states[0]["question"]
    assert add_msg_mock.await_args_list[0].args == (5, "user", "Q3 earnings overview")
    assert add_msg_mock.await_args_list[1].args == (5, "bot", "Summary result")
    auto_title_mock.assert_awaited_once_with(5, 2, "Q3 earnings overview")

    # Deep research sets is_deep_research and max_hops without mutating question
    await chat_router.run_agent(
        "Architecture trade-offs",
        force_mode="deep_research",
        conversation_id=5,
        workspace_id=2,
    )
    assert captured_states[1]["question"] == "Architecture trade-offs"
    assert captured_states[1]["forced_mode"] == "deep_research"
    assert captured_states[1]["is_deep_research"] is True
    assert captured_states[1]["max_hops"] == 2


def test_websocket_chat_preserves_clean_message_and_emits_replace_on_fallback(monkeypatch):
    captured_states = []

    async def fake_astream_events(initial_state, version="v2"):
        captured_states.append(dict(initial_state))
        yield {
            "event": "on_chat_model_stream",
            "name": "ChatGroq",
            "metadata": {"langgraph_node": "deep_synthesizer"},
            "data": {"chunk": MagicMock(content="Partial streamed")},
        }
        yield {
            "event": "on_chain_end",
            "name": "LangGraph",
            "metadata": {},
            "data": {"output": {"generation": "Clean fallback report"}},
        }

    monkeypatch.setattr(chat_router.research_agent, "astream_events", fake_astream_events)
    monkeypatch.setattr(chat_router, "verify_conversation_owner", AsyncMock(return_value=True))
    monkeypatch.setattr(chat_router, "get_messages", AsyncMock(return_value=[]))
    add_msg_mock = AsyncMock()
    monkeypatch.setattr(chat_router, "add_message", add_msg_mock)
    auto_title_mock = AsyncMock(return_value=None)
    monkeypatch.setattr(chat_router, "maybe_auto_title_conversation", auto_title_mock)

    client = _auth_client(workspace_id=1)
    with client.websocket_connect("/tools/ws/chat") as ws:
        ws.send_json({"message": "Alpha vs Beta", "conversation_id": 9, "mode": "compare"})
        events = []
        while len(events) < 5:
            msg = ws.receive_json()
            events.append(msg)
            if msg.get("type") in ("end", "error"):
                break

    assert events == [
        {"type": "start"},
        {"type": "chunk", "text": "Partial streamed"},
        {"type": "replace", "text": "Clean fallback report"},
        {"type": "end", "text": "Clean fallback report"},
    ]
    assert captured_states[0]["question"] == "Alpha vs Beta"
    assert captured_states[0]["forced_mode"] == "compare"
    assert "Compare these documents:" not in captured_states[0]["question"]
    assert add_msg_mock.await_args_list[0].args == (9, "user", "Alpha vs Beta")
    assert add_msg_mock.await_args_list[1].args == (9, "bot", "Clean fallback report")
    auto_title_mock.assert_awaited_once_with(9, 1, "Alpha vs Beta")
