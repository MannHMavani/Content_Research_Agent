import logging
from typing import Optional
from fastapi import APIRouter, HTTPException, Path, Query, Depends, WebSocket, WebSocketDisconnect
from backend.schemas.api_models import (
    ChatRequest,
    CreateConversationRequest,
    MAX_CHAT_MESSAGE_CHARS,
    RenameConversationRequest,
    VALID_CHAT_MODES,
)
from backend.utils.responses import success_response
from backend.agent.workflow import research_agent
from backend.database.database import (
    create_conversation, get_conversations, add_message, get_messages, 
    verify_conversation_owner, delete_conversation, rename_conversation,
    get_knowledge_graph_data
)
from langchain_core.messages import HumanMessage, AIMessage
from backend.utils.dependencies import get_current_user, get_current_user_ws, get_workspace_id, parse_workspace_id
from backend.services.auto_titling import maybe_auto_title_conversation

logger = logging.getLogger(__name__)

_MAX_HISTORY_MESSAGES = 12
_ERROR_GENERATION_PREFIXES = (
    "Error generating response.",
    "Error generating deep research report.",
)

router = APIRouter(
    prefix="/tools", 
    tags=["Research Tools"]
)


def _is_error_generation(text: str) -> bool:
    return isinstance(text, str) and text.startswith(_ERROR_GENERATION_PREFIXES)


def _extract_chunk_text(chunk) -> str:
    content = getattr(chunk, "content", chunk)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return ""


def _parse_ws_conversation_id(raw_id) -> int | None:
    if raw_id is None:
        return None
    if isinstance(raw_id, bool) or not isinstance(raw_id, int) or raw_id <= 0:
        raise ValueError("Invalid conversation_id")
    return raw_id


async def _safe_ws_send(websocket: WebSocket, payload: dict) -> bool:
    try:
        await websocket.send_json(payload)
        return True
    except (WebSocketDisconnect, RuntimeError):
        return False


async def run_agent(message: str, force_mode: str = None, conversation_id: int = None, workspace_id: int = None):
    try:
        # Load recent history if conversation_id is provided
        history_msgs = []
        if conversation_id is not None:
            if workspace_id is not None and not await verify_conversation_owner(conversation_id, workspace_id):
                raise HTTPException(status_code=403, detail="Access denied to this conversation.")
            db_msgs = await get_messages(conversation_id, workspace_id=workspace_id)
            for msg in db_msgs[-_MAX_HISTORY_MESSAGES:]:
                if msg["role"] == "user":
                    history_msgs.append(HumanMessage(content=msg["content"]))
                elif msg["role"] == "bot":
                    history_msgs.append(AIMessage(content=msg["content"]))

        initial_state = {
            "question": message, 
            "messages": history_msgs, 
            "conversation_id": conversation_id if conversation_id is not None else 0,
            "workspace_id": workspace_id if workspace_id is not None else 0
        }
        
        # Pass explicit mode via state so router_node honors it without mutating the user's message
        if force_mode and force_mode != "chat":
            initial_state["forced_mode"] = force_mode
            if force_mode == "deep_research":
                initial_state["is_deep_research"] = True
                initial_state["max_hops"] = 2

        # Make sure to run agent asynchronously
        result = await research_agent.ainvoke(initial_state)
        generation = result.get("generation", "")
        
        # Save to DB only when conversation is valid and generation is not a synthetic error string
        new_title = None
        if conversation_id is not None and generation and not _is_error_generation(generation):
            if await verify_conversation_owner(conversation_id, workspace_id):
                await add_message(conversation_id, "user", message)
                await add_message(conversation_id, "bot", generation)
                if workspace_id is not None:
                    new_title = await maybe_auto_title_conversation(conversation_id, workspace_id, message)

        return success_response(
            message="Answer Fetched Successful",
            data={
                "answer": generation,
                "title": new_title
            }
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("Error executing agent for workspace %s", workspace_id)
        raise HTTPException(status_code=500, detail="Failed to process request.")

# --- 1. Conversations API Endpoints ---
@router.post("/conversations")
async def create_new_conversation(req: CreateConversationRequest, current_user: dict = Depends(get_current_user)):
    """Creates a new conversation session for the current user."""
    workspace_id = get_workspace_id(current_user)
    conv = await create_conversation(workspace_id, title=req.title)
    return success_response(message="Created conversation", data=conv)

@router.get("/conversations")
async def list_conversations(current_user: dict = Depends(get_current_user)):
    """Lists all conversations owned by the current workspace."""
    workspace_id = get_workspace_id(current_user)
    convs = await get_conversations(workspace_id=workspace_id)
    return success_response(message="Conversations fetched", data=convs)

@router.delete("/conversations/{conv_id}")
async def delete_conversation_endpoint(conv_id: int = Path(...), current_user: dict = Depends(get_current_user)):
    """Deletes a conversation owned by the current workspace."""
    workspace_id = get_workspace_id(current_user)
    if not await verify_conversation_owner(conv_id, workspace_id):
        raise HTTPException(status_code=403, detail="Access denied to this conversation.")
    await delete_conversation(conv_id, workspace_id=workspace_id)
    return success_response(message="Conversation deleted")

@router.put("/conversations/{conv_id}")
async def rename_conversation_endpoint(req: RenameConversationRequest, conv_id: int = Path(...), current_user: dict = Depends(get_current_user)):
    """Renames a conversation owned by the current workspace."""
    workspace_id = get_workspace_id(current_user)
    if not await verify_conversation_owner(conv_id, workspace_id):
        raise HTTPException(status_code=403, detail="Access denied to this conversation.")
    await rename_conversation(conv_id, req.title, workspace_id=workspace_id)
    return success_response(message="Conversation renamed")

@router.get("/conversations/{conv_id}")
async def get_conversation_history(conv_id: int = Path(...), current_user: dict = Depends(get_current_user)):
    """Gets the message history for a specific conversation owned by the current workspace."""
    workspace_id = get_workspace_id(current_user)
    if not await verify_conversation_owner(conv_id, workspace_id):
        raise HTTPException(status_code=403, detail="Access denied to this conversation.")
    msgs = await get_messages(conv_id, workspace_id=workspace_id)
    return success_response(message="Messages fetched", data=msgs)

# --- 2. Knowledge Graph Endpoint ---
@router.get("/graph")
async def get_graph(
    conversation_id: Optional[int] = Query(None, description="Optional conversation ID to filter graph"),
    current_user: dict = Depends(get_current_user)
):
    """Fetches nodes, edges, and relationship statistics for knowledge graph visualization (read-only)."""
    workspace_id = get_workspace_id(current_user)
    if conversation_id is not None:
        if not await verify_conversation_owner(conversation_id, workspace_id):
            raise HTTPException(status_code=403, detail="Access denied to this conversation.")
    
    graph_data = await get_knowledge_graph_data(workspace_id=workspace_id, conversation_id=conversation_id)
    return success_response(message="Knowledge graph fetched", data=graph_data)

# --- WebSocket Chat Streaming Endpoint ---
@router.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket, user_payload: dict = Depends(get_current_user_ws)):
    await websocket.accept()
    try:
        workspace_id = parse_workspace_id(user_payload)
    except ValueError:
        await websocket.close(code=4001, reason="Workspace identity missing")
        return
    
    try:
        while True:
            # Expecting message JSON format: {"message": "...", "conversation_id": ...}
            try:
                data = await websocket.receive_json()
            except WebSocketDisconnect:
                raise
            except ValueError:
                await _safe_ws_send(websocket, {"type": "error", "message": "Invalid JSON payload."})
                continue
            except Exception:
                break

            if not isinstance(data, dict):
                await _safe_ws_send(websocket, {"type": "error", "message": "Invalid message payload."})
                continue

            raw_message = data.get("message")
            message = raw_message.strip() if isinstance(raw_message, str) else ""
            raw_conversation_id = data.get("conversation_id")
            mode = data.get("mode")

            if not message:
                await _safe_ws_send(websocket, {"type": "error", "message": "Missing message content."})
                continue
            if len(message) > MAX_CHAT_MESSAGE_CHARS:
                await _safe_ws_send(websocket, {"type": "error", "message": f"Message must be {MAX_CHAT_MESSAGE_CHARS} characters or fewer."})
                continue

            if mode is not None:
                if not isinstance(mode, str) or (mode.strip() and mode.strip().lower() not in VALID_CHAT_MODES):
                    await _safe_ws_send(websocket, {"type": "error", "message": "Unsupported mode."})
                    continue
                mode = mode.strip().lower() or None

            try:
                conversation_id = _parse_ws_conversation_id(raw_conversation_id)
            except ValueError:
                await _safe_ws_send(websocket, {"type": "error", "message": "Invalid conversation_id."})
                continue

            if conversation_id is not None:
                if not await verify_conversation_owner(conversation_id, workspace_id):
                    await _safe_ws_send(websocket, {"type": "error", "message": "Access denied to this conversation."})
                    continue

            # Load recent history if conversation_id is provided
            history_msgs = []
            if conversation_id is not None:
                db_msgs = await get_messages(conversation_id, workspace_id=workspace_id)
                for msg in db_msgs[-_MAX_HISTORY_MESSAGES:]:
                    if msg["role"] == "user":
                        history_msgs.append(HumanMessage(content=msg["content"]))
                    elif msg["role"] == "bot":
                        history_msgs.append(AIMessage(content=msg["content"]))

            initial_state = {
                "question": message,
                "messages": history_msgs,
                "conversation_id": conversation_id if conversation_id is not None else 0,
                "workspace_id": workspace_id
            }

            # Handle force mode via state matching REST endpoints without mutating the user's message
            if mode and mode != "chat":
                initial_state["forced_mode"] = mode
                if mode == "deep_research":
                    initial_state["is_deep_research"] = True
                    initial_state["max_hops"] = 2

            # Inform frontend we have started generating
            if not await _safe_ws_send(websocket, {"type": "start"}):
                break

            full_response = ""
            try:
                # Stream events using LangGraph
                async for event in research_agent.astream_events(initial_state, version="v2"):
                    event_type = event.get("event")
                    node_name = event.get("metadata", {}).get("langgraph_node", "")

                    # 1. Custom Research Stepper Event Dispatch
                    if event_type == "on_custom_event" and event.get("name") == "research_step":
                        step_data = event.get("data", {})
                        if step_data:
                            if not await _safe_ws_send(websocket, {
                                "type": "research_step",
                                **step_data
                            }):
                                raise WebSocketDisconnect(code=1006)

                    # 2. Token Streaming from LLM (including deep_synthesizer)
                    elif event_type == "on_chat_model_stream":
                        if node_name in ["summarize", "qa", "compare", "extract", "insight", "deep_synthesizer"] or (not node_name and "evaluate" not in event.get("name", "") and "router" not in event.get("name", "") and "decomposer" not in event.get("name", "") and "gap" not in event.get("name", "")):
                            chunk = event["data"]["chunk"]
                            text = _extract_chunk_text(chunk)
                            if text:
                                full_response += text
                                if not await _safe_ws_send(websocket, {"type": "chunk", "text": text}):
                                    raise WebSocketDisconnect(code=1006)

                    elif event_type == "on_chain_end" and event.get("name") == "LangGraph":
                        output = event.get("data", {}).get("output", {})
                        if isinstance(output, dict) and isinstance(output.get("generation"), str) and output["generation"]:
                            gen = output["generation"]
                            if not full_response:
                                full_response = gen
                            elif gen != full_response:
                                full_response = gen
                                if not await _safe_ws_send(websocket, {"type": "replace", "text": full_response}):
                                    raise WebSocketDisconnect(code=1006)
            except WebSocketDisconnect:
                raise
            except Exception:
                logger.exception("Error executing agent stream for workspace %s", workspace_id)
                if not await _safe_ws_send(websocket, {"type": "error", "message": "An internal error occurred while processing your request."}):
                    break
                continue

            if _is_error_generation(full_response):
                if not await _safe_ws_send(websocket, {"type": "error", "message": full_response}):
                    break
                continue

            # Save to DB if conversation still exists and is owned by workspace
            if conversation_id is not None and full_response and await verify_conversation_owner(conversation_id, workspace_id):
                await add_message(conversation_id, "user", message)
                await add_message(conversation_id, "bot", full_response)
                # Check for auto-titling if this is the first exchange
                new_title = await maybe_auto_title_conversation(conversation_id, workspace_id, message)
                if new_title:
                    if not await _safe_ws_send(websocket, {
                        "type": "title_updated",
                        "conversation_id": conversation_id,
                        "title": new_title
                    }):
                        break

            # Inform frontend generation is finished and send the complete response text
            if not await _safe_ws_send(websocket, {"type": "end", "text": full_response}):
                break

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected for workspace: %s", workspace_id)
    except Exception:
        logger.exception("WebSocket processing error for workspace %s", workspace_id)

# --- 2. Main Auto-Routing Endpoint ---
@router.post("/chat")
async def auto_chat(request: ChatRequest, current_user: dict = Depends(get_current_user)):
    workspace_id = get_workspace_id(current_user)
    if request.conversation_id is not None and not await verify_conversation_owner(request.conversation_id, workspace_id):
        raise HTTPException(status_code=403, detail="Access denied to this conversation.")
    return await run_agent(
        request.message, 
        force_mode=request.mode, 
        conversation_id=request.conversation_id, 
        workspace_id=workspace_id
    )

# --- 3. Specific Function Endpoints ---
@router.post("/deep-research")
async def force_deep_research(request: ChatRequest, current_user: dict = Depends(get_current_user)):
    workspace_id = get_workspace_id(current_user)
    if request.conversation_id is not None and not await verify_conversation_owner(request.conversation_id, workspace_id):
        raise HTTPException(status_code=403, detail="Access denied to this conversation.")
    return await run_agent(request.message, force_mode="deep_research", conversation_id=request.conversation_id, workspace_id=workspace_id)

@router.post("/summarize")
async def force_summarize(request: ChatRequest, current_user: dict = Depends(get_current_user)):
    workspace_id = get_workspace_id(current_user)
    if request.conversation_id is not None and not await verify_conversation_owner(request.conversation_id, workspace_id):
        raise HTTPException(status_code=403, detail="Access denied to this conversation.")
    return await run_agent(request.message, force_mode="summarize", conversation_id=request.conversation_id, workspace_id=workspace_id)

@router.post("/compare")
async def force_compare(request: ChatRequest, current_user: dict = Depends(get_current_user)):
    workspace_id = get_workspace_id(current_user)
    if request.conversation_id is not None and not await verify_conversation_owner(request.conversation_id, workspace_id):
        raise HTTPException(status_code=403, detail="Access denied to this conversation.")
    return await run_agent(request.message, force_mode="compare", conversation_id=request.conversation_id, workspace_id=workspace_id)

@router.post("/extract")
async def force_extract(request: ChatRequest, current_user: dict = Depends(get_current_user)):
    workspace_id = get_workspace_id(current_user)
    if request.conversation_id is not None and not await verify_conversation_owner(request.conversation_id, workspace_id):
        raise HTTPException(status_code=403, detail="Access denied to this conversation.")
    return await run_agent(request.message, force_mode="extract", conversation_id=request.conversation_id, workspace_id=workspace_id)

@router.post("/insight")
async def force_insight(request: ChatRequest, current_user: dict = Depends(get_current_user)):
    workspace_id = get_workspace_id(current_user)
    if request.conversation_id is not None and not await verify_conversation_owner(request.conversation_id, workspace_id):
        raise HTTPException(status_code=403, detail="Access denied to this conversation.")
    return await run_agent(request.message, force_mode="insight", conversation_id=request.conversation_id, workspace_id=workspace_id)