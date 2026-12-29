import logging
from typing import Optional
from fastapi import APIRouter, HTTPException, Path, Query, Depends, WebSocket, WebSocketDisconnect
from backend.schemas.api_models import ChatRequest, CreateConversationRequest, RenameConversationRequest
from backend.utils.responses import success_response
from backend.agent.workflow import research_agent
from backend.database.database import (
    create_conversation, get_conversations, add_message, get_messages, 
    verify_conversation_owner, delete_conversation, rename_conversation,
    get_knowledge_graph_data
)
from langchain_core.messages import HumanMessage, AIMessage
from backend.utils.dependencies import get_current_user, get_current_user_ws
from backend.services.auto_titling import maybe_auto_title_conversation

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/tools", 
    tags=["Research Tools"]
)

def get_workspace_id(current_user: dict) -> int:
    """Helper to extract workspace identifier from JWT payload."""
    workspace_id = current_user.get("workspace_id")
    if not workspace_id:
        raise HTTPException(status_code=401, detail="Workspace identity could not be established.")
    return int(workspace_id)

async def run_agent(message: str, force_mode: str = None, conversation_id: int = None, workspace_id: int = None):
    try:
        # Load history if conversation_id is provided
        history_msgs = []
        if conversation_id:
            if workspace_id and not await verify_conversation_owner(conversation_id, workspace_id):
                raise HTTPException(status_code=403, detail="Access denied to this conversation.")
            db_msgs = await get_messages(conversation_id, workspace_id=workspace_id)
            for msg in db_msgs:
                if msg["role"] == "user":
                    history_msgs.append(HumanMessage(content=msg["content"]))
                elif msg["role"] == "bot":
                    history_msgs.append(AIMessage(content=msg["content"]))

        initial_state = {
            "question": message, 
            "messages": history_msgs, 
            "conversation_id": conversation_id or 0,
            "workspace_id": workspace_id or 0
        }
        
        # If a specific mode is forced, we engineer the prompt or state to ensure 
        # the Router Node classifies it correctly.
        if force_mode:
            if force_mode == "deep_research":
                initial_state["is_deep_research"] = True
                initial_state["max_hops"] = 2
            elif force_mode == "summarize": message = "Summarize this document: " + message
            elif force_mode == "compare": message = "Compare these documents: " + message
            elif force_mode == "extract": message = "Extract data from: " + message
            elif force_mode == "insight": message = "Generate insights for: " + message
            
            initial_state["question"] = message

        # Make sure to run agent asynchronously
        result = await research_agent.ainvoke(initial_state)
        
        # Save to DB if conversation is valid
        new_title = None
        if conversation_id:
            await add_message(conversation_id, "user", message)
            await add_message(conversation_id, "bot", result["generation"])
            if workspace_id:
                new_title = await maybe_auto_title_conversation(conversation_id, workspace_id, message)

        return success_response(
            message="Answer Fetched Successful",
            data={
                "answer": result["generation"],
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
    workspace_id = user_payload.get("workspace_id")
    if not workspace_id:
        await websocket.close(code=4001, reason="Workspace identity missing")
        return
    workspace_id = int(workspace_id)
    
    try:
        while True:
            # Expecting message JSON format: {"message": "...", "conversation_id": ...}
            try:
                data = await websocket.receive_json()
            except Exception:
                # Break if client sent invalid JSON or closed connection without proper disconnect event
                break

            message = data.get("message")
            conversation_id = data.get("conversation_id")
            mode = data.get("mode")

            if not message:
                await websocket.send_json({"type": "error", "message": "Missing message content."})
                continue

            if conversation_id:
                if not await verify_conversation_owner(conversation_id, workspace_id):
                    await websocket.send_json({"type": "error", "message": "Access denied to this conversation."})
                    continue

            # Load history if conversation_id is provided
            history_msgs = []
            if conversation_id:
                db_msgs = await get_messages(conversation_id, workspace_id=workspace_id)
                for msg in db_msgs:
                    if msg["role"] == "user":
                        history_msgs.append(HumanMessage(content=msg["content"]))
                    elif msg["role"] == "bot":
                        history_msgs.append(AIMessage(content=msg["content"]))

            initial_state = {
                "question": message,
                "messages": history_msgs,
                "conversation_id": conversation_id or 0,
                "workspace_id": workspace_id
            }

            # Handle force mode matching the REST endpoints logic
            if mode and mode != "chat":
                if mode == "deep_research":
                    initial_state["is_deep_research"] = True
                    initial_state["max_hops"] = 2
                elif mode == "summarize": message = "Summarize this document: " + message
                elif mode == "compare": message = "Compare these documents: " + message
                elif mode == "extract": message = "Extract data from: " + message
                elif mode == "insight": message = "Generate insights for: " + message
                initial_state["question"] = message

            # Inform frontend we have started generating
            await websocket.send_json({"type": "start"})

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
                            await websocket.send_json({
                                "type": "research_step",
                                **step_data
                            })

                    # 2. Token Streaming from LLM (including deep_synthesizer)
                    elif event_type == "on_chat_model_stream":
                        if node_name in ["summarize", "qa", "compare", "extract", "insight", "deep_synthesizer"] or (not node_name and "evaluate" not in event.get("name", "") and "router" not in event.get("name", "") and "decomposer" not in event.get("name", "") and "gap" not in event.get("name", "")):
                            chunk = event["data"]["chunk"]
                            text = getattr(chunk, "content", str(chunk))
                            if text:
                                full_response += text
                                await websocket.send_json({"type": "chunk", "text": text})

                    # 3. Node Start Lifecycle Fallback
                    elif event_type == "on_chain_start" and node_name in ["query_decomposer", "parallel_investigator", "gap_analyzer", "deep_synthesizer"]:
                        fallback_titles = {
                            "query_decomposer": "Deconstructing Research Query",
                            "parallel_investigator": "Multi-Source Investigation",
                            "gap_analyzer": "Evaluating Research Completeness",
                            "deep_synthesizer": "Synthesizing Deep Briefing Report"
                        }
                        fallback_details = {
                            "query_decomposer": "Formulating research hypotheses...",
                            "parallel_investigator": "Querying workspace documents and web intelligence...",
                            "gap_analyzer": "Assessing evidence coverage and identifying gaps...",
                            "deep_synthesizer": "Compiling structured briefing and comparative matrix..."
                        }
                        await websocket.send_json({
                            "type": "research_step",
                            "step_id": node_name,
                            "title": fallback_titles.get(node_name, node_name),
                            "detail": fallback_details.get(node_name, "Processing..."),
                            "status": "active"
                        })

                    elif event_type == "on_chain_end" and event.get("name") == "LangGraph":
                        output = event.get("data", {}).get("output", {})
                        if isinstance(output, dict) and output.get("generation"):
                            gen = output["generation"]
                            if not full_response and isinstance(gen, str):
                                full_response = gen
            except Exception:
                logger.exception("Error executing agent stream for workspace %s", workspace_id)
                await websocket.send_json({"type": "error", "message": "An internal error occurred while processing your request."})
                continue

            # Save to DB if conversation is valid
            if conversation_id and full_response:
                await add_message(conversation_id, "user", message)
                await add_message(conversation_id, "bot", full_response)
                # Check for auto-titling if this is the first exchange
                new_title = await maybe_auto_title_conversation(conversation_id, workspace_id, message)
                if new_title:
                    await websocket.send_json({
                        "type": "title_updated",
                        "conversation_id": conversation_id,
                        "title": new_title
                    })

            # Inform frontend generation is finished and send the complete response text
            await websocket.send_json({"type": "end", "text": full_response})

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected for workspace: %s", workspace_id)
    except Exception:
        logger.exception("WebSocket processing error for workspace %s", workspace_id)

# --- 2. Main Auto-Routing Endpoint ---
@router.post("/chat")
async def auto_chat(request: ChatRequest, current_user: dict = Depends(get_current_user)):
    workspace_id = get_workspace_id(current_user)
    if request.conversation_id and not await verify_conversation_owner(request.conversation_id, workspace_id):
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
    if request.conversation_id and not await verify_conversation_owner(request.conversation_id, workspace_id):
        raise HTTPException(status_code=403, detail="Access denied to this conversation.")
    return await run_agent(request.message, force_mode="deep_research", conversation_id=request.conversation_id, workspace_id=workspace_id)

@router.post("/summarize")
async def force_summarize(request: ChatRequest, current_user: dict = Depends(get_current_user)):
    workspace_id = get_workspace_id(current_user)
    if request.conversation_id and not await verify_conversation_owner(request.conversation_id, workspace_id):
        raise HTTPException(status_code=403, detail="Access denied to this conversation.")
    return await run_agent(request.message, force_mode="summarize", conversation_id=request.conversation_id, workspace_id=workspace_id)

@router.post("/compare")
async def force_compare(request: ChatRequest, current_user: dict = Depends(get_current_user)):
    workspace_id = get_workspace_id(current_user)
    if request.conversation_id and not await verify_conversation_owner(request.conversation_id, workspace_id):
        raise HTTPException(status_code=403, detail="Access denied to this conversation.")
    return await run_agent(request.message, force_mode="compare", conversation_id=request.conversation_id, workspace_id=workspace_id)

@router.post("/extract")
async def force_extract(request: ChatRequest, current_user: dict = Depends(get_current_user)):
    workspace_id = get_workspace_id(current_user)
    if request.conversation_id and not await verify_conversation_owner(request.conversation_id, workspace_id):
        raise HTTPException(status_code=403, detail="Access denied to this conversation.")
    return await run_agent(request.message, force_mode="extract", conversation_id=request.conversation_id, workspace_id=workspace_id)

@router.post("/insight")
async def force_insight(request: ChatRequest, current_user: dict = Depends(get_current_user)):
    workspace_id = get_workspace_id(current_user)
    if request.conversation_id and not await verify_conversation_owner(request.conversation_id, workspace_id):
        raise HTTPException(status_code=403, detail="Access denied to this conversation.")
    return await run_agent(request.message, force_mode="insight", conversation_id=request.conversation_id, workspace_id=workspace_id)