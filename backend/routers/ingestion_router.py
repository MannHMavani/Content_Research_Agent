import os
import shutil
import time
import json
import logging
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Path, Depends, BackgroundTasks
from fastapi.responses import StreamingResponse
from typing import Optional
from backend.config.settings import settings
from backend.schemas.api_models import (
    PasteRequest,
    UrlIngestRequest,
    YouTubeIngestRequest,
    GitHubIngestRequest,
    StandardResponse
)
from backend.utils.responses import success_response
from backend.services.ingestion import process_document, process_document_background, reset_database
from backend.services.progress_manager import progress_manager
from backend.services.deduplication import compute_file_sha256, compute_url_sha256, compute_text_sha256
from backend.services.extractors.web_extractor import extract_web_article
from backend.services.extractors.youtube_extractor import extract_youtube_transcript
from backend.services.extractors.github_extractor import extract_github_repo_docs
from backend.utils.dependencies import get_current_user
from backend.database.database import (
    verify_conversation_owner,
    delete_document_chunks,
    get_files_for_workspace,
    create_document_task,
    get_document_task,
    check_content_duplicate
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Upload validation constants
# ---------------------------------------------------------------------------
MAX_FILE_SIZE_BYTES = 100 * 1024 * 1024  # 100 MB hard limit per upload

ALLOWED_EXTENSIONS = {
    # Documents
    ".pdf", ".docx", ".txt", ".csv", ".md", ".xlsx", ".xls", ".pptx",
    # Images
    ".jpg", ".jpeg", ".png", ".webp",
    # Audio
    ".mp3", ".wav", ".m4a",
    # Video
    ".mp4", ".mov", ".mkv",
}

router = APIRouter(
    prefix="/ingestion",
    tags=["Ingestion"],
    dependencies=[Depends(get_current_user)]
)


def get_workspace_id(current_user: dict) -> int:
    """Helper to extract workspace identifier from JWT payload."""
    workspace_id = current_user.get("workspace_id")
    if not workspace_id:
        raise HTTPException(status_code=401, detail="Workspace identity could not be established.")
    return int(workspace_id)


def _validate_upload(file: UploadFile) -> None:
    """
    Validates uploaded file extension and size before writing to disk.

    Raises HTTPException 400 for unsupported types or files exceeding the
    size limit, preventing storage of unprocessable or oversized payloads.
    """
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. "
                   f"Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        )
    # file.size is populated by FastAPI/Starlette when Content-Length is present
    if file.size is not None and file.size > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the maximum allowed size of "
                   f"{MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB."
        )


@router.post("/upload", response_model=StandardResponse)
async def upload_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    conversation_id: Optional[int] = Form(None),
    current_user: dict = Depends(get_current_user)
):
    """
    Handles file uploads and enqueues indexing as a background task.

    Validates file type and size before saving to disk, then delegates
    all heavy processing to a background worker so the HTTP response is
    returned immediately without blocking.
    """
    workspace_id = get_workspace_id(current_user)

    # Authorization: ensure the conversation belongs to this workspace.
    if conversation_id and not await verify_conversation_owner(conversation_id, workspace_id):
        raise HTTPException(status_code=403, detail="Access denied to this conversation.")

    # Validate before writing anything to disk.
    _validate_upload(file)

    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    file_path = os.path.join(settings.UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Post-write size guard (catches cases where Content-Length was absent).
    actual_size = os.path.getsize(file_path)
    if actual_size > MAX_FILE_SIZE_BYTES:
        os.remove(file_path)
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the maximum allowed size of "
                   f"{MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB."
        )

    # Content Deduplication Pre-Check (SHA-256)
    file_hash = compute_file_sha256(file_path)
    duplicate = await check_content_duplicate(
        workspace_id=workspace_id,
        content_hash=file_hash,
        filename=file.filename,
        conversation_id=conversation_id
    )
    if duplicate:
        # Reclaim temporary disk storage
        if os.path.exists(file_path):
            os.remove(file_path)
        logger.info(f"Duplicate file detected: '{file.filename}' matches existing '{duplicate['filename']}'. Short-circuiting.")
        return success_response(
            message=f"'{file.filename}' is already indexed in this workspace — reused existing embeddings (0 tokens used).",
            data={
                "already_indexed": True,
                "filename": duplicate["filename"],
                "chunks_processed": duplicate["chunks_count"],
                "status": "COMPLETED"
            }
        )

    try:
        task_id = await create_document_task(workspace_id, file.filename, conversation_id=conversation_id)
        background_tasks.add_task(
            process_document_background,
            task_id,
            file_path,
            workspace_id,
            conversation_id
        )
        logger.info("File upload accepted", extra={"filename": file.filename, "workspace_id": workspace_id})
        return success_response(
            message="File upload accepted and processing in background",
            data={
                "task_id": task_id,
                "filename": file.filename,
                "status": "PENDING"
            }
        )
    except Exception as e:
        if os.path.exists(file_path):
            os.remove(file_path)
        logger.exception("Failed to enqueue upload task for %s", file.filename)
        raise HTTPException(status_code=500, detail="Failed to enqueue file for processing.")

@router.post("/paste", response_model=StandardResponse)
async def paste_content(
    request: PasteRequest,
    background_tasks: BackgroundTasks,
    current_user: dict = Depends(get_current_user)
):
    """
    Accepts raw text input and enqueues indexing as a background task.
    """
    workspace_id = get_workspace_id(current_user)
    if request.conversation_id and not await verify_conversation_owner(request.conversation_id, workspace_id):
        raise HTTPException(status_code=403, detail="Access denied to this conversation.")

    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Content cannot be empty")

    # Content Deduplication Pre-Check (SHA-256 on normalized text)
    text_hash = compute_text_sha256(request.text)
    duplicate = await check_content_duplicate(
        workspace_id=workspace_id,
        content_hash=text_hash,
        conversation_id=request.conversation_id
    )
    if duplicate:
        logger.info(f"Duplicate pasted content detected. Reusing existing '{duplicate['filename']}'.")
        return success_response(
            message="Pasted content already indexed in this workspace — reused existing embeddings (0 tokens used).",
            data={
                "already_indexed": True,
                "filename": duplicate["filename"],
                "chunks_processed": duplicate["chunks_count"],
                "status": "COMPLETED"
            }
        )

    timestamp = int(time.time())
    base_name = request.filename if request.filename else "pasted_content"
    clean_filename = f"{base_name}_{timestamp}.txt"
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    file_path = os.path.join(settings.UPLOAD_DIR, clean_filename)

    try:
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(request.text)
            
        task_id = await create_document_task(workspace_id, clean_filename, conversation_id=request.conversation_id)
        background_tasks.add_task(
            process_document_background,
            task_id,
            file_path,
            workspace_id,
            request.conversation_id
        )
        return success_response(
            message="Pasted content accepted and processing in background",
            data={
                "task_id": task_id,
                "filename": clean_filename,
                "status": "PENDING"
            }
        )
    except Exception as e:
        if os.path.exists(file_path): 
            os.remove(file_path)
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/url", response_model=StandardResponse)
async def ingest_url(
    request: UrlIngestRequest,
    background_tasks: BackgroundTasks,
    current_user: dict = Depends(get_current_user)
):
    """Scrapes a public web article or documentation page and enqueues it for indexing."""
    workspace_id = get_workspace_id(current_user)
    if request.conversation_id and not await verify_conversation_owner(request.conversation_id, workspace_id):
        raise HTTPException(status_code=403, detail="Access denied to this conversation.")

    # Content Deduplication Pre-Check (Canonical URL Hash)
    canonical_url, url_hash = compute_url_sha256(request.url)
    duplicate = await check_content_duplicate(
        workspace_id=workspace_id,
        content_hash=url_hash,
        canonical_url=canonical_url,
        conversation_id=request.conversation_id
    )
    if duplicate:
        logger.info(f"Duplicate web article detected: {canonical_url}. Reusing existing '{duplicate['filename']}'.")
        return success_response(
            message="Web article already indexed in this workspace — reused existing embeddings (0 tokens used).",
            data={
                "already_indexed": True,
                "filename": duplicate["filename"],
                "chunks_processed": duplicate["chunks_count"],
                "status": "COMPLETED"
            }
        )

    clean_filename, file_path = await extract_web_article(request.url)
    try:
        task_id = await create_document_task(workspace_id, clean_filename, conversation_id=request.conversation_id)
        background_tasks.add_task(
            process_document_background,
            task_id,
            file_path,
            workspace_id,
            request.conversation_id
        )
        return success_response(
            message="Web article scraped and queued for indexing",
            data={
                "task_id": task_id,
                "filename": clean_filename,
                "status": "PENDING"
            }
        )
    except Exception as e:
        if os.path.exists(file_path):
            os.remove(file_path)
        logger.exception("Failed to enqueue web article %s", clean_filename)
        raise HTTPException(status_code=500, detail="Failed to enqueue web article for processing.")

@router.post("/youtube", response_model=StandardResponse)
async def ingest_youtube(
    request: YouTubeIngestRequest,
    background_tasks: BackgroundTasks,
    current_user: dict = Depends(get_current_user)
):
    """Extracts transcript from a YouTube video and enqueues it for indexing."""
    workspace_id = get_workspace_id(current_user)
    if request.conversation_id and not await verify_conversation_owner(request.conversation_id, workspace_id):
        raise HTTPException(status_code=403, detail="Access denied to this conversation.")

    # Content Deduplication Pre-Check (Canonical YouTube URL Hash)
    canonical_url, url_hash = compute_url_sha256(request.url)
    duplicate = await check_content_duplicate(
        workspace_id=workspace_id,
        content_hash=url_hash,
        canonical_url=canonical_url,
        conversation_id=request.conversation_id
    )
    if duplicate:
        logger.info(f"Duplicate YouTube video detected: {canonical_url}. Reusing existing '{duplicate['filename']}'.")
        return success_response(
            message="YouTube transcript already indexed in this workspace — reused existing embeddings (0 tokens used).",
            data={
                "already_indexed": True,
                "filename": duplicate["filename"],
                "chunks_processed": duplicate["chunks_count"],
                "status": "COMPLETED"
            }
        )

    clean_filename, file_path = await extract_youtube_transcript(request.url)
    try:
        task_id = await create_document_task(workspace_id, clean_filename, conversation_id=request.conversation_id)
        background_tasks.add_task(
            process_document_background,
            task_id,
            file_path,
            workspace_id,
            request.conversation_id
        )
        return success_response(
            message="YouTube transcript extracted and queued for indexing",
            data={
                "task_id": task_id,
                "filename": clean_filename,
                "status": "PENDING"
            }
        )
    except Exception as e:
        if os.path.exists(file_path):
            os.remove(file_path)
        logger.exception("Failed to enqueue YouTube transcript %s", clean_filename)
        raise HTTPException(status_code=500, detail="Failed to enqueue YouTube transcript for processing.")

@router.post("/github", response_model=StandardResponse)
async def ingest_github(
    request: GitHubIngestRequest,
    background_tasks: BackgroundTasks,
    current_user: dict = Depends(get_current_user)
):
    """Ingests documentation, README, and tree structure from a public GitHub repository."""
    workspace_id = get_workspace_id(current_user)
    if request.conversation_id and not await verify_conversation_owner(request.conversation_id, workspace_id):
        raise HTTPException(status_code=403, detail="Access denied to this conversation.")

    # Content Deduplication Pre-Check (Canonical GitHub URL Hash)
    canonical_url, url_hash = compute_url_sha256(request.url)
    duplicate = await check_content_duplicate(
        workspace_id=workspace_id,
        content_hash=url_hash,
        canonical_url=canonical_url,
        conversation_id=request.conversation_id
    )
    if duplicate:
        logger.info(f"Duplicate GitHub repository detected: {canonical_url}. Reusing existing '{duplicate['filename']}'.")
        return success_response(
            message="GitHub repository already indexed in this workspace — reused existing embeddings (0 tokens used).",
            data={
                "already_indexed": True,
                "filename": duplicate["filename"],
                "chunks_processed": duplicate["chunks_count"],
                "status": "COMPLETED"
            }
        )

    clean_filename, file_path = await extract_github_repo_docs(request.url)
    try:
        task_id = await create_document_task(workspace_id, clean_filename, conversation_id=request.conversation_id)
        background_tasks.add_task(
            process_document_background,
            task_id,
            file_path,
            workspace_id,
            request.conversation_id
        )
        return success_response(
            message="GitHub repository documentation queued for indexing",
            data={
                "task_id": task_id,
                "filename": clean_filename,
                "status": "PENDING"
            }
        )
    except Exception as e:
        if os.path.exists(file_path):
            os.remove(file_path)
        logger.exception("Failed to enqueue GitHub repository %s", clean_filename)
        raise HTTPException(status_code=500, detail="Failed to enqueue GitHub repository for processing.")

@router.get("/status/{task_id}", response_model=StandardResponse)
async def get_task_status(task_id: int, current_user: dict = Depends(get_current_user)):
    """
    Polls the processing status of a background ingestion task.
    """
    workspace_id = get_workspace_id(current_user)
    task = await get_document_task(task_id, workspace_id=workspace_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    
    return success_response(
        message=f"Task is {task['status']}",
        data=task
    )

@router.get("/stream/{task_id}")
async def stream_task_progress(task_id: int, current_user: dict = Depends(get_current_user)):
    """
    Streams live ingestion progress events for a background task using Server-Sent Events (SSE).
    Provides instant, zero-latency feedback on extraction, chunking, embedding, and GraphRAG.
    """
    workspace_id = get_workspace_id(current_user)
    task = await get_document_task(task_id, workspace_id=workspace_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")

    async def sse_event_generator():
        # If task is already completed or failed in database, emit terminal event immediately
        if task["status"] in ("COMPLETED", "FAILED"):
            payload = {
                "task_id": task_id,
                "stage": task["status"],
                "progress": 100 if task["status"] == "COMPLETED" else 0,
                "message": f"Task {task['status'].lower()}",
                "status": task["status"],
                "chunks_processed": task.get("chunks_processed", 0),
                "error_message": task.get("error_message")
            }
            yield f"event: {task['status'].lower()}\ndata: {json.dumps(payload)}\n\n"
            return

        async for event in progress_manager.subscribe(task_id):
            if event.get("stage") == "HEARTBEAT":
                yield ": keepalive\n\n"
                continue

            event_type = "complete" if event.get("status") == "COMPLETED" else ("error" if event.get("status") == "FAILED" else "progress")
            yield f"event: {event_type}\ndata: {json.dumps(event)}\n\n"

    return StreamingResponse(
        sse_event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


@router.post("/reset")
async def reset_database_router(conversation_id: Optional[int] = None, current_user: dict = Depends(get_current_user)):
    """
    Clears the workspace documents and vectors.
    """
    workspace_id = get_workspace_id(current_user)
    if conversation_id and not await verify_conversation_owner(conversation_id, workspace_id):
        raise HTTPException(status_code=403, detail="Access denied to this conversation.")

    try:
        await reset_database(workspace_id)
        return success_response(message="Database reset complete")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.delete("/file", response_model=StandardResponse)
async def delete_file(filename: str, conversation_id: Optional[int] = None, current_user: dict = Depends(get_current_user)):
    """
    Deletes a specific file physically and removes its chunks from the database.
    """
    workspace_id = get_workspace_id(current_user)
    if conversation_id and not await verify_conversation_owner(conversation_id, workspace_id):
        raise HTTPException(status_code=403, detail="Access denied to this conversation.")

    if not filename.strip():
        raise HTTPException(status_code=400, detail="Filename cannot be empty")
    
    # 1. Physical file delete
    file_path = os.path.join(settings.UPLOAD_DIR, filename)
    physical_deleted = False
    if os.path.exists(file_path):
        try:
            os.remove(file_path)
            physical_deleted = True
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to delete file physically: {str(e)}")
            
    # 2. Database chunks delete
    try:
        chunks_deleted = await delete_document_chunks(filename, workspace_id=workspace_id, conversation_id=conversation_id)
        # Also clean vector store
        from backend.database.vector_db import delete_vector_store_documents
        delete_vector_store_documents(filename, workspace_id=workspace_id, conversation_id=conversation_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to remove database records: {str(e)}")
        
    if not physical_deleted and chunks_deleted == 0:
        raise HTTPException(status_code=404, detail="File not found in active workspace")
        
    return success_response(
        message=f"Successfully removed {filename} from workspace",
        data={
            "filename": filename,
            "chunks_removed": chunks_deleted
        }
    )

@router.get("/files/{conversation_id}", response_model=StandardResponse)
async def get_files(conversation_id: int = Path(...), current_user: dict = Depends(get_current_user)):
    """
    Fetches the list of filenames active in the specified conversation.
    """
    workspace_id = get_workspace_id(current_user)
    if not await verify_conversation_owner(conversation_id, workspace_id):
        raise HTTPException(status_code=403, detail="Access denied to this conversation.")

    try:
        files = await get_files_for_workspace(workspace_id, conversation_id=conversation_id)
        return success_response(
            message="Files fetched successfully",
            data={"files": files}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))