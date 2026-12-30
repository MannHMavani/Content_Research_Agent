import asyncio
import os
import time
import json
import logging
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Path, Depends, BackgroundTasks
from fastapi.responses import StreamingResponse
from typing import Optional
from backend.schemas.api_models import (
    PasteRequest,
    UrlIngestRequest,
    YouTubeIngestRequest,
    GitHubIngestRequest,
    StandardResponse
)
from backend.utils.file_paths import (
    allocate_workspace_upload_path,
    get_workspace_frames_dir,
    get_workspace_upload_dir,
    sanitize_filename,
)
from backend.utils.responses import success_response
from backend.services.ingestion import process_document, process_document_background, reset_database
from backend.services.progress_manager import progress_manager
from backend.services.deduplication import compute_bytes_sha256, compute_file_sha256, compute_url_sha256, compute_text_sha256
from backend.services.extractors.web_extractor import extract_web_article
from backend.services.extractors.youtube_extractor import extract_youtube_transcript
from backend.services.extractors.github_extractor import extract_github_repo_docs
from backend.utils.dependencies import get_current_user, get_workspace_id
from backend.database.database import (
    _resolve_workspace_deletable_path,
    verify_conversation_owner,
    delete_document_chunks,
    get_document_paths_for_file,
    get_document_paths_for_workspace,
    get_files_for_workspace,
    is_storage_path_referenced_by_other_workspace,
    create_document_task,
    get_document_task,
    check_content_duplicate,
    link_document_to_conversation,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Upload validation constants
# ---------------------------------------------------------------------------
MAX_FILE_SIZE_BYTES = 100 * 1024 * 1024  # 100 MB hard limit per upload
_UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MB streaming read chunk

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


# In-flight ingestion dedup guard: maps (workspace_id, key) -> set of extra conversation_ids waiting to be linked
_inflight_ingest_keys: dict[tuple[int, str], set[int]] = {}
_inflight_lock = asyncio.Lock()


async def _try_acquire_inflight(
    workspace_id: int,
    key: str | None,
    conversation_id: Optional[int] = None,
) -> bool:
    if not key:
        return True
    async with _inflight_lock:
        token = (workspace_id, key)
        if token in _inflight_ingest_keys:
            if conversation_id is not None and conversation_id > 0:
                _inflight_ingest_keys[token].add(conversation_id)
            return False
        _inflight_ingest_keys[token] = set()
        return True


async def _release_and_link_inflight(
    workspace_id: int,
    keys: tuple[str | None, ...],
    *,
    content_hash: str | None = None,
    canonical_url: str | None = None,
    filename: str | None = None,
) -> None:
    waiters: set[int] = set()
    async with _inflight_lock:
        for key in keys:
            if not key:
                continue
            waiters.update(_inflight_ingest_keys.pop((workspace_id, key), set()))
    for target_conv_id in sorted(waiters):
        try:
            await link_document_to_conversation(
                workspace_id=workspace_id,
                content_hash=content_hash,
                canonical_url=canonical_url,
                filename=filename,
                target_conversation_id=target_conv_id,
            )
        except Exception:
            logger.exception(
                "Failed to link concurrent duplicate into conversation %s (workspace %s)",
                target_conv_id,
                workspace_id,
            )


def _release_inflight(workspace_id: int, key: str | None) -> None:
    if not key:
        return
    _inflight_ingest_keys.pop((workspace_id, key), None)


def _cleanup_uploaded_file(file_path: str, workspace_id: int) -> None:
    """Remove a temporary uploaded file and its empty slot directory inside the workspace."""
    if os.path.exists(file_path):
        try:
            os.remove(file_path)
        except OSError:
            logger.exception("Failed to clean up uploaded file")
    slot_dir = os.path.realpath(os.path.dirname(file_path))
    for ws_root in (get_workspace_upload_dir(workspace_id), get_workspace_frames_dir(workspace_id)):
        real_ws_dir = os.path.realpath(ws_root)
        try:
            if (
                os.path.commonpath([real_ws_dir, slot_dir]) == real_ws_dir
                and slot_dir != real_ws_dir
                and os.path.isdir(slot_dir)
                and not os.listdir(slot_dir)
            ):
                os.rmdir(slot_dir)
                break
        except (ValueError, OSError):
            pass


async def _link_duplicate_if_needed(
    workspace_id: int,
    conversation_id: Optional[int],
    duplicate: dict,
    *,
    content_hash: str | None = None,
    canonical_url: str | None = None,
    filename: str | None = None,
) -> None:
    """Link a reused workspace duplicate to the active conversation when one is specified."""
    if not duplicate or not conversation_id:
        return
    await link_document_to_conversation(
        workspace_id=workspace_id,
        content_hash=content_hash,
        canonical_url=canonical_url,
        filename=filename,
        target_conversation_id=conversation_id,
    )


def _validate_upload(file: UploadFile, safe_filename: str | None = None) -> None:
    """
    Validates uploaded file extension and size before writing to disk.

    Raises HTTPException 400 for unsupported types or files exceeding the
    size limit, preventing storage of unprocessable or oversized payloads.
    """
    target_name = safe_filename if safe_filename is not None else (file.filename or "")
    ext = os.path.splitext(target_name)[1].lower()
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
    if conversation_id is not None and not await verify_conversation_owner(conversation_id, workspace_id):
        raise HTTPException(status_code=403, detail="Access denied to this conversation.")

    # Sanitize and validate before creating any directory or writing bytes to disk.
    raw_name = file.filename or "upload"
    candidate_name = sanitize_filename(raw_name, fallback="upload")
    _validate_upload(file, safe_filename=candidate_name)

    safe_filename, file_path = allocate_workspace_upload_path(workspace_id, candidate_name)

    # Stream in 1 MB chunks and abort immediately if size exceeds limit.
    total_bytes = 0
    try:
        with open(file_path, "wb") as buffer:
            while True:
                chunk = await file.read(_UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_FILE_SIZE_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds the maximum allowed size of "
                               f"{MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB."
                    )
                buffer.write(chunk)
    except HTTPException:
        _cleanup_uploaded_file(file_path, workspace_id)
        raise
    except Exception:
        _cleanup_uploaded_file(file_path, workspace_id)
        logger.exception("Failed to write uploaded file for workspace %s", workspace_id)
        raise HTTPException(status_code=500, detail="Failed to store uploaded file.")

    # Content Deduplication Pre-Check (SHA-256) and task enqueue inside cleanup guard
    inflight_key: str | None = None
    try:
        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        file_hash = await asyncio.to_thread(compute_file_sha256, file_path)
        duplicate = await check_content_duplicate(
            workspace_id=workspace_id,
            content_hash=file_hash,
            filename=safe_filename,
            conversation_id=conversation_id
        )
        if duplicate:
            await _link_duplicate_if_needed(
                workspace_id,
                conversation_id,
                duplicate,
                content_hash=file_hash,
                filename=safe_filename,
            )
            # Reclaim temporary disk storage
            _cleanup_uploaded_file(file_path, workspace_id)
            logger.info("Duplicate file detected: '%s' matches existing '%s'. Short-circuiting.", safe_filename, duplicate["filename"])
            return success_response(
                message=f"'{safe_filename}' is already indexed in this workspace — reused existing embeddings (0 tokens used).",
                data={
                    "already_indexed": True,
                    "filename": duplicate["filename"],
                    "chunks_processed": duplicate["chunks_count"],
                    "status": "COMPLETED"
                }
            )

        if not await _try_acquire_inflight(workspace_id, file_hash, conversation_id=conversation_id):
            _cleanup_uploaded_file(file_path, workspace_id)
            return success_response(
                message=f"'{safe_filename}' is already being indexed in this workspace and will be linked automatically when ready.",
                data={
                    "already_indexed": True,
                    "filename": safe_filename,
                    "status": "PROCESSING",
                    "linked_when_ready": conversation_id is not None,
                }
            )
        inflight_key = file_hash

        task_id = await create_document_task(workspace_id, safe_filename, conversation_id=conversation_id)
        background_tasks.add_task(
            process_document_background,
            task_id,
            file_path,
            workspace_id,
            conversation_id,
            on_complete=lambda _k=file_hash, _fn=safe_filename: _release_and_link_inflight(
                workspace_id, (_k,), content_hash=_k, filename=_fn
            ),
        )
        inflight_key = None  # ownership transferred to background task
        logger.info("File upload accepted", extra={"filename": safe_filename, "workspace_id": workspace_id})
        return success_response(
            message="File upload accepted and processing in background",
            data={
                "task_id": task_id,
                "filename": safe_filename,
                "status": "PENDING"
            }
        )
    except HTTPException:
        if inflight_key:
            _release_inflight(workspace_id, inflight_key)
        _cleanup_uploaded_file(file_path, workspace_id)
        raise
    except BaseException as exc:
        if inflight_key:
            _release_inflight(workspace_id, inflight_key)
        _cleanup_uploaded_file(file_path, workspace_id)
        if isinstance(exc, Exception):
            logger.exception("Failed to enqueue upload task for %s", safe_filename)
            raise HTTPException(status_code=500, detail="Failed to enqueue file for processing.")
        raise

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
    if request.conversation_id is not None and not await verify_conversation_owner(request.conversation_id, workspace_id):
        raise HTTPException(status_code=403, detail="Access denied to this conversation.")

    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Content cannot be empty")

    # Content Deduplication Pre-Check (exact UTF-8 byte hash matches process_document's compute_file_sha256)
    raw_bytes = request.text.encode("utf-8")
    content_hash = compute_bytes_sha256(raw_bytes)
    text_hash = compute_text_sha256(request.text)
    duplicate = await check_content_duplicate(
        workspace_id=workspace_id,
        content_hash=content_hash,
        conversation_id=request.conversation_id
    )
    matched_hash = content_hash
    if not duplicate and text_hash != content_hash:
        duplicate = await check_content_duplicate(
            workspace_id=workspace_id,
            content_hash=text_hash,
            conversation_id=request.conversation_id
        )
        matched_hash = text_hash
    if duplicate:
        await _link_duplicate_if_needed(
            workspace_id,
            request.conversation_id,
            duplicate,
            content_hash=matched_hash,
        )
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

    # Lock on raw UTF-8 content_hash (matches upload_file's file_hash so paste + .txt upload coordinate!)
    if not await _try_acquire_inflight(workspace_id, content_hash, conversation_id=request.conversation_id):
        return success_response(
            message="Pasted content is already being indexed in this workspace and will be linked automatically when ready.",
            data={
                "already_indexed": True,
                "filename": sanitize_filename(request.filename, fallback="pasted_content"),
                "status": "PROCESSING",
                "linked_when_ready": request.conversation_id is not None,
            }
        )

    file_path: str | None = None
    try:
        timestamp = int(time.time())
        base_name = sanitize_filename(request.filename, fallback="pasted_content")
        stem, ext = os.path.splitext(base_name)
        if ext.lower() in {".txt", ".md"}:
            base_name = stem or "pasted_content"
        clean_filename, file_path = allocate_workspace_upload_path(workspace_id, f"{base_name}_{timestamp}.txt")

        with open(file_path, "wb") as f:
            f.write(raw_bytes)
            
        task_id = await create_document_task(workspace_id, clean_filename, conversation_id=request.conversation_id)
        background_tasks.add_task(
            process_document_background,
            task_id,
            file_path,
            workspace_id,
            request.conversation_id,
            extra_metadata={"text_hash": text_hash},
            on_complete=lambda _k=content_hash, _fn=clean_filename: _release_and_link_inflight(
                workspace_id, (_k,), content_hash=_k, filename=_fn
            ),
        )
        return success_response(
            message="Pasted content accepted and processing in background",
            data={
                "task_id": task_id,
                "filename": clean_filename,
                "status": "PENDING"
            }
        )
    except BaseException as exc:
        _release_inflight(workspace_id, content_hash)
        if file_path:
            _cleanup_uploaded_file(file_path, workspace_id)
        if isinstance(exc, Exception):
            logger.exception("Failed to enqueue pasted content for workspace %s", workspace_id)
            raise HTTPException(status_code=500, detail="Failed to enqueue pasted content for processing.")
        raise

@router.post("/url", response_model=StandardResponse)
async def ingest_url(
    request: UrlIngestRequest,
    background_tasks: BackgroundTasks,
    current_user: dict = Depends(get_current_user)
):
    """Scrapes a public web article or documentation page and enqueues it for indexing."""
    workspace_id = get_workspace_id(current_user)
    if request.conversation_id is not None and not await verify_conversation_owner(request.conversation_id, workspace_id):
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
        await _link_duplicate_if_needed(
            workspace_id,
            request.conversation_id,
            duplicate,
            content_hash=url_hash,
            canonical_url=canonical_url,
        )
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

    if not await _try_acquire_inflight(workspace_id, url_hash, conversation_id=request.conversation_id):
        return success_response(
            message="Web article is already being indexed in this workspace and will be linked automatically when ready.",
            data={"already_indexed": True, "filename": canonical_url, "status": "PROCESSING", "linked_when_ready": request.conversation_id is not None},
        )

    file_path: str | None = None
    try:
        clean_filename, file_path = await extract_web_article(request.url, workspace_id=workspace_id)
        task_id = await create_document_task(workspace_id, clean_filename, conversation_id=request.conversation_id)
        background_tasks.add_task(
            process_document_background,
            task_id,
            file_path,
            workspace_id,
            request.conversation_id,
            extra_metadata={"canonical_url": canonical_url, "url_hash": url_hash},
            on_complete=lambda _k=url_hash, _u=canonical_url, _fn=clean_filename: _release_and_link_inflight(
                workspace_id, (_k,), content_hash=_k, canonical_url=_u, filename=_fn
            ),
        )
        return success_response(
            message="Web article scraped and queued for indexing",
            data={
                "task_id": task_id,
                "filename": clean_filename,
                "status": "PENDING"
            }
        )
    except HTTPException:
        _release_inflight(workspace_id, url_hash)
        if file_path:
            _cleanup_uploaded_file(file_path, workspace_id)
        raise
    except BaseException as exc:
        _release_inflight(workspace_id, url_hash)
        if file_path:
            _cleanup_uploaded_file(file_path, workspace_id)
        if isinstance(exc, Exception):
            logger.exception("Failed to enqueue web article")
            raise HTTPException(status_code=500, detail="Failed to enqueue web article for processing.")
        raise

@router.post("/youtube", response_model=StandardResponse)
async def ingest_youtube(
    request: YouTubeIngestRequest,
    background_tasks: BackgroundTasks,
    current_user: dict = Depends(get_current_user)
):
    """Extracts transcript from a YouTube video and enqueues it for indexing."""
    workspace_id = get_workspace_id(current_user)
    if request.conversation_id is not None and not await verify_conversation_owner(request.conversation_id, workspace_id):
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
        await _link_duplicate_if_needed(
            workspace_id,
            request.conversation_id,
            duplicate,
            content_hash=url_hash,
            canonical_url=canonical_url,
        )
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

    if not await _try_acquire_inflight(workspace_id, url_hash, conversation_id=request.conversation_id):
        return success_response(
            message="YouTube transcript is already being indexed in this workspace and will be linked automatically when ready.",
            data={"already_indexed": True, "filename": canonical_url, "status": "PROCESSING", "linked_when_ready": request.conversation_id is not None},
        )

    file_path: str | None = None
    try:
        clean_filename, file_path = await extract_youtube_transcript(request.url, workspace_id=workspace_id)
        task_id = await create_document_task(workspace_id, clean_filename, conversation_id=request.conversation_id)
        background_tasks.add_task(
            process_document_background,
            task_id,
            file_path,
            workspace_id,
            request.conversation_id,
            extra_metadata={"canonical_url": canonical_url, "url_hash": url_hash},
            on_complete=lambda _k=url_hash, _u=canonical_url, _fn=clean_filename: _release_and_link_inflight(
                workspace_id, (_k,), content_hash=_k, canonical_url=_u, filename=_fn
            ),
        )
        return success_response(
            message="YouTube transcript extracted and queued for indexing",
            data={
                "task_id": task_id,
                "filename": clean_filename,
                "status": "PENDING"
            }
        )
    except HTTPException:
        _release_inflight(workspace_id, url_hash)
        if file_path:
            _cleanup_uploaded_file(file_path, workspace_id)
        raise
    except BaseException as exc:
        _release_inflight(workspace_id, url_hash)
        if file_path:
            _cleanup_uploaded_file(file_path, workspace_id)
        if isinstance(exc, Exception):
            logger.exception("Failed to enqueue YouTube transcript")
            raise HTTPException(status_code=500, detail="Failed to enqueue YouTube transcript for processing.")
        raise

@router.post("/github", response_model=StandardResponse)
async def ingest_github(
    request: GitHubIngestRequest,
    background_tasks: BackgroundTasks,
    current_user: dict = Depends(get_current_user)
):
    """Ingests documentation, README, and tree structure from a public GitHub repository."""
    workspace_id = get_workspace_id(current_user)
    if request.conversation_id is not None and not await verify_conversation_owner(request.conversation_id, workspace_id):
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
        await _link_duplicate_if_needed(
            workspace_id,
            request.conversation_id,
            duplicate,
            content_hash=url_hash,
            canonical_url=canonical_url,
        )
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

    if not await _try_acquire_inflight(workspace_id, url_hash, conversation_id=request.conversation_id):
        return success_response(
            message="GitHub repository is already being indexed in this workspace and will be linked automatically when ready.",
            data={"already_indexed": True, "filename": canonical_url, "status": "PROCESSING", "linked_when_ready": request.conversation_id is not None},
        )

    file_path: str | None = None
    try:
        clean_filename, file_path = await extract_github_repo_docs(request.url, workspace_id=workspace_id)
        task_id = await create_document_task(workspace_id, clean_filename, conversation_id=request.conversation_id)
        background_tasks.add_task(
            process_document_background,
            task_id,
            file_path,
            workspace_id,
            request.conversation_id,
            extra_metadata={"canonical_url": canonical_url, "url_hash": url_hash},
            on_complete=lambda _k=url_hash, _u=canonical_url, _fn=clean_filename: _release_and_link_inflight(
                workspace_id, (_k,), content_hash=_k, canonical_url=_u, filename=_fn
            ),
        )
        return success_response(
            message="GitHub repository documentation queued for indexing",
            data={
                "task_id": task_id,
                "filename": clean_filename,
                "status": "PENDING"
            }
        )
    except HTTPException:
        _release_inflight(workspace_id, url_hash)
        if file_path:
            _cleanup_uploaded_file(file_path, workspace_id)
        raise
    except BaseException as exc:
        _release_inflight(workspace_id, url_hash)
        if file_path:
            _cleanup_uploaded_file(file_path, workspace_id)
        if isinstance(exc, Exception):
            logger.exception("Failed to enqueue GitHub repository")
            raise HTTPException(status_code=500, detail="Failed to enqueue GitHub repository for processing.")
        raise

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
            terminal_event = "complete" if task["status"] == "COMPLETED" else "error"
            yield f"event: {terminal_event}\ndata: {json.dumps(payload)}\n\n"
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
    Clears documents and vectors for the specified conversation, or the entire workspace if omitted.
    """
    workspace_id = get_workspace_id(current_user)
    if conversation_id is not None and not await verify_conversation_owner(conversation_id, workspace_id):
        raise HTTPException(status_code=403, detail="Access denied to this conversation.")

    try:
        if conversation_id is not None:
            await reset_database(workspace_id, conversation_id=conversation_id)
            return success_response(message="Conversation reset complete")
        await reset_database(workspace_id)
        return success_response(message="Database reset complete")
    except Exception:
        logger.exception("Failed to reset workspace %s (conversation_id=%s)", workspace_id, conversation_id)
        raise HTTPException(status_code=500, detail="Failed to reset workspace database.")

@router.delete("/file", response_model=StandardResponse)
async def delete_file(filename: str, conversation_id: Optional[int] = None, current_user: dict = Depends(get_current_user)):
    """
    Deletes a specific file physically and removes its chunks from the database.
    """
    workspace_id = get_workspace_id(current_user)
    if conversation_id is not None and not await verify_conversation_owner(conversation_id, workspace_id):
        raise HTTPException(status_code=403, detail="Access denied to this conversation.")

    if not filename or not filename.strip():
        raise HTTPException(status_code=400, detail="Filename cannot be empty")

    if (
        "/" in filename
        or "\\" in filename
        or "\x00" in filename
        or filename in (".", "..")
        or sanitize_filename(filename, fallback="") != filename
    ):
        raise HTTPException(status_code=400, detail="Invalid filename")

    # 1. Resolve workspace-owned document paths before deleting any records
    try:
        owned_paths = await get_document_paths_for_file(
            filename,
            workspace_id=workspace_id,
            conversation_id=conversation_id,
        )
    except Exception:
        logger.exception("Failed to look up document paths for workspace %s", workspace_id)
        raise HTTPException(status_code=500, detail="Failed to remove document records.")

    # Guard against wiping multiple distinct uploads sharing the same basename
    distinct_upload_sources = {
        p for p in owned_paths
        if "extracted_frames" not in p.replace("\\", "/").split("/")
    }
    if len(distinct_upload_sources) > 1:
        detail = (
            f"Multiple distinct files share the name '{filename}' in this conversation. "
            "Use conversation reset or delete by unique slot."
            if conversation_id is not None
            else f"Multiple distinct files share the name '{filename}'. Please specify a conversation_id."
        )
        raise HTTPException(status_code=409, detail=detail)

    # 2. When deleting across the whole workspace (conversation_id is None), every matching
    #    non-frame source is guaranteed orphaned — delete Chroma vectors BEFORE Postgres rows
    #    so a vector-store failure never leaves DB rows deleted and retries returning 404.
    if conversation_id is None and owned_paths:
        pre_orphaned = [
            raw_path for raw_path in owned_paths
            if "extracted_frames" not in raw_path.replace("\\", "/").split("/")
        ]
        if pre_orphaned:
            try:
                from backend.database.vector_db import delete_vector_store_sources
                await asyncio.to_thread(delete_vector_store_sources, pre_orphaned, workspace_id=workspace_id)
            except Exception:
                logger.exception("Failed to remove vector store records for workspace %s", workspace_id)
                raise HTTPException(status_code=500, detail="Failed to remove document records.")

    # 3. Database chunks delete
    try:
        chunks_deleted = await delete_document_chunks(filename, workspace_id=workspace_id, conversation_id=conversation_id)
    except Exception:
        logger.exception("Failed to remove database records for workspace %s", workspace_id)
        raise HTTPException(status_code=500, detail="Failed to remove document records.")

    if not owned_paths and chunks_deleted == 0:
        raise HTTPException(status_code=404, detail="File not found in active workspace")

    # 4. Determine remaining workspace references before deleting vectors (conversation-scoped) or physical files
    remaining_ws_paths: set[str] = set()
    remaining_resolved_paths: set[str] = set()
    if conversation_id is not None and owned_paths:
        try:
            remaining_ws_paths = set(await get_document_paths_for_workspace(workspace_id))
            for rem_path in remaining_ws_paths:
                rem_info = _resolve_workspace_deletable_path(rem_path, workspace_id)
                if rem_info is not None:
                    remaining_resolved_paths.add(rem_info[0])
        except Exception:
            logger.exception("Failed to check remaining workspace paths for workspace %s", workspace_id)
            raise HTTPException(status_code=500, detail="Failed to delete file physically.")

    if conversation_id is not None:
        orphaned_sources: list[str] = []
        for raw_path in owned_paths:
            if "extracted_frames" in raw_path.replace("\\", "/").split("/"):
                continue
            if raw_path in remaining_ws_paths:
                continue
            resolved_info = _resolve_workspace_deletable_path(raw_path, workspace_id)
            if resolved_info is not None and resolved_info[0] in remaining_resolved_paths:
                continue
            orphaned_sources.append(raw_path)

        if orphaned_sources:
            try:
                from backend.database.vector_db import delete_vector_store_sources
                await asyncio.to_thread(delete_vector_store_sources, orphaned_sources, workspace_id=workspace_id)
            except Exception:
                logger.exception("Failed to remove vector store records for workspace %s", workspace_id)
                raise HTTPException(status_code=500, detail="Failed to remove document records.")

    # 4. Physically delete only resolved paths owned by this workspace (or unshared legacy flat files)
    physical_deleted = False
    for raw_path in owned_paths:
        if raw_path in remaining_ws_paths:
            continue
        resolved_info = _resolve_workspace_deletable_path(raw_path, workspace_id)
        if resolved_info is None:
            continue
        resolved_path, is_scoped = resolved_info
        if resolved_path in remaining_resolved_paths:
            continue
        if not is_scoped and await is_storage_path_referenced_by_other_workspace(
            raw_path,
            exclude_workspace_id=workspace_id,
        ):
            continue
        try:
            os.remove(resolved_path)
            if is_scoped:
                _cleanup_uploaded_file(resolved_path, workspace_id)
            physical_deleted = True
        except FileNotFoundError:
            pass
        except OSError:
            logger.exception("Failed to delete file physically for workspace %s", workspace_id)
            raise HTTPException(status_code=500, detail="Failed to delete file physically.")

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
    except Exception:
        logger.exception("Failed to fetch files for workspace %s", workspace_id)
        raise HTTPException(status_code=500, detail="Failed to fetch workspace files.")