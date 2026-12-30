import uvicorn
import os
import sys
import warnings

# Suppress harmless resource_tracker warning triggered by PyTorch/Tokenizers during uvicorn reload
warnings.filterwarnings("ignore", category=UserWarning, module="multiprocessing.resource_tracker")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from backend.utils.exceptions import add_exception_handlers
from backend.utils.dependencies import get_current_user
from backend.utils.file_paths import (
    get_workspace_frames_dir,
    get_workspace_upload_dir,
    parse_storage_request_path,
    resolve_within_directory,
)
from backend.database.database import workspace_owns_storage_file

# Ensure the backend module can be found in the system path.
# This fixes import errors when running the script directly from the root directory.
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from backend.config.settings import settings
from backend.routers import ingestion_router
from backend.routers import chat_router
from backend.routers import auth_router

"""
Content Research Agent - Main Entry Point

This script bootstraps the FastAPI application, configuring:
1.  **Middleware**: Sets up CORS to allow communication with the frontend.
2.  **Routing**: Aggregates endpoints from the Ingestion and Chat modules.
3.  **Static Files**: Serves the frontend assets directly for a monolithic deployment.
"""

# Initialize the ASGI application
app = FastAPI(title=settings.PROJECT_NAME, version=settings.VERSION)

# --- CORS Configuration ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


# --- Security Headers Middleware ---
@app.middleware("http")
async def add_security_headers(request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    if settings.COOKIE_SECURE:
        response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
    return response

# --- Router Registration ---
# Mount the specialized routers to keep the API logic modular and clean.
app.include_router(auth_router.router)
app.include_router(ingestion_router.router)
app.include_router(chat_router.router)

# --- Exception Handlers ---
add_exception_handlers(app)

# --- Frontend serving and Storage ---
# Mount the "frontend" directory to serve static assets (JS, CSS, Images).
app.mount("/static", StaticFiles(directory="frontend"), name="static")
# Serve authenticated, workspace-scoped storage files with strict path containment.
@app.get("/storage/{path:path}")
async def serve_storage_file(path: str, current_user: dict = Depends(get_current_user)):
    """Serve files strictly within the authenticated user's workspace storage."""
    raw_ws_id = current_user.get("workspace_id") if isinstance(current_user, dict) else None
    if raw_ws_id is None or isinstance(raw_ws_id, (bool, float)):
        raise HTTPException(status_code=401, detail="Authentication required")
    try:
        workspace_id = int(raw_ws_id)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=401, detail="Authentication required") from exc
    if workspace_id <= 0:
        raise HTTPException(status_code=401, detail="Authentication required")

    top_dir, subpath = parse_storage_request_path(path)
    expected_ws_prefix = f"ws_{workspace_id}"
    private_headers = {
        "X-Content-Type-Options": "nosniff",
        "Cache-Control": "private, no-store",
    }

    if top_dir in ("uploads", "extracted_frames") and subpath.startswith("ws_"):
        if "/" not in subpath:
            raise HTTPException(status_code=403, detail="Access denied")
        ws_prefix, rest = subpath.split("/", 1)
        if ws_prefix != expected_ws_prefix:
            raise HTTPException(status_code=403, detail="Access denied")
        ws_dir = (
            get_workspace_upload_dir(workspace_id)
            if top_dir == "uploads"
            else get_workspace_frames_dir(workspace_id)
        )
        resolved = resolve_within_directory(ws_dir, rest)
    else:
        # Legacy flat file: disallow nested paths so ws_ prefixes cannot be bypassed.
        if "/" in subpath:
            raise HTTPException(status_code=403, detail="Access denied")
        if top_dir == "extracted_frames":
            base_dir = os.path.join(settings.STORAGE_DIR, "extracted_frames")
            category = "extracted_frames"
        else:
            base_dir = settings.UPLOAD_DIR
            category = "uploads"

        raw_legacy_path = os.path.join(base_dir, subpath)
        if os.path.islink(raw_legacy_path):
            raise HTTPException(status_code=403, detail="Access denied")

        resolved = resolve_within_directory(base_dir, subpath)
        if os.path.dirname(resolved) != os.path.realpath(base_dir):
            raise HTTPException(status_code=403, detail="Access denied")
        if not await workspace_owns_storage_file(workspace_id, subpath, category):
            raise HTTPException(
                status_code=404,
                detail="File not found",
                headers={"Cache-Control": "private, no-store"},
            )

    if not os.path.isfile(resolved):
        raise HTTPException(
            status_code=404,
            detail="File not found",
            headers={"Cache-Control": "private, no-store"},
        )

    return FileResponse(resolved, headers=private_headers)

@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return FileResponse("frontend/favicon.svg")

@app.get("/")
async def home():
    """
    Serves the main entry point (index.html) for the frontend application.
    
    This allows the backend to serve the UI directly, making it easy to run
    the full stack locally without a separate Node.js server.
    """
    return FileResponse("frontend/index.html")
    

if __name__ == "__main__":
    """
    Entry point for local development.
    
    Uses Uvicorn as the ASGI server.
    - host="0.0.0.0": Makes the server accessible on the local network.
    - port=8000: Standard FastAPI port.
    - reload=True: Enables hot-reloading when code changes are detected.
    """
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)