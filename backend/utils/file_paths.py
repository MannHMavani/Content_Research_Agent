"""Workspace-scoped file path sanitization, allocation, and containment helpers."""

import os
import re
from urllib.parse import unquote
from uuid import uuid4
from fastapi import HTTPException

from backend.config.settings import settings

_MAX_FILENAME_LENGTH = 180
_ALLOWED_STORAGE_TOP_DIRS = frozenset({"uploads", "extracted_frames"})
_UNSAFE_CHARS_RE = re.compile(r"[\x00-\x1f\x7f'\"<>]")


def _validate_workspace_id(workspace_id: int) -> int:
    """Validate that workspace_id is a positive integer."""
    if isinstance(workspace_id, (bool, float)):
        raise ValueError("workspace_id must be a positive integer")
    try:
        ws_id = int(workspace_id)
    except (TypeError, ValueError) as exc:
        raise ValueError("workspace_id must be a positive integer") from exc
    if ws_id <= 0:
        raise ValueError("workspace_id must be a positive integer")
    return ws_id


def sanitize_filename(raw_name: str, fallback: str = "file") -> str:
    """
    Sanitize an untrusted filename into a safe single-segment basename.

    Strips directory components (across both '/' and '\\'), null bytes,
    control characters, quotes, and angle brackets, rejects '.'/'..'/all-dot
    names, and truncates long stems while preserving the file extension.
    """
    if not raw_name or not isinstance(raw_name, str):
        return fallback

    cleaned = raw_name.replace("\x00", "")
    segments = [seg for seg in re.split(r"[/\\]+", cleaned) if seg]
    if not segments:
        return fallback

    candidate = _UNSAFE_CHARS_RE.sub("", segments[-1]).strip()
    if not candidate or set(candidate) == {"."}:
        return fallback

    if len(candidate) > _MAX_FILENAME_LENGTH:
        stem, ext = os.path.splitext(candidate)
        if ext and len(ext) < _MAX_FILENAME_LENGTH:
            candidate = f"{stem[: _MAX_FILENAME_LENGTH - len(ext)]}{ext}"
        else:
            candidate = candidate[:_MAX_FILENAME_LENGTH]
        if not candidate or set(candidate) == {"."}:
            return fallback

    return candidate


def get_workspace_upload_dir(workspace_id: int) -> str:
    """Return the workspace-isolated upload directory path."""
    ws_id = _validate_workspace_id(workspace_id)
    return os.path.join(settings.UPLOAD_DIR, f"ws_{ws_id}")


def get_workspace_frames_dir(workspace_id: int) -> str:
    """Return the workspace-isolated extracted frames directory path."""
    ws_id = _validate_workspace_id(workspace_id)
    return os.path.join(settings.STORAGE_DIR, "extracted_frames", f"ws_{ws_id}")


def allocate_workspace_upload_path(
    workspace_id: int,
    raw_filename: str,
    create_dir: bool = True,
) -> tuple[str, str]:
    """
    Allocate a collision-free upload path within the workspace's upload folder.

    Returns `(safe_filename, full_path)` under `<UPLOAD_DIR>/ws_{workspace_id}/{uuid8}/{safe_filename}`.
    """
    safe_name = sanitize_filename(raw_filename)
    ws_dir = get_workspace_upload_dir(workspace_id)
    slot_dir = os.path.join(ws_dir, uuid4().hex[:8])
    if create_dir:
        os.makedirs(slot_dir, exist_ok=True)
    return safe_name, os.path.join(slot_dir, safe_name)


def resolve_within_directory(base_dir: str, relative_or_full_path: str) -> str:
    """
    Resolve a target path and verify it stays strictly within `base_dir`.

    Uses `os.path.realpath` to defeat symlink escapes and rejects null bytes,
    backslashes, directory escapes, and resolving to `base_dir` itself.
    """
    if (
        not base_dir
        or not relative_or_full_path
        or not isinstance(base_dir, str)
        or not isinstance(relative_or_full_path, str)
    ):
        raise HTTPException(status_code=403, detail="Access denied")

    if "\x00" in relative_or_full_path or "\\" in relative_or_full_path:
        raise HTTPException(status_code=403, detail="Access denied")

    real_base = os.path.realpath(base_dir)
    joined = os.path.join(real_base, relative_or_full_path)
    real_target = os.path.realpath(joined)

    try:
        common = os.path.commonpath([real_base, real_target])
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="Access denied") from exc

    if common != real_base or real_target == real_base:
        raise HTTPException(status_code=403, detail="Access denied")

    return real_target


def parse_storage_request_path(raw_path: str) -> tuple[str, str]:
    """
    Validate and parse a public storage request path.

    URL-decodes up to 2 passes to catch double-encoding, rejects null bytes,
    backslashes, leading slashes, empty/'.'/'..' segments, and restricts
    multi-segment paths to `'uploads'` or `'extracted_frames'`.
    Returns `(top_dir, subpath)` or `("", filename)` for legacy bare image names.
    """
    if not raw_path or not isinstance(raw_path, str):
        raise HTTPException(status_code=403, detail="Access denied")

    decoded = raw_path
    for _ in range(2):
        if "\x00" in decoded or "\\" in decoded or decoded.startswith("/"):
            raise HTTPException(status_code=403, detail="Access denied")
        decoded = unquote(decoded)

    if not decoded or "\x00" in decoded or "\\" in decoded or decoded.startswith("/"):
        raise HTTPException(status_code=403, detail="Access denied")

    parts = decoded.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise HTTPException(status_code=403, detail="Access denied")

    if len(parts) == 1:
        return ("", parts[0])

    top_dir = parts[0]
    if top_dir not in _ALLOWED_STORAGE_TOP_DIRS:
        raise HTTPException(status_code=403, detail="Access denied")

    return (top_dir, "/".join(parts[1:]))
