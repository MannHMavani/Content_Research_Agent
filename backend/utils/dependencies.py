from fastapi import Request, HTTPException, WebSocket, WebSocketException, status
import jwt
from backend.config.settings import settings

def parse_workspace_id(payload: dict) -> int:
    """Strictly parse a positive integer workspace_id from a JWT payload."""
    raw = payload.get("workspace_id") if isinstance(payload, dict) else None
    if raw is None or isinstance(raw, (bool, float)):
        raise ValueError("Invalid workspace_id")
    if isinstance(raw, int):
        ws_id = raw
    elif isinstance(raw, str) and raw.strip().isdigit():
        ws_id = int(raw.strip())
    else:
        raise ValueError("Invalid workspace_id")
    if ws_id <= 0:
        raise ValueError("Invalid workspace_id")
    return ws_id


def get_workspace_id(current_user: dict) -> int:
    """Helper to extract and validate a positive integer workspace_id from JWT payload."""
    try:
        return parse_workspace_id(current_user)
    except ValueError:
        raise HTTPException(status_code=401, detail="Workspace identity could not be established.")


def get_current_user(request: Request):
    """
    Dependency to verify the JWT session token in the HttpOnly cookie or Authorization header.
    Extracts the user payload if valid, otherwise raises a 401 Unauthorized error.
    """
    token = request.cookies.get("session_token")
    if not token:
        auth_header = request.headers.get("Authorization")
        if auth_header and auth_header.startswith("Bearer "):
            token = auth_header.split(" ", 1)[1].strip()

    if not token:
        raise HTTPException(status_code=401, detail="Authentication required")
    
    try:
        payload = jwt.decode(token, settings.JWT_SECRET_KEY, algorithms=["HS256"])
        return payload
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Session has expired. Please log in again.")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid session token.")

def get_current_user_ws(websocket: WebSocket):
    """
    Dependency to verify the JWT session token in the HttpOnly cookie for WebSockets.
    """
    token = websocket.cookies.get("session_token")
    if not token:
        raise WebSocketException(
            code=status.WS_1008_POLICY_VIOLATION,
            reason="Authentication required",
        )
    
    try:
        payload = jwt.decode(token, settings.JWT_SECRET_KEY, algorithms=["HS256"])
        return payload
    except jwt.ExpiredSignatureError:
        raise WebSocketException(
            code=status.WS_1008_POLICY_VIOLATION,
            reason="Session has expired. Please log in again.",
        )
    except jwt.InvalidTokenError:
        raise WebSocketException(
            code=status.WS_1008_POLICY_VIOLATION,
            reason="Invalid session token.",
        )

