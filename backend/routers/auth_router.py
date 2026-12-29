import logging
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse
from backend.config.settings import settings
from workos import WorkOSClient
import jwt
import secrets
from datetime import datetime, timedelta, timezone
from backend.database.database import get_or_create_user, get_user_workspace

logger = logging.getLogger(__name__)

# Initialize WorkOS client using the v9+ SDK
workos_client = WorkOSClient(
    api_key=settings.WORKOS_API_KEY,
    client_id=settings.WORKOS_CLIENT_ID,
)

router = APIRouter(
    prefix="/auth",
    tags=["Authentication"]
)

def create_jwt_token(data: dict):
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + timedelta(hours=24)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, settings.JWT_SECRET_KEY, algorithm="HS256")
    return encoded_jwt

def get_workos_session_id_from_token(access_token: str) -> str | None:
    """
    Decodes the WorkOS access token (without verification) to extract the session ID (sid claim).
    The access token is a JWT issued by WorkOS - we only need the payload, not signature verification.
    """
    try:
        payload = jwt.decode(access_token, options={"verify_signature": False})
        return payload.get("sid")
    except Exception:
        return None

@router.get("/login")
async def login():
    """
    Redirects the user to the WorkOS Authorization URL (uses cached session if available).
    """
    if not settings.WORKOS_CLIENT_ID or not settings.WORKOS_API_KEY:
        raise HTTPException(status_code=500, detail="WorkOS configuration is missing.")

    state = secrets.token_urlsafe(32)
    authorization_url = workos_client.user_management.get_authorization_url(
        redirect_uri=settings.WORKOS_REDIRECT_URI,
        provider="authkit",
        state=state,
    )
    response = RedirectResponse(url=authorization_url)
    response.set_cookie(
        key="oauth_state",
        value=state,
        httponly=True,
        samesite="lax",
        secure=settings.COOKIE_SECURE,
        max_age=600,
    )
    return response

@router.get("/callback")
async def callback(request: Request, code: str, state: str | None = None):
    """
    Exchanges the code for a WorkOS profile, generates a JWT, and sets an HttpOnly cookie.
    Validates the OAuth state parameter against the short-lived HttpOnly oauth_state cookie.
    """
    expected_state = request.cookies.get("oauth_state")
    if (
        not state
        or not expected_state
        or not secrets.compare_digest(
            state.encode("utf-8"), expected_state.encode("utf-8")
        )
    ):
        error_response = JSONResponse(
            status_code=400,
            content={
                "status": 400,
                "message": "Invalid or missing OAuth state parameter.",
                "error": {},
            },
        )
        error_response.delete_cookie(
            "oauth_state",
            httponly=True,
            samesite="lax",
            secure=settings.COOKIE_SECURE,
        )
        return error_response

    try:
        # Exchange the authorization code for a user profile using the new SDK
        auth_response = workos_client.user_management.authenticate_with_code(
            code=code,
        )
        workos_user = auth_response.user
        access_token = auth_response.access_token

        # Extract WorkOS session ID from the access token to enable session revocation later
        session_id = get_workos_session_id_from_token(access_token)

        # Sync user with database and fetch workspace
        db_user = await get_or_create_user(
            workos_id=workos_user.id,
            email=workos_user.email,
            first_name=workos_user.first_name,
            last_name=workos_user.last_name
        )
        workspace = await get_user_workspace(db_user.id)

        # Create JWT token for our session
        user_data = {
            "id": db_user.id,
            "workos_id": workos_user.id,
            "email": db_user.email,
            "first_name": db_user.first_name,
            "last_name": db_user.last_name,
            "workspace_id": workspace.id if workspace else None,
            "workos_session_id": session_id,  # Stored to allow proper session revocation
        }
        token = create_jwt_token(user_data)

        # Redirect to the frontend and set the HttpOnly cookie
        response = RedirectResponse(url="/")
        response.set_cookie(
            key="session_token",
            value=token,
            httponly=True,
            samesite="lax",
            secure=settings.COOKIE_SECURE,
            max_age=24 * 3600  # 24 hours
        )
        response.delete_cookie(
            "oauth_state",
            httponly=True,
            samesite="lax",
            secure=settings.COOKIE_SECURE,
        )
        return response
    except HTTPException:
        raise
    except Exception:
        logger.exception("Authentication callback failed")
        error_response = JSONResponse(
            status_code=400,
            content={
                "status": 400,
                "message": "Authentication failed.",
                "error": {},
            },
        )
        error_response.delete_cookie(
            "oauth_state",
            httponly=True,
            samesite="lax",
            secure=settings.COOKIE_SECURE,
        )
        return error_response

@router.get("/me")
async def get_me(request: Request):
    """
    Returns the currently authenticated user based on the HttpOnly cookie.
    """
    token = request.cookies.get("session_token")
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")

    try:
        payload = jwt.decode(token, settings.JWT_SECRET_KEY, algorithms=["HS256"])
        # Return user info without the internal session ID
        return {k: v for k, v in payload.items() if k != "workos_session_id"}
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token has expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")

@router.get("/logout")
async def logout(request: Request):
    """
    Revokes the WorkOS session server-side, clears the local session cookie,
    and clears the local session cookie.
    Revokes the session on WorkOS server-side so the next login forces fresh authentication.
    Uses GET so the browser can navigate directly without CORS issues.
    """
    # Try to revoke the WorkOS session server-side
    token = request.cookies.get("session_token")
    if token:
        try:
            payload = jwt.decode(token, settings.JWT_SECRET_KEY, algorithms=["HS256"])
            session_id = payload.get("workos_session_id")
            if session_id:
                # Revoke the session on WorkOS - this ensures the next login shows a fresh screen
                workos_client.user_management.revoke_session(session_id=session_id)
        except Exception:
            pass  # Always clear the local cookie even if revocation fails

    # Clear the local session cookie and redirect to home
    # WorkOS will detect the revoked session and show fresh login next time
    response = RedirectResponse(url="/", status_code=303)
    response.delete_cookie(
        "session_token",
        secure=settings.COOKIE_SECURE,
        httponly=True,
        samesite="lax",
    )
    return response
