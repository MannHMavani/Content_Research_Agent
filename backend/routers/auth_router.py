import asyncio
import logging
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse
from backend.config.settings import settings
from workos import WorkOSClient
import jwt
import secrets
from datetime import datetime, timedelta, timezone
from backend.database.database import get_or_create_user, get_user_workspace
from backend.utils.dependencies import get_current_user, parse_workspace_id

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
async def callback(
    request: Request,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
):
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

    if error or not code:
        error_response = JSONResponse(
            status_code=400,
            content={
                "status": 400,
                "message": "Authentication was cancelled or missing authorization code.",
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
        # Exchange the authorization code for a user profile off the event loop
        auth_response = await asyncio.to_thread(
            workos_client.user_management.authenticate_with_code,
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
        if not workspace:
            logger.error("User %s has no workspace after get_or_create_user", db_user.id)
            raise HTTPException(status_code=500, detail="Workspace initialization failed.")

        # Create JWT token for our session
        user_data = {
            "id": db_user.id,
            "workos_id": workos_user.id,
            "email": db_user.email,
            "first_name": db_user.first_name,
            "last_name": db_user.last_name,
            "workspace_id": workspace.id,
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
async def get_me(current_user: dict = Depends(get_current_user)):
    """
    Returns the currently authenticated user from cookie or Authorization Bearer header.
    """
    try:
        parse_workspace_id(current_user)
    except ValueError:
        raise HTTPException(status_code=401, detail="Workspace identity could not be established.")
    # Return user info without the internal session ID
    return {k: v for k, v in current_user.items() if k != "workos_session_id"}


async def _perform_logout(request: Request):
    # Try to revoke the WorkOS session server-side off the event loop
    token = request.cookies.get("session_token")
    if token:
        try:
            payload = jwt.decode(token, settings.JWT_SECRET_KEY, algorithms=["HS256"])
            session_id = payload.get("workos_session_id")
            if session_id:
                await asyncio.to_thread(
                    workos_client.user_management.revoke_session,
                    session_id=session_id,
                )
        except Exception:
            pass  # Always clear the local cookie even if revocation fails

    response = RedirectResponse(url="/", status_code=303)
    response.delete_cookie(
        "session_token",
        secure=settings.COOKIE_SECURE,
        httponly=True,
        samesite="lax",
    )
    return response


@router.post("/logout")
async def logout_post(request: Request):
    """Revokes the WorkOS session server-side and clears the local session cookie."""
    return await _perform_logout(request)


@router.get("/logout")
async def logout(request: Request):
    """
    Revokes the WorkOS session server-side and clears the local session cookie.
    Rejects cross-site GET requests (Sec-Fetch-Site: cross-site) to prevent logout CSRF.
    """
    sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
    if sec_fetch_site == "cross-site":
        raise HTTPException(status_code=403, detail="Cross-site logout request rejected.")
    return await _perform_logout(request)
