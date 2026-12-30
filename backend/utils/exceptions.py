import logging
from fastapi import Request, HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from fastapi import FastAPI

logger = logging.getLogger(__name__)


def add_exception_handlers(app: FastAPI):
    """
    Registers global exception handlers for the FastAPI application.

    HTTPException details are forwarded as-is (they are intentionally
    user-facing).  Unhandled exceptions are logged server-side with the
    full traceback but only a generic "Internal server error" message is
    returned to the client, preventing stack traces, file paths, SQL
    queries, or model names from leaking into API responses.
    """

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content={"status": exc.status_code, "message": str(exc.detail), "error": {}}
        )

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        # Log the full exception with traceback for server-side debugging.
        logger.exception(
            "Unhandled exception on %s %s", request.method, request.url.path
        )
        return JSONResponse(
            status_code=500,
            content={"status": 500, "message": "Internal server error.", "error": {}}
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content={"status": 422, "message": "Validation Error", "error": jsonable_encoder(exc.errors())}
        )
