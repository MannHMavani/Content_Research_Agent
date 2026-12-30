from typing import Any, Optional
from pydantic import BaseModel, field_validator


class PasteRequest(BaseModel):
    """
    Schema for the raw text ingestion endpoint (/ingestion/paste).

    Used when a user pastes text directly into the UI rather than uploading a file.

    Attributes:
        text (str): The raw content string to be processed and embedded.
        filename (str): An optional identifier for the content. 
                        Defaults to "pasted_content" if not provided.
    """
    text: str
    filename: str = "pasted_content"
    conversation_id: Optional[int] = None


class StandardResponse(BaseModel):
    """
    Standardized API response model for both success and error payloads.
    
    Attributes:
        status (int): HTTP status code.
        message (str): A human-readable status message for the UI.
        data (dict, optional): The payload for successful operations.
        error (dict, optional): Error details if any.
    """
    status: int
    message: str
    data: Optional[Any] = None
    error: Optional[Any] = None


MAX_CHAT_MESSAGE_CHARS = 16_000
VALID_CHAT_MODES = {"chat", "qa", "summarize", "compare", "extract", "insight", "deep_research"}


class ChatRequest(BaseModel):
    """
    Input schema for the chat and research tool endpoints.

    Attributes:
        message (str): The user's natural language query or command.
        conversation_id (int, optional): The ID of the conversation to append to.
        mode (str, optional): Explicit processing mode (e.g., 'deep_research', 'summarize', 'compare', 'extract', 'insight').
    """
    message: str
    conversation_id: Optional[int] = None
    mode: Optional[str] = None

    @field_validator("message")
    @classmethod
    def _validate_message(cls, v: str) -> str:
        stripped = (v or "").strip()
        if not stripped:
            raise ValueError("Message cannot be empty or whitespace.")
        if len(stripped) > MAX_CHAT_MESSAGE_CHARS:
            raise ValueError(f"Message must be {MAX_CHAT_MESSAGE_CHARS} characters or fewer.")
        return stripped

    @field_validator("mode")
    @classmethod
    def _validate_mode(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        normalized = v.strip().lower()
        if not normalized:
            return None
        if normalized not in VALID_CHAT_MODES:
            raise ValueError(f"Unsupported mode '{v}'.")
        return normalized


class CreateConversationRequest(BaseModel):
    title: str = "New Chat"

    @field_validator("title")
    @classmethod
    def _validate_title(cls, v: str) -> str:
        stripped = (v or "").strip()
        if not stripped:
            return "New Chat"
        if len(stripped) > 200:
            raise ValueError("Conversation title must be 200 characters or fewer.")
        return stripped


class RenameConversationRequest(BaseModel):
    title: str

    @field_validator("title")
    @classmethod
    def _validate_title(cls, v: str) -> str:
        stripped = (v or "").strip()
        if not stripped:
            raise ValueError("Conversation title cannot be empty.")
        if len(stripped) > 200:
            raise ValueError("Conversation title must be 200 characters or fewer.")
        return stripped


class UrlIngestRequest(BaseModel):
    url: str
    conversation_id: Optional[int] = None


class YouTubeIngestRequest(BaseModel):
    url: str
    conversation_id: Optional[int] = None


class GitHubIngestRequest(BaseModel):
    url: str
    conversation_id: Optional[int] = None
