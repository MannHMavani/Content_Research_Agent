import re
import asyncio
import logging
from typing import Optional
from langchain_core.messages import SystemMessage, HumanMessage
from backend.config.settings import settings
from backend.services.llm import get_llm
from backend.database.database import get_conversation, rename_conversation

logger = logging.getLogger(__name__)

TITLING_PROMPT = """You are an AI assistant that generates concise, descriptive titles for research sessions.
Based on the first user message, generate a professional, accurate title that is strictly 3 to 5 words.

Rules:
- Strictly 3 to 5 words.
- Title Case capitalization (e.g. "Quantum Computing Architecture", "Global Inflation Analysis 2024").
- Never use quotation marks, asterisks, brackets, or trailing punctuation.
- Never include prefixes like "Title:", "Topic:", "Chat on:", or "Research on:".
- Output ONLY the 3-5 words title, nothing else."""

def fallback_title(query: str) -> str:
    """Extracts a clean 3-5 word fallback title directly from the user query."""
    clean = re.sub(r'[^\w\s]', '', query).strip()
    words = clean.split()
    if not words:
        return "Research Session"
    selected = words[:5]
    title = " ".join(selected).title()
    return title if len(title) > 0 else "Research Session"

async def generate_conversation_title(user_message: str) -> str:
    """
    Generates a crisp, descriptive 3-5 word title from the user's initial query
    using a fast, lightweight LLM call with a 2.5-second timeout and robust fallback.
    """
    if not user_message or not user_message.strip():
        return "Research Session"

    trimmed_msg = user_message.strip()[:300]

    try:
        # Use fast, lightweight model with sufficient tokens for reasoning + output
        llm = get_llm(streaming=False, max_tokens=250, model=settings.TITLE_LLM_MODEL)
        messages = [
            SystemMessage(content=TITLING_PROMPT),
            HumanMessage(content=trimmed_msg)
        ]

        # 2.5s timeout prevents any lag on chat response
        response = await asyncio.wait_for(llm.ainvoke(messages), timeout=2.5)
        raw_title = response.content if hasattr(response, "content") else str(response)

        # Strip reasoning <think> blocks (case-insensitive & unclosed), markdown formatting, quotes, or trailing periods
        raw_title = re.sub(r'<think>.*?</think>', '', str(raw_title or ''), flags=re.DOTALL | re.IGNORECASE)
        raw_title = re.sub(r'<think>.*$', '', raw_title, flags=re.DOTALL | re.IGNORECASE).strip()
        cleaned = re.sub(r'["\'`*_#]', '', raw_title).strip()
        cleaned = re.sub(r'^(Title|Topic|Subject):\s*', '', cleaned, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r'\.+$', '', cleaned).strip()

        words = cleaned.split()
        if 2 <= len(words) <= 7:
            return " ".join(words[:5]).title()

        return fallback_title(trimmed_msg)
    except Exception as e:
        logger.debug(f"Auto-titling LLM call failed or timed out: {e}. Using fallback title.")
        return fallback_title(trimmed_msg)

async def maybe_auto_title_conversation(conversation_id: int, workspace_id: int, user_message: str) -> Optional[str]:
    """
    Checks if the conversation is eligible for auto-titling (still named 'New Chat' or default).
    If eligible, generates a title, persists it to the database, and returns the new title.
    """
    if not conversation_id or not workspace_id:
        return None

    try:
        conv = await get_conversation(conversation_id)
        if not conv:
            return None

        current_title = (conv.get("title") or "").strip()
        # Only auto-title exact generic placeholders (never overwrite user titles like "New Chat for Q4 Budget")
        default_titles = {"new chat", "untitled", "research session", "new session"}
        if current_title.lower() in default_titles:
            new_title = await generate_conversation_title(user_message)
            if new_title and new_title != current_title:
                await rename_conversation(conversation_id, new_title, workspace_id)
                logger.info(f"Auto-titled conversation {conversation_id} to '{new_title}'")
                return new_title
    except Exception as e:
        logger.warning(f"Failed to auto-title conversation {conversation_id}: {e}")

    return None
