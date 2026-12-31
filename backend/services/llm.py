from langchain_groq import ChatGroq
from backend.config.settings import settings
import os
from dotenv import load_dotenv

# Load environment variables from .env file (specifically GROQ_API_KEY)
load_dotenv()

def get_llm(streaming: bool = True, max_tokens: int = 2048, model: str = None):
    """
    Initializes the ChatGroq language model client.

    This function acts as a factory for the LLM instance used across the application.
    It configures the model with:
    - **Temperature = 0**: To ensure deterministic and factual outputs (crucial for RAG).
    - **Max Retries = 2**: To handle transient API errors gracefully.
    - **Max Tokens = 2048** (default): Caps completion length so Groq's Tokens Per Minute (TPM)
      allocation does not reject requests with HTTP 413.
    - **Model Name**: Pulled from global settings configuration or overridden via argument.

    Returns:
        ChatGroq: An instance of the LangChain-compatible Groq LLM wrapper.
    """
    chosen_model = model or settings.LLM_MODEL
    kwargs = {
        "model": chosen_model,
        "temperature": 0,
        "max_retries": 2,
        "streaming": streaming,
        "api_key": os.getenv("GROQ_API_KEY")
    }
    if max_tokens:
        kwargs["max_tokens"] = max_tokens

    # Hide internal chain-of-thought tokens for reasoning models (e.g. Qwen)
    if "qwen" in chosen_model.lower() or "deepseek" in chosen_model.lower():
        kwargs["reasoning_format"] = "hidden"

    return ChatGroq(**kwargs)
