import os
import logging
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# Insecure default sentinel — deliberately recognisable so the startup guard
# below catches it immediately if JWT_SECRET_KEY was not set in .env.
_INSECURE_JWT_DEFAULT = "change_me_to_a_secure_random_string_in_production"
_DEFAULT_ALLOWED_ORIGINS = ["http://localhost:8000", "http://127.0.0.1:8000"]


def _parse_allowed_origins(raw: str | None) -> list[str]:
    if raw is None or not raw.strip():
        return list(_DEFAULT_ALLOWED_ORIGINS)
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins if origins else list(_DEFAULT_ALLOWED_ORIGINS)


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    normalized = raw.strip().lower()
    if normalized in ("1", "true", "yes", "on"):
        return True
    if normalized in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"Invalid boolean value {raw!r}; expected one of: 1, true, yes, on, 0, false, no, off."
    )


class Settings:
    """
    Central configuration management for the Content Research Agent.

    This class defines global constants, file system paths, and model identifiers
    used throughout the application. It ensures that necessary storage directories
    are established upon initialization.

    Attributes:
        PROJECT_NAME (str): The display name of the application.
        VERSION (str): The current semantic version of the agent.
        BASE_DIR (str): The root directory of the project, calculated dynamically.
        STORAGE_DIR (str): The main directory for persistent data.
        UPLOAD_DIR (str): The subdirectory where raw uploaded files are stored.
        LOCAL_DB_DIR (str): The subdirectory where the SQLite database persists.
        LLM_MODEL (str): The specific LLM version identifier (e.g., for Groq or Ollama).
        RETRIEVAL_STRATEGY (str): The retrieval strategy, e.g., 'vectorless', 'vector', 'hybrid'.
        WORKOS_CLIENT_ID (str): WorkOS Client ID
        WORKOS_API_KEY (str): WorkOS API Key
        WORKOS_REDIRECT_URI (str): OAuth Callback URI
        JWT_SECRET_KEY (str): Secret for signing session JWTs — MUST be set in .env
        ENV (str): Deployment environment name (e.g., development, production)
        ALLOWED_ORIGINS (list[str]): Explicit CORS allowlist of frontend origins
        COOKIE_SECURE (bool): Whether auth cookies require HTTPS transport
    """
    PROJECT_NAME: str = "Content Research Agent"
    VERSION: str = "1.0.0"

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    STORAGE_DIR = os.path.join(BASE_DIR, "storage")
    UPLOAD_DIR = os.path.join(STORAGE_DIR, "uploads")
    LOCAL_DB_DIR = os.path.join(STORAGE_DIR, "local_db")

    LLM_MODEL: str = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
    FALLBACK_LLM_MODEL: str = os.getenv("FALLBACK_LLM_MODEL", "openai/gpt-oss-20b")
    TITLE_LLM_MODEL: str = os.getenv("TITLE_LLM_MODEL", "openai/gpt-oss-20b")
    GEMINI_VISION_MODELS: list[str]
    RETRIEVAL_STRATEGY: str = "vectorless"
    POSTGRES_URL: str = os.getenv("DB_URL", "postgresql+asyncpg://localhost:5432/content_agent")

    WORKOS_CLIENT_ID: str = os.getenv("WORKOS_CLIENT_ID", "")
    WORKOS_API_KEY: str = os.getenv("WORKOS_API_KEY", "")
    WORKOS_REDIRECT_URI: str
    ENV: str
    ALLOWED_ORIGINS: list[str]
    COOKIE_SECURE: bool

    # Read from environment only — no insecure default is accepted at runtime.
    JWT_SECRET_KEY: str = os.getenv("JWT_SECRET_KEY", _INSECURE_JWT_DEFAULT)

    def __init__(self):
        self.ENV = os.getenv("ENV", "development").strip().lower()
        self.WORKOS_REDIRECT_URI = os.getenv(
            "WORKOS_REDIRECT_URI", "http://localhost:8000/auth/callback"
        )
        self.ALLOWED_ORIGINS = _parse_allowed_origins(os.getenv("ALLOWED_ORIGINS"))
        self.COOKIE_SECURE = _parse_bool(
            os.getenv("COOKIE_SECURE"),
            default=self.WORKOS_REDIRECT_URI.lower().startswith("https://"),
        )
        raw_gemini_models = os.getenv("GEMINI_VISION_MODELS", "")
        parsed_gemini_models = [m.strip() for m in raw_gemini_models.split(",") if m.strip()]
        self.GEMINI_VISION_MODELS = parsed_gemini_models or [
            "gemini-3.7-flash",
            "gemini-2.5-flash-lite",
            "gemini-3.6-flash",
        ]

    def init_dirs(self):
        """
        Ensures that the required storage directory structure exists.

        This method checks for the existence of 'uploads' and 'local_db' directories
        within the 'storage' folder. If they do not exist, it creates them recursively.
        This prevents FileNotFoundError issues during runtime file operations.
        """
        os.makedirs(self.UPLOAD_DIR, exist_ok=True)
        os.makedirs(self.LOCAL_DB_DIR, exist_ok=True)

    def validate_secrets(self):
        """
        Guards against insecure default secrets being used at startup.

        Raises RuntimeError if JWT_SECRET_KEY is missing from .env, still set to
        the insecure placeholder value, or is shorter than 32 characters.
        This prevents the application from silently starting in an insecure state
        where any attacker who knows the default key could forge session tokens.

        Run this once during app startup (after init_dirs).
        """
        if self.JWT_SECRET_KEY == _INSECURE_JWT_DEFAULT:
            raise RuntimeError(
                "FATAL: JWT_SECRET_KEY is not set or is using the insecure default value.\n"
                "Generate a secure key with:  openssl rand -hex 32\n"
                "Then add it to your .env file:  JWT_SECRET_KEY=<generated_value>"
            )
        if len(self.JWT_SECRET_KEY) < 32:
            raise RuntimeError(
                "FATAL: JWT_SECRET_KEY is too short (minimum 32 characters required).\n"
                "Generate a secure key with:  openssl rand -hex 32"
            )
        if "*" in self.ALLOWED_ORIGINS:
            raise RuntimeError(
                "FATAL: ALLOWED_ORIGINS cannot contain '*' when allow_credentials=True.\n"
                "Configure explicit comma-separated origins in ALLOWED_ORIGINS."
            )


settings = Settings()
settings.init_dirs()
settings.validate_secrets()
