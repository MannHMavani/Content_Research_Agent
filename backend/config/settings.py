import os
import logging
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# Insecure default sentinel — deliberately recognisable so the startup guard
# below catches it immediately if JWT_SECRET_KEY was not set in .env.
_INSECURE_JWT_DEFAULT = "change_me_to_a_secure_random_string_in_production"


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
    """
    PROJECT_NAME: str = "Content Research Agent"
    VERSION: str = "1.0.0"

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    STORAGE_DIR = os.path.join(BASE_DIR, "storage")
    UPLOAD_DIR = os.path.join(STORAGE_DIR, "uploads")
    LOCAL_DB_DIR = os.path.join(STORAGE_DIR, "local_db")

    LLM_MODEL: str = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
    RETRIEVAL_STRATEGY: str = "vectorless"
    POSTGRES_URL: str = os.getenv("DB_URL", "postgresql+asyncpg://localhost:5432/content_agent")

    WORKOS_CLIENT_ID: str = os.getenv("WORKOS_CLIENT_ID", "")
    WORKOS_API_KEY: str = os.getenv("WORKOS_API_KEY", "")
    WORKOS_REDIRECT_URI: str = os.getenv("WORKOS_REDIRECT_URI", "http://localhost:8000/auth/callback")

    # Read from environment only — no insecure default is accepted at runtime.
    JWT_SECRET_KEY: str = os.getenv("JWT_SECRET_KEY", _INSECURE_JWT_DEFAULT)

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


settings = Settings()
settings.init_dirs()
settings.validate_secrets()
