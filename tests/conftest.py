import os
import sys
from pathlib import Path

# Ensure repo root is on sys.path for `import backend...` regardless of pytest invocation cwd.
REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Provide deterministic test secrets before any backend module imports settings.
os.environ.setdefault("JWT_SECRET_KEY", "a" * 64)
os.environ.setdefault("ALLOWED_ORIGINS", "http://localhost:8000,https://app.example.com")
