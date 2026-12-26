"""Settings from environment variables. Defaults run with no external services."""
import os
from pathlib import Path

from computer_vision.common import ROOT

VAR = Path(os.getenv("WV_DATA_DIR", ROOT / "var"))
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{VAR / 'wafervision.db'}")
STORAGE = os.getenv("WV_STORAGE", "local")  # local | minio
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "localhost:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "")
MINIO_BUCKET = os.getenv("MINIO_BUCKET", "wafervision")
MINIO_SECURE = os.getenv("MINIO_SECURE", "false").lower() == "true"
QUEUE = os.getenv("WV_QUEUE", "thread")  # thread | celery
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
LLM_BASE_URL = os.getenv("WV_LLM_BASE_URL", "")  # optional OpenAI-compatible server
LLM_MODEL = os.getenv("WV_LLM_MODEL", "")
LLM_API_KEY = os.getenv("WV_LLM_API_KEY", "")
