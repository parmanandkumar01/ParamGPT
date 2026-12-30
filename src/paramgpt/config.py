"""Central configuration, paths, and constants for ParamGPT."""

import logging
import os
from pathlib import Path

import certifi
from dotenv import load_dotenv

# ======================== Project Root & Env Loading ========================

# File location: ParamGPT/src/paramgpt/config.py
# .parent       -> ParamGPT/src/paramgpt
# .parent.parent -> ParamGPT/src
# .parent.parent.parent -> ParamGPT (project root)
BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent

# Path to local secret environment file
ENV_FILE: Path = BASE_DIR / ".env"

# override=False means existing system/test env vars are NOT overwritten
load_dotenv(dotenv_path=ENV_FILE, override=False)


# ======================== Storage Paths ========================

DATA_DIR: Path = BASE_DIR / "data"
UPLOADS_DIR: Path = BASE_DIR / "uploads"
CHROMA_DIR: Path = BASE_DIR / "chroma_db"

# UI conversation history DB (SQLAlchemy)
CHAT_DB_PATH: Path = DATA_DIR / "chatbot_memory.db"

# LangGraph agent checkpoint DB (SqliteSaver)
CHECKPOINT_DB_PATH: Path = DATA_DIR / "langgraph_checkpoints.sqlite"

# SQLAlchemy SQLite URL (on Linux this produces 4 slashes: sqlite:////home/...)
DATABASE_URL: str = f"sqlite:///{CHAT_DB_PATH.as_posix()}"


# ======================== App & UI Settings ========================

APP_NAME: str = "ParamGPT"
APP_ICON: str = "🤖"
MAX_UPLOAD_SIZE_MB: int = 20


# ======================== Model Settings ========================

# Tuple preserves dropdown order and prevents accidental mutation
ALLOWED_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.5-flash-lite",
)

# Read model from .env, fallback to default if blank or missing
RAW_GEMINI_MODEL: str = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite",
).strip()

DEFAULT_MODEL: str = RAW_GEMINI_MODEL or "gemini-3.5-flash-lite"

# Gemini embedding model used in Phase 7 RAG pipeline
EMBEDDING_MODEL: str = "gemini-embedding-001"


# ======================== API Keys (Never Print/Log) ========================

GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "").strip()
TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "").strip()


# ======================== RAG & Upload Settings ========================

ALLOWED_UPLOAD_EXTENSIONS: tuple[str, ...] = (
    ".pdf",
    ".docx",
    ".txt",
    ".md",
    ".py",
    ".csv",
)

CHUNK_SIZE: int = 900
CHUNK_OVERLAP: int = 150
RAG_TOP_K: int = 4


# ======================== Helper Functions ========================


def ensure_directories(
    data_dir: Path = DATA_DIR,
    uploads_dir: Path = UPLOADS_DIR,
    chroma_dir: Path = CHROMA_DIR,
) -> None:
    """Create required runtime directories if they do not exist."""
    for folder in (data_dir, uploads_dir, chroma_dir):
        folder.mkdir(
            parents=True,
            exist_ok=True,
        )


def configure_ssl() -> str:
    """Set SSL certificate env variables using certifi's CA bundle."""
    ca_bundle = certifi.where()
    os.environ["SSL_CERT_FILE"] = ca_bundle
    os.environ["REQUESTS_CA_BUNDLE"] = ca_bundle
    return ca_bundle


def setup_logging(level: int = logging.INFO) -> None:
    """Configure simple application logging instead of print() debugging."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
