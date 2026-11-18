"""Shared configuration for all lab parts."""

from pathlib import Path
import os
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")


def _resolve_path(value: str, default: str) -> Path:
    path = Path(value or default).expanduser()
    if not path.is_absolute():
        path = ROOT_DIR / path
    return path.resolve()


WORKSPACE_DIR = _resolve_path(os.getenv("LAB_WORKSPACE_DIR", "./workspace"), "./workspace")
DOCS_DIR = _resolve_path(os.getenv("UNIVERSITY_DOCS_DIR", "./data"), "./data")
VECTOR_DB_DIR = _resolve_path(os.getenv("VECTOR_DB_DIR", "./storage/chroma"), "./storage/chroma")
MEMORY_DB_PATH = _resolve_path(os.getenv("MEMORY_DB_PATH", "./storage/memory.sqlite3"), "./storage/memory.sqlite3")
GOOGLE_CREDENTIALS_FILE = _resolve_path(os.getenv("GOOGLE_CREDENTIALS_FILE", "credentials.json"), "credentials.json")
GOOGLE_CALENDAR_TOKEN = _resolve_path(os.getenv("GOOGLE_CALENDAR_TOKEN", "token_calendar.json"), "token_calendar.json")
GOOGLE_WORKSPACE_TOKEN = _resolve_path(os.getenv("GOOGLE_WORKSPACE_TOKEN", "token_workspace.json"), "token_workspace.json")
GOOGLE_SHEET_ID = os.getenv("GOOGLE_SHEET_ID", "").strip()

for folder in (WORKSPACE_DIR, DOCS_DIR, MEMORY_DB_PATH.parent, VECTOR_DB_DIR.parent, ROOT_DIR / "output"):
    folder.mkdir(parents=True, exist_ok=True)
