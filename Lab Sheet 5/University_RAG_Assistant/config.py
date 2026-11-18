"""Project settings for the University RAG Assistant."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load optional settings from the .env file.
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

PDF_DIR = BASE_DIR / "data" / "pdfs"
VECTOR_DB_DIR = BASE_DIR / "chroma_db"
RESULTS_FILE = BASE_DIR / "Results.txt"

# Ollama model names from the lab sheet.
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "qwen3-embedding:0.6b")

# RAG settings.
COLLECTION_NAME = "university_documents"
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
TOP_K = int(os.getenv("TOP_K", "4"))

# Make sure the main folders exist.
PDF_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
