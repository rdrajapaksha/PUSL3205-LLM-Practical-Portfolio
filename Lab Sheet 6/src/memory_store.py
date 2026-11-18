"""SQLite long-term memory for the AI agent."""

import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from src.config import MEMORY_DB_PATH


@contextmanager
def _database():
    """Open and safely close the local SQLite database."""
    connection = sqlite3.connect(MEMORY_DB_PATH)
    connection.execute(
        """CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        )"""
    )
    try:
        yield connection
        connection.commit()
    finally:
        connection.close()


def save_memory(content: str, category: str = "general") -> str:
    """Save one memory in the local SQLite database."""
    clean = content.strip()
    if not clean:
        return "No memory was saved because the content was empty."
    with _database() as connection:
        connection.execute("DELETE FROM memories WHERE category = ?", (category.strip() or "general",))
        connection.execute(
            "INSERT INTO memories(category, content, created_at) VALUES (?, ?, ?)",
            (category.strip() or "general", clean, datetime.now(timezone.utc).isoformat()),
        )
    return f"Saved memory: {clean}"


def search_memories(query: str, limit: int = 5) -> str:
    """Search local memories using simple keyword matching."""
    stopwords = {"what", "is", "my", "the", "a", "an", "do", "i", "you", "me", "about", "tell", "please", "can", "could", "was", "are", "did", "to", "of"}
    terms = [
        term.lower()
        for term in re.findall(r"[a-zA-Z0-9_@.-]+", query)
        if len(term) > 1 and term.lower() not in stopwords
    ]
    if not terms:
        return "Please provide a keyword to search memory."
    clauses = " OR ".join("lower(content) LIKE ? OR lower(category) LIKE ?" for _ in terms)
    parameters = []
    for term in terms:
        pattern = f"%{term}%"
        parameters.extend([pattern, pattern])
    with _database() as connection:
        rows = connection.execute(
            f"SELECT category, content, created_at FROM memories WHERE {clauses} ORDER BY id DESC LIMIT ?",
            (*parameters, max(1, min(limit, 10))),
        ).fetchall()
    if not rows:
        return "No matching memories were found."
    return "\n".join(f"[{category}] {content} (saved: {created_at})" for category, content, created_at in rows)


def remember_explicit_facts(text: str) -> list[str]:
    """Save a few clearly stated facts such as 'My name is Alex'."""
    patterns = [
        (r"\bmy name is\s+([A-Za-z][A-Za-z .'-]{0,60})", "name", "Name: {}"),
        (r"\bi study\s+([A-Za-z0-9 &'()-]{2,80})", "study", "Studies: {}"),
        (r"\bmy course is\s+([A-Za-z0-9 &'()-]{2,80})", "course", "Course: {}"),
        (r"\bmy university is\s+([A-Za-z0-9 &'()-]{2,80})", "university", "University: {}"),
    ]
    saved = []
    for pattern, category, template in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            value = match.group(1).strip().rstrip(".,!? ")
            if value:
                saved.append(save_memory(template.format(value), category))
    return saved
