"""Part C - Combine calculator, SQLite memory and university RAG search."""

from langchain_core.tools import tool
from src.agent_core import run_chat
from src.memory_store import search_memories
from src.rag_store import get_vector_store, search_university_documents
from src.safe_calculator import calculate


@tool
def calculator(expression: str) -> str:
    """Calculate a basic arithmetic expression."""
    return calculate(expression)


@tool
def memory_search(query: str) -> str:
    """Search previously saved user information."""
    return search_memories(query)


@tool
def rag_search(query: str) -> str:
    """Search the university handbook and knowledge base for relevant information."""
    return search_university_documents(query)


SYSTEM_PROMPT = """You are a university information assistant.
Use rag_search for university rules, modules, degree information and handbook questions.
Use memory_search for facts the user previously shared.
Use calculator for arithmetic. Base university answers on retrieved passages only.
Mention the source file and page when they are available. Never invent handbook content."""


if __name__ == "__main__":
    print("Preparing the local university knowledge base...")
    try:
        store = get_vector_store()
        print("RAG index ready. Source documents are indexed locally.")
    except Exception as exc:
        raise SystemExit(
            f"RAG setup failed: {exc}\nAdd your handbook to data/ and run 'ollama pull {__import__('src.config', fromlist=['OLLAMA_EMBEDDING_MODEL']).OLLAMA_EMBEDDING_MODEL}'."
        )
    run_chat([calculator, memory_search, rag_search], SYSTEM_PROMPT)
