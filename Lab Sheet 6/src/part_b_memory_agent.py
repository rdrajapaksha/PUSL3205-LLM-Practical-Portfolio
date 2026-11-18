"""Part B - Give the AI agent long-term memory with SQLite."""

from langchain_core.tools import tool
from src.agent_core import run_chat
from src.memory_store import remember_explicit_facts, search_memories
from src.safe_calculator import calculate


@tool
def calculator(expression: str) -> str:
    """Calculate a basic arithmetic expression."""
    return calculate(expression)


@tool
def memory_search(query: str) -> str:
    """Search information previously saved about the user."""
    return search_memories(query)


SYSTEM_PROMPT = """You are a friendly student assistant with long-term memory.
Use memory_search when the user asks about something they told you earlier.
Use calculator for arithmetic. If memory search returns no match, say that you do not know.
Do not invent personal information."""


def run_agent_turn_local(text, history):
    """Run one turn with the calculator and memory tools."""
    from src.agent_core import run_agent_turn
    return run_agent_turn(text, [calculator, memory_search], SYSTEM_PROMPT, history=history)


if __name__ == "__main__":
    print("SQLite memory is stored locally in storage/memory.sqlite3.")
    history = []
    print("Type 'exit' to stop.\n")
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSession ended.")
            break
        if text.lower() in {"exit", "quit", "q"}:
            break
        if not text:
            continue
        saved = remember_explicit_facts(text)
        for item in saved:
            print(f"[MEMORY] {item}")
        try:
            answer, history = run_agent_turn_local(text, history)
            print(f"\nAgent: {answer}\n")
        except Exception as exc:
            print(f"Agent error: {type(exc).__name__}: {exc}\n")

