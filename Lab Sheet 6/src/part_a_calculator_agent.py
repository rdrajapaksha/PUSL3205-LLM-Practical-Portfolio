"""Part A - Build a calculator agent with Ollama and LangChain."""

from langchain_core.tools import tool
from src.agent_core import run_chat
from src.safe_calculator import calculate
from src.desktop_tools import open_windows_calculator


@tool
def calculator(expression: str) -> str:
    """Calculate a basic arithmetic expression such as 25 * 4."""
    result = calculate(expression)
    if result.startswith("Error:"):
        return result
    desktop_status = open_windows_calculator(expression)
    return f"Calculated result: {result}. {desktop_status}"


SYSTEM_PROMPT = """You are a helpful calculator AI agent.
Use the calculator tool for arithmetic instead of guessing.
Explain the result briefly. Do not execute operating-system commands."""


if __name__ == "__main__":
    run_chat([calculator], SYSTEM_PROMPT)
