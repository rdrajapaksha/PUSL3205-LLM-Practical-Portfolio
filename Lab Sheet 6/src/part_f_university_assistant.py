"""Final Exercise - Intelligent University Assistant with local Ollama and Google APIs."""

import json
from datetime import datetime
from zoneinfo import ZoneInfo

from langchain_core.tools import tool

from src.agent_core import run_chat
from src.config import GOOGLE_SHEET_ID
from src.google_services import (
    check_calendar_slot as check_slot,
    create_calendar_event as create_event,
    create_google_doc as create_doc,
    list_calendar_events as list_events,
    read_student_records as read_records,
    send_gmail_notification as send_email,
    update_student_records as update_records,
)
from src.memory_store import remember_explicit_facts, search_memories
from src.rag_store import get_vector_store, search_university_documents
from src.safe_calculator import calculate


@tool
def calculator(expression: str) -> str:
    """Calculate a basic arithmetic expression."""
    return calculate(expression)


@tool
def memory_search(query: str) -> str:
    """Search user details remembered from earlier conversations."""
    return search_memories(query)


@tool
def university_rag_search(query: str) -> str:
    """Search official university handbook files in the local knowledge base."""
    return search_university_documents(query)


@tool
def get_current_date_time() -> str:
    """Return the current date and time in the Asia/Colombo timezone."""
    return datetime.now(ZoneInfo("Asia/Colombo")).strftime("%Y-%m-%d %H:%M:%S %Z")


@tool
def get_calendar_events(time_min: str, time_max: str) -> str:
    """List Google Calendar events between two ISO-8601 date/time values."""
    return list_events(time_min, time_max)


@tool
def check_calendar_availability(start_iso: str, end_iso: str) -> str:
    """Check whether a proposed time slot conflicts with calendar events."""
    return check_slot(start_iso, end_iso)


@tool
def create_calendar_event(summary: str, start_iso: str, end_iso: str, description: str = "") -> str:
    """Create a Google Calendar event after the user approves it."""
    return create_event(summary, start_iso, end_iso, description)


@tool
def read_student_records(range_name: str) -> str:
    """Read student data from the Google Sheet configured in .env."""
    return read_records(range_name)


@tool
def update_student_records(range_name: str, values_json: str) -> str:
    """Update a Google Sheets range using a JSON array of rows."""
    values = json.loads(values_json)
    if not isinstance(values, list) or not all(isinstance(row, list) for row in values):
        raise ValueError("values_json must be a JSON array containing rows, for example [[\"A\", \"B\"]].")
    return update_records(range_name, values)


@tool
def create_google_document(title: str, content: str) -> str:
    """Create a Google Doc containing the supplied text."""
    return create_doc(title, content)


@tool
def send_gmail_notification(to: str, subject: str, body: str) -> str:
    """Send a Gmail notification to the specified email address."""
    return send_email(to, subject, body)


TOOLS = [
    calculator,
    memory_search,
    university_rag_search,
    get_current_date_time,
    get_calendar_events,
    check_calendar_availability,
    create_calendar_event,
    read_student_records,
    update_student_records,
    create_google_document,
    send_gmail_notification,
]

SYSTEM_PROMPT = """You are an Intelligent University Assistant.
Use university_rag_search for university rules and academic facts. Use memory_search only for
facts the user previously shared. Use get_current_date_time for relative dates such as today or tomorrow, then use calendar tools for schedules. Use Google Sheets tools
only when the user asks about student records. Use Google Docs and Gmail only when requested.
Never invent student information or university policy. Ask for missing details.
Do not create, update, or send anything unless the user has approved the action in the terminal."""


_SIDE_EFFECT_TOOLS = {
    "create_calendar_event",
    "update_student_records",
    "create_google_document",
    "send_gmail_notification",
}


def approve_action(tool_name: str, args: dict) -> bool:
    """Require explicit terminal approval before external write actions."""
    if tool_name not in _SIDE_EFFECT_TOOLS:
        return True
    print("\nAPPROVAL REQUIRED")
    print(f"Tool: {tool_name}")
    print(json.dumps(args, ensure_ascii=False, indent=2))
    return input("Proceed? Type YES: ").strip() == "YES"


def main():
    print("\nIntelligent University Assistant")
    print("RAG files:", "data/")
    print("Google Sheet ID configured:", "Yes" if GOOGLE_SHEET_ID else "No - set GOOGLE_SHEET_ID in .env")
    try:
        store = get_vector_store()
        print("University RAG is ready. Source documents are indexed locally.")
    except Exception as exc:
        print(f"RAG is not ready yet: {exc}")
        print("Add your official handbook PDF/TXT/MD files to data/ and retry.")
        return

    print("Google API credentials are required only when a Google tool is used.")
    print("Type 'exit' to stop.\n")
    history = []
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
        for memory in remember_explicit_facts(text):
            print(f"[MEMORY] {memory}")
        try:
            from src.agent_core import run_agent_turn
            answer, history = run_agent_turn(
                text,
                TOOLS,
                SYSTEM_PROMPT,
                history=history,
                approval_handler=approve_action,
            )
            print(f"\nAssistant: {answer}\n")
        except Exception as exc:
            print(f"Assistant error: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    main()
