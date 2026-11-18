"""Google Calendar and Workspace API helpers."""

from __future__ import annotations
import base64
from datetime import datetime
from email.mime.text import MIMEText
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

from src.config import (
    GOOGLE_CALENDAR_TOKEN,
    GOOGLE_CREDENTIALS_FILE,
    GOOGLE_SHEET_ID,
    GOOGLE_WORKSPACE_TOKEN,
)

CALENDAR_SCOPES = ["https://www.googleapis.com/auth/calendar.events"]
WORKSPACE_SCOPES = [
    "https://www.googleapis.com/auth/calendar.events",
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/documents",
    "https://www.googleapis.com/auth/gmail.send",
]


def _get_credentials(scopes: list[str], token_path: Path) -> Credentials:
    """Load, refresh or create OAuth credentials for the requested scopes."""
    if not GOOGLE_CREDENTIALS_FILE.exists():
        raise FileNotFoundError(
            f"OAuth file not found: {GOOGLE_CREDENTIALS_FILE}. See google/GOOGLE_SETUP.md."
        )
    credentials = None
    if token_path.exists():
        credentials = Credentials.from_authorized_user_file(str(token_path), scopes)
    if credentials and credentials.expired and credentials.refresh_token:
        credentials.refresh(Request())
    if not credentials or not credentials.valid:
        flow = InstalledAppFlow.from_client_secrets_file(str(GOOGLE_CREDENTIALS_FILE), scopes)
        credentials = flow.run_local_server(port=0)
    token_path.write_text(credentials.to_json(), encoding="utf-8")
    return credentials


def get_calendar_service():
    """Return an authenticated Google Calendar v3 service."""
    credentials = _get_credentials(CALENDAR_SCOPES, GOOGLE_CALENDAR_TOKEN)
    return build("calendar", "v3", credentials=credentials, cache_discovery=False)


def get_workspace_services() -> dict:
    """Return Calendar, Sheets, Docs and Gmail API services."""
    credentials = _get_credentials(WORKSPACE_SCOPES, GOOGLE_WORKSPACE_TOKEN)
    return {
        "calendar": build("calendar", "v3", credentials=credentials, cache_discovery=False),
        "sheets": build("sheets", "v4", credentials=credentials, cache_discovery=False),
        "docs": build("docs", "v1", credentials=credentials, cache_discovery=False),
        "gmail": build("gmail", "v1", credentials=credentials, cache_discovery=False),
    }


def list_calendar_events(time_min: str, time_max: str, service=None) -> str:
    """List events in an ISO-8601 time window."""
    service = service or get_calendar_service()
    result = service.events().list(
        calendarId="primary",
        timeMin=time_min,
        timeMax=time_max,
        singleEvents=True,
        orderBy="startTime",
        maxResults=50,
    ).execute()
    events = result.get("items", [])
    if not events:
        return "No calendar events were found in that time range."
    lines = []
    for event in events:
        start = event.get("start", {}).get("dateTime", event.get("start", {}).get("date", "Unknown time"))
        end = event.get("end", {}).get("dateTime", event.get("end", {}).get("date", ""))
        lines.append(f"{start} - {end} | {event.get('summary', '(No title)')} | {event.get('id', '')}")
    return "\n".join(lines)


def list_today_calendar_events(service=None) -> str:
    """List today's events using Sri Lanka local time."""
    from datetime import datetime, time, timedelta
    from zoneinfo import ZoneInfo
    zone = ZoneInfo("Asia/Colombo")
    today = datetime.now(zone).date()
    start = datetime.combine(today, time.min, tzinfo=zone)
    end = start + timedelta(days=1)
    return list_calendar_events(start.isoformat(), end.isoformat(), service=service)


def check_calendar_slot(start_iso: str, end_iso: str, service=None) -> str:
    """Check whether the primary calendar has an event overlapping a time slot."""
    events = list_calendar_events(start_iso, end_iso, service=service)
    if events.startswith("No calendar events"):
        return "The requested time appears free based on the primary calendar."
    return f"The requested time may conflict with these calendar events:\n{events}"


def create_calendar_event(summary: str, start_iso: str, end_iso: str, description: str = "", service=None) -> str:
    """Create a calendar event. Caller must obtain user approval first."""
    service = service or get_calendar_service()
    body = {
        "summary": summary,
        "description": description,
        "start": {"dateTime": start_iso, "timeZone": "Asia/Colombo"},
        "end": {"dateTime": end_iso, "timeZone": "Asia/Colombo"},
    }
    created = service.events().insert(calendarId="primary", body=body).execute()
    return f"Event created: {created.get('htmlLink', created.get('id', ''))}"


def read_student_records(range_name: str, spreadsheet_id: str | None = None) -> str:
    """Read a range from the configured Google Sheet."""
    sheet_id = spreadsheet_id or GOOGLE_SHEET_ID
    if not sheet_id:
        raise ValueError("Set GOOGLE_SHEET_ID in the .env file first.")
    service = get_workspace_services()["sheets"]
    result = service.spreadsheets().values().get(spreadsheetId=sheet_id, range=range_name).execute()
    values = result.get("values", [])
    if not values:
        return "No rows were found in the requested range."
    return "\n".join(" | ".join(str(value) for value in row) for row in values)


def update_student_records(range_name: str, values: list[list], spreadsheet_id: str | None = None) -> str:
    """Update a range in Google Sheets. Caller must obtain user approval first."""
    sheet_id = spreadsheet_id or GOOGLE_SHEET_ID
    if not sheet_id:
        raise ValueError("Set GOOGLE_SHEET_ID in the .env file first.")
    service = get_workspace_services()["sheets"]
    result = service.spreadsheets().values().update(
        spreadsheetId=sheet_id,
        range=range_name,
        valueInputOption="USER_ENTERED",
        body={"values": values},
    ).execute()
    return f"Updated {result.get('updatedCells', 0)} cells in range {range_name}."


def create_google_doc(title: str, content: str) -> str:
    """Create a Google Doc and insert text. Caller must obtain approval first."""
    service = get_workspace_services()["docs"]
    document = service.documents().create(body={"title": title}).execute()
    document_id = document["documentId"]
    service.documents().batchUpdate(
        documentId=document_id,
        body={"requests": [{"insertText": {"location": {"index": 1}, "text": content}}]},
    ).execute()
    return f"Google Doc created: https://docs.google.com/document/d/{document_id}/edit"


def send_gmail_notification(to: str, subject: str, body: str) -> str:
    """Send an email using Gmail. Caller must obtain approval first."""
    service = get_workspace_services()["gmail"]
    message = MIMEText(body, "plain", "utf-8")
    message["to"] = to
    message["subject"] = subject
    raw = base64.urlsafe_b64encode(message.as_bytes()).decode("utf-8")
    sent = service.users().messages().send(userId="me", body={"raw": raw}).execute()
    return f"Email sent. Gmail message ID: {sent.get('id', 'unknown')}"
