"""Part D - Test Google Calendar event retrieval and event creation."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from src.google_services import list_today_calendar_events, create_calendar_event


def main():
    print("\nGoogle Calendar Test")
    print("1. Show today's events")
    print("2. Create a calendar event")
    choice = input("Choose 1 or 2: ").strip()

    if choice == "1":
        print("\nToday's events:\n")
        print(list_today_calendar_events())
        return

    if choice == "2":
        title = input("Event title: ").strip()
        start_text = input("Start (YYYY-MM-DD HH:MM): ").strip()
        end_text = input("End   (YYYY-MM-DD HH:MM): ").strip()
        description = input("Description (optional): ").strip()
        zone = ZoneInfo("Asia/Colombo")
        start = datetime.strptime(start_text, "%Y-%m-%d %H:%M").replace(tzinfo=zone)
        end = datetime.strptime(end_text, "%Y-%m-%d %H:%M").replace(tzinfo=zone)
        if end <= start:
            raise ValueError("End time must be after start time.")
        print(f"\nTitle: {title}\nStart: {start.isoformat()}\nEnd: {end.isoformat()}")
        if input("Create this event? Type YES: ").strip() != "YES":
            print("Cancelled. No event was created.")
            return
        print(create_calendar_event(title, start.isoformat(), end.isoformat(), description))
        return

    print("Please choose 1 or 2.")


if __name__ == "__main__":
    main()
