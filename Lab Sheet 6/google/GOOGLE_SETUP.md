# Google Calendar and Workspace API Setup

This setup is required for Part D and the final University Assistant.

## A. Create a Google Cloud project

1. Open https://console.cloud.google.com/.
2. Create a project for this lab.
3. In **APIs & Services > Library**, enable:
   - Google Calendar API
   - Google Sheets API
   - Google Docs API
   - Gmail API
4. Open **Google Auth Platform** and configure the app name and support email.
5. If the consent screen is in Testing mode, add your own Google account as a test user.

## B. Create Desktop OAuth credentials

1. Open **Google Auth Platform > Clients**.
2. Choose **Create Client**.
3. Set Application Type to **Desktop app**.
4. Create the OAuth client and download the JSON file.
5. Rename the downloaded file to `credentials.json`.
6. Put it in the project root, next to `requirements.txt`.

Do not share this file. It identifies your OAuth application.

## C. Part D - Calendar only

Run `python -m src.part_d_google_calendar`. On first run, a browser window opens. Sign in to the Google account that owns the calendar and allow Calendar Events access. The token is saved as `token_calendar.json`.

If you change the requested Google scopes, delete `token_calendar.json` and authorize again.

## D. Final exercise - Calendar, Sheets, Docs and Gmail

1. Create a Google Sheet for dummy student records.
2. Copy its ID from the URL and set `GOOGLE_SHEET_ID` in `.env`.
3. Run `python -m src.part_f_university_assistant`.
4. When a Workspace tool is first used, the browser opens for authorization. Approve the requested Calendar, Sheets, Docs and Gmail permissions.
5. A separate `token_workspace.json` is saved locally.

The final assistant uses these permissions:

- Calendar Events: read and create events
- Sheets: read and update spreadsheet cells
- Docs: create documents
- Gmail: send email messages

## E. Safety

- Test with a dummy spreadsheet and your own test email address.
- The Python final assistant asks for typed `YES` confirmation before creating a calendar event, updating Sheets, creating a Doc or sending Gmail.
- Never upload `credentials.json`, `token_calendar.json`, `token_workspace.json` or real student data to a public repository.
