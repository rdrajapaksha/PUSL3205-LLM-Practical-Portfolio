# Run part_d_google_calendar from the project root.
$ErrorActionPreference = "Stop"
if (-not (Test-Path ".venv\Scripts\python.exe")) { throw "Run .\install_windows.ps1 first." }
& .\.venv\Scripts\python.exe -m src.part_d_google_calendar
