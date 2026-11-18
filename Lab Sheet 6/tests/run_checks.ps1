# Run syntax and basic calculator checks.
$ErrorActionPreference = "Stop"
if (-not (Test-Path ".venv\Scripts\python.exe")) { throw "Run .\install_windows.ps1 first." }
& .\.venv\Scripts\python.exe -m compileall -q src tests
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
