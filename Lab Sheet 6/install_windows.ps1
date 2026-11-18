# Create a virtual environment and install the lab dependencies.
$ErrorActionPreference = "Stop"

if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
    throw "Python launcher 'py' was not found. Install Python 3.11 or newer first."
}

if (-not (Test-Path ".venv")) {
    py -3 -m venv .venv
}

& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example. Edit it if you need a different workspace folder."
}

New-Item -ItemType Directory -Force -Path "workspace", "storage", "output" | Out-Null
Write-Host "Installation completed. Activate with: .\.venv\Scripts\Activate.ps1"
