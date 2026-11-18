# Start n8n locally with Docker, following Lab Sheet 6.
$ErrorActionPreference = "Stop"
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    throw "Docker was not found. Install and start Docker Desktop first."
}
$existing = docker ps -a --filter "name=^n8n$" --format "{{.Names}}"
if ($existing -eq "n8n") {
    docker start n8n | Out-Null
} else {
    docker volume create n8n_data | Out-Null
    docker run -d --name n8n --restart unless-stopped -p 5678:5678 `
      -e GENERIC_TIMEZONE=Asia/Colombo `
      -e TZ=Asia/Colombo `
      -e N8N_ENFORCE_SETTINGS_FILE_PERMISSIONS=true `
      -v n8n_data:/home/node/.n8n `
      docker.n8n.io/n8nio/n8n
}
Write-Host "n8n is running. Open http://localhost:5678/"
