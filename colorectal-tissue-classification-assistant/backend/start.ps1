# Start the ColoVision FastAPI backend (Stage 6)
# Run from repo root: .\backend\start.ps1

$ErrorActionPreference = "Stop"

# Activate venv if present
if (Test-Path ".venv\Scripts\Activate.ps1") {
    Write-Host "Activating virtual environment..." -ForegroundColor Cyan
    & .venv\Scripts\Activate.ps1
}

# Install backend dependencies
Write-Host "Installing backend dependencies..." -ForegroundColor Cyan
pip install -r backend/requirements.txt

# Start the API
Write-Host "Starting ColoVision API at http://localhost:8000" -ForegroundColor Green
Write-Host "Open frontend/index.html in your browser" -ForegroundColor Green
& python -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000 --app-dir .