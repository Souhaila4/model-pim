# Script de démarrage automatique (d'après QUICKSTART.md)
# Usage: .\run.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "=== 1. Environnement virtuel ===" -ForegroundColor Cyan
if (-not (Test-Path "venv")) {
    python -m venv venv
    Write-Host "venv cree." -ForegroundColor Green
} else {
    Write-Host "venv existe deja." -ForegroundColor Green
}

& .\venv\Scripts\Activate.ps1

Write-Host "`n=== 2. Installation des dependances ===" -ForegroundColor Cyan
pip install -r requirements.txt

Write-Host "`n=== 3. Validation rapide ===" -ForegroundColor Cyan
python src/data_preparation/validate_data.py --quick

Write-Host "`n=== 4. Demarrage de l'API du modele ===" -ForegroundColor Cyan
Write-Host ""
Write-Host "   API Emotions (predictions):  http://localhost:8001" -ForegroundColor Yellow
Write-Host "   Documentation interactive:  http://localhost:8001/docs" -ForegroundColor Yellow
Write-Host ""
Write-Host "   Arreter le serveur: Ctrl+C" -ForegroundColor Gray
Write-Host ""

python api_emotion.py
