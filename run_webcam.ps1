# Lance la webcam emotions + soft skills + voix (utilise le Python du venv)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path "venv\Scripts\python.exe")) {
    Write-Host "Erreur: venv non trouve. Lancez d'abord: python -m venv venv" -ForegroundColor Red
    exit 1
}

& .\venv\Scripts\python.exe .\webcam_emotion.py
