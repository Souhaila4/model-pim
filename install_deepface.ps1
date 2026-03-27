# Installation DeepFace + TensorFlow avec timeout long (connexion lente / reprise)
# Usage: .\install_deepface.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# Timeout en secondes (30 min pour le gros fichier TensorFlow)
$timeout = 1800

Write-Host "Installation avec timeout de $timeout secondes (30 min)..." -ForegroundColor Cyan
Write-Host "Si la connexion coupe, relancez simplement: .\install_deepface.ps1" -ForegroundColor Yellow
Write-Host ""

& .\venv\Scripts\pip.exe install --default-timeout=$timeout deepface "tensorflow>=2.15.0"

if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "Installation terminee." -ForegroundColor Green
} else {
    Write-Host ""
    Write-Host "Echec. Relancez: .\install_deepface.ps1" -ForegroundColor Yellow
    exit 1
}
