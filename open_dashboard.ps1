# Ouvre le dashboard "Analyse des Soft Skills" (upload video pour tester le modele)
# Usage: .\open_dashboard.ps1

$url = "http://localhost:5001"

# Verifier si l'app Soft Skills repond (port 5001)
try {
    $r = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 2
    if ($r.StatusCode -eq 200) {
        Write-Host "Dashboard Soft Skills OK. Ouverture..." -ForegroundColor Green
        Start-Process $url
        exit 0
    }
} catch {
    Write-Host "Le dashboard Soft Skills ne repond pas (port 5001)." -ForegroundColor Yellow
    Write-Host ""
    Write-Host "Lancez d'abord l'app dans un terminal:" -ForegroundColor Yellow
    Write-Host "  cd $PSScriptRoot" -ForegroundColor Gray
    Write-Host "  .\venv\Scripts\Activate.ps1" -ForegroundColor Gray
    Write-Host "  python api_soft_skills.py" -ForegroundColor Gray
    Write-Host ""
    Write-Host "Puis relancez: .\open_dashboard.ps1" -ForegroundColor Yellow
    Write-Host "Ou ouvrez manuellement: $url" -ForegroundColor Gray
    Start-Process $url
    exit 1
}
