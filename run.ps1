# Start the tutor on Windows:  .\run.ps1   then open http://127.0.0.1:8000
Set-Location $PSScriptRoot
if (-not (Test-Path .venv)) { Write-Host "Run .\setup.ps1 first."; exit 1 }
Write-Host "AI Tutor on http://127.0.0.1:8000  (Ctrl+C to stop)"
& .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
