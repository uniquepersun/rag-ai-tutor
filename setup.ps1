# One-time setup for Windows PowerShell:  .\setup.ps1
# (If scripts are blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = if ($env:PYTHON) { $env:PYTHON } else { "py" }
& $py -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)"
if ($LASTEXITCODE -ne 0) { Write-Host "Python 3.11+ needed. Install it from python.org"; exit 1 }
if (-not (Test-Path .venv)) { & $py -m venv .venv }
& .\.venv\Scripts\python.exe -m pip install --upgrade pip -q
Write-Host "==> Installing Python packages"
& .\.venv\Scripts\pip.exe install -r requirements.txt -q
if (-not (Test-Path .env)) { Copy-Item .env.example .env; Write-Host "Created .env: paste your GEMINI_API_KEY and NVIDIA_API_KEY into it." }
Write-Host "==> Checking everything"
& .\.venv\Scripts\python.exe -m scripts.doctor
