param(
    [ValidateSet("dev", "prod")]
    [string]$Mode = "dev",
    [int]$ApiPort = 8000,
    [int]$UiPort = 3000
)

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Python = Join-Path $Root "venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    $Python = (Get-Command python -ErrorAction Stop).Source
}

Write-Host "Starting MathAgent Studio ($Mode) via $Python ..." -ForegroundColor Cyan
& $Python (Join-Path $Root "start.py") --mode $Mode --api-port $ApiPort --ui-port $UiPort
