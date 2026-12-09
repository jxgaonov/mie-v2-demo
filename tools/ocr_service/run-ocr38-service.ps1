# 开机自启入口：后台启动 uvicorn，日志写入 logs\
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$env:OCR_HOST = '0.0.0.0'
$env:OCR_PORT = '8219'
$env:OCR_DEVICE = 'gpu'
$env:OCR_ENABLE_MKLDNN = '0'
$env:OCR_ENGINE = 'paddle_static'
if (-not $env:OCR_WARMUP_DIR) {
  $env:OCR_WARMUP_DIR = Join-Path $Root 'warmup'
}

$Py = Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path $Py)) {
    throw "Missing venv: $Py — run install-server-ocr38.ps1 first."
}

$logDir = Join-Path $Root 'logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logFile = Join-Path $logDir ('ocr38-{0:yyyyMMdd}.log' -f (Get-Date))

Start-Process -FilePath $Py -ArgumentList @(
    '-m', 'uvicorn', 'ocr_service:app',
    '--host', '0.0.0.0', '--port', '8219', '--workers', '1',
    '--app-dir', $Root
) -WorkingDirectory $Root -WindowStyle Hidden `
    -RedirectStandardOutput $logFile -RedirectStandardError $logFile