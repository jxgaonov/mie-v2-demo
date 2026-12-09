#requires -Version 5.1
<#
.SYNOPSIS
  Windows 服务器一键安装 PaddleOCR 3.8 HTTP（与 2.8.1 / 8199 并存，默认端口 8219）

.EXAMPLE
  cd D:\soft\paddleocr3.8.0
  powershell -ExecutionPolicy Bypass -File .\install-server-ocr38.ps1 -RegisterAutoStart

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\install-server-ocr38.ps1 -Device cpu
#>
[CmdletBinding()]
param(
    [string]$PythonExe = 'C:\Users\PC\AppData\Local\Programs\Python\Python311\python.exe',
    [ValidateSet('cpu', 'gpu')]
    [string]$Device = 'gpu',
    [ValidateSet('cu118', 'cu126')]
    [string]$CudaVariant = 'cu126',
    [int]$Port = 8219,
    [string]$ListenHost = '0.0.0.0',
    [switch]$RegisterAutoStart,
    [switch]$AddFirewallRule
)

$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
Set-Location $Root

function Write-Step($msg) { Write-Host "[install] $msg" -ForegroundColor Cyan }

if (-not (Test-Path $PythonExe)) {
    throw "Python not found: $PythonExe — set -PythonExe to your python.exe"
}

Write-Step "Root: $Root"
Write-Step "Python: $PythonExe"
Write-Step "Device: $Device ($CudaVariant)  Listen: ${ListenHost}:$Port"

if (-not (Test-Path "$Root\.venv")) {
    Write-Step "Creating .venv ..."
    & $PythonExe -m venv "$Root\.venv"
}

$VenvPy = Join-Path $Root '.venv\Scripts\python.exe'
$Pip = Join-Path $Root '.venv\Scripts\pip.exe'

& $VenvPy -m pip install --upgrade pip wheel setuptools

$indexCpu = 'https://www.paddlepaddle.org.cn/packages/stable/cpu/'
$indexGpuBase = 'https://www.paddlepaddle.org.cn/packages/stable'

if ($Device -eq 'cpu') {
    Write-Step 'Installing paddlepaddle==3.2.0 (CPU) ...'
    & $Pip install 'paddlepaddle==3.2.0' -i $indexCpu
} else {
    $gpuIndex = "$indexGpuBase/$CudaVariant/"
    Write-Step "Installing paddlepaddle-gpu==3.2.0 from $gpuIndex ..."
    & $Pip install 'paddlepaddle-gpu==3.2.0' -i $gpuIndex
    if ($LASTEXITCODE -ne 0 -and $CudaVariant -eq 'cu126') {
        Write-Warning 'cu126 failed, retry cu118 ...'
        & $Pip install 'paddlepaddle-gpu==3.2.0' -i "$indexGpuBase/cu118/"
    }
    if ($LASTEXITCODE -ne 0) {
        throw "paddlepaddle-gpu install failed; try -Device cpu"
    }
}

Write-Step 'Installing paddleocr==3.8.0 and service deps ...'
& $Pip install 'paddleocr==3.8.0' -r (Join-Path $Root 'requirements-service.txt')
& $Pip check

$freeze = Join-Path $Root 'ocr-server-freeze.txt'
& $Pip freeze | Set-Content -Encoding utf8 $freeze

Write-Step 'Verify imports ...'
& $VenvPy -c @"
import paddle, paddleocr
print('PaddleOCR', paddleocr.__version__, 'PaddlePaddle', paddle.__version__, 'CUDA build', paddle.is_compiled_with_cuda())
"@

# 写入本地配置供人工查看
@"
# Generated $(Get-Date -Format o)
OCR_HOST=$ListenHost
OCR_PORT=$Port
OCR_DEVICE=$Device
OCR_ENABLE_MKLDNN=$([int]($Device -eq 'cpu'))
OCR_PYTHON=$VenvPy
"@ | Set-Content -Encoding utf8 (Join-Path $Root 'server-ocr38.env.txt')

if ($AddFirewallRule) {
    Write-Step "Adding firewall rule TCP $Port ..."
    $ruleName = "MIE-PaddleOCR-38-TCP-$Port"
    $existing = Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue
    if (-not $existing) {
        New-NetFirewallRule -DisplayName $ruleName -Direction Inbound -Protocol TCP -LocalPort $Port -Action Allow | Out-Null
    }
}

if ($RegisterAutoStart) {
    Write-Step 'Registering scheduled task (At startup) ...'
    $regScript = Join-Path $Root 'register-windows-autostart.ps1'
    if (-not (Test-Path $regScript)) { throw "Missing $regScript" }
    & powershell -ExecutionPolicy Bypass -File $regScript -Root $Root -Port $Port
}

Write-Host @"

================================================================================
Install OK — separate from PaddleOCR 2.8.1 on port 8199

Manual start (console):
  .\start-ocr-server.cmd

Health:
  Invoke-RestMethod http://127.0.0.1:$Port/health | ConvertTo-Json -Depth 5

MIE:
  MIE_OCR_BASE_URL=http://<this-server-ip>:$Port
  MIE_OCR_SIGNATURE=paddleocr-3.8.0-v6-small-cpu-r1

Logs (if autostart):
  $Root\logs\

If GPU import fails, re-run with: -Device cpu
================================================================================
"@ -ForegroundColor Green