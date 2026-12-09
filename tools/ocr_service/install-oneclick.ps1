# 一键安装（由 一键安装-服务器OCR38.cmd 调用）
$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot

$PythonExe = 'C:\Users\PC\AppData\Local\Programs\Python\Python311\python.exe'
$Port = 8219
$UseGpu = $true
$TaskName = 'MIE-PaddleOCR-38'

Set-Location $Root

if (-not (Test-Path (Join-Path $Root 'ocr_service.py'))) {
    throw "ocr_service.py not found in $Root"
}
if (-not (Test-Path $PythonExe)) {
    throw "Python not found: $PythonExe — edit install-oneclick.ps1"
}

Write-Host "[1/5] venv ..."
if (-not (Test-Path "$Root\.venv")) {
    & $PythonExe -m venv "$Root\.venv"
}
$V = Join-Path $Root '.venv\Scripts\python.exe'
$Pip = Join-Path $Root '.venv\Scripts\pip.exe'

Write-Host "[2/5] PaddlePaddle 3.2.0 ..."
& $V -m pip install -q --upgrade pip wheel setuptools
if ($UseGpu) {
    & $Pip install paddlepaddle-gpu==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
    if ($LASTEXITCODE -ne 0) {
        Write-Host 'cu126 failed, retry cu118 ...'
        & $Pip install paddlepaddle-gpu==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu118/
    }
} else {
    & $Pip install paddlepaddle==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
}
if ($LASTEXITCODE -ne 0) { throw 'Paddle install failed; set $UseGpu = $false in install-oneclick.ps1' }

Write-Host "[3/5] PaddleOCR 3.8 + deps ..."
& $Pip install paddleocr==3.8.0 -r (Join-Path $Root 'requirements-service.txt')
& $Pip check
& $Pip freeze | Set-Content -Encoding utf8 (Join-Path $Root 'ocr-server-freeze.txt')
& $V -c "import paddle,paddleocr; print('versions', paddleocr.__version__, paddle.__version__, 'cuda', paddle.is_compiled_with_cuda())"

Write-Host "[4/5] run-ocr38-service.ps1 ..."
$runner = Join-Path $Root 'run-ocr38-service.ps1'
$device = if ($UseGpu) { 'gpu' } else { 'cpu' }
@'
$ErrorActionPreference = 'Stop'
$Root = '{ROOT}'
$env:OCR_HOST = '0.0.0.0'
$env:OCR_PORT = '{PORT}'
$env:OCR_DEVICE = '{DEVICE}'
$env:OCR_ENABLE_MKLDNN = '0'
$env:OCR_ENGINE = 'paddle_static'
$Py = Join-Path $Root '.venv\Scripts\python.exe'
$logDir = Join-Path $Root 'logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir ('ocr38-{0:yyyyMMdd}.log' -f (Get-Date))
Start-Process -FilePath $Py -ArgumentList @(
    '-m','uvicorn','ocr_service:app','--host','0.0.0.0','--port','{PORT}','--workers','1','--app-dir',$Root
) -WorkingDirectory $Root -WindowStyle Hidden -RedirectStandardOutput $log -RedirectStandardError $log
'@.Replace('{ROOT}', $Root.Replace("'", "''")).Replace('{PORT}', $Port).Replace('{DEVICE}', $device) |
    Set-Content -Path $runner -Encoding UTF8

Write-Host "[5/5] Firewall + scheduled task ..."
$fw = "MIE-OCR38-TCP-$Port"
if (-not (Get-NetFirewallRule -DisplayName $fw -ErrorAction SilentlyContinue)) {
    New-NetFirewallRule -DisplayName $fw -Direction Inbound -Protocol TCP -LocalPort $Port -Action Allow | Out-Null
}
$action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument (
    "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$runner`""
) -WorkingDirectory $Root
$trigger = New-ScheduledTaskTrigger -AtStartup
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
$principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType S4U -RunLevel Limited
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings -Principal $principal -Force | Out-Null

Write-Host "[run] Start-ScheduledTask -TaskName '$TaskName'"
Start-ScheduledTask -TaskName $TaskName
Write-Host "[run] wait 30s for model warmup ..."
Start-Sleep -Seconds 30
try {
    $h = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -UseBasicParsing -TimeoutSec 15
    $h | ConvertTo-Json -Depth 5
    if ($h.status -ne 'ready') { throw "status=$($h.status)" }
    Write-Host "[OK] http://0.0.0.0:$Port ready. MIE_OCR_BASE_URL=http://<server-ip>:$Port"
} catch {
    Write-Warning "/health not ready: $_ — see $Root\logs\"
    exit 2
}