#requires -RunAsAdministrator
<#
  注册开机自启计划任务（当前机器用户，触发 run-ocr38-service.ps1）
  用法: powershell -ExecutionPolicy Bypass -File .\register-windows-autostart.ps1
#>
[CmdletBinding()]
param(
    [string]$Root = $PSScriptRoot,
    [string]$TaskName = 'MIE-PaddleOCR-38',
    [int]$Port = 8219
)

$ErrorActionPreference = 'Stop'
$runner = Join-Path $Root 'run-ocr38-service.ps1'
if (-not (Test-Path $runner)) {
    throw "Not found: $runner"
}

$action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument @(
    '-NoProfile', '-ExecutionPolicy', 'Bypass', '-WindowStyle', 'Hidden',
    '-File', "`"$runner`""
) -WorkingDirectory $Root

$trigger = New-ScheduledTaskTrigger -AtStartup
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)

$principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType S4U -RunLevel Limited

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger `
    -Settings $settings -Principal $principal -Force | Out-Null

Write-Host "[autostart] Task registered: $TaskName (At startup, user=$($env:USERNAME))"
Write-Host "[autostart] Test now: Start-ScheduledTask -TaskName '$TaskName'"
Write-Host "[autostart] Then: Invoke-RestMethod http://127.0.0.1:$Port/health"
Write-Host "[autostart] Remove: Unregister-ScheduledTask -TaskName '$TaskName' -Confirm:`$false"