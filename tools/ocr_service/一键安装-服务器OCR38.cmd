@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title PaddleOCR 3.8 One-Click Install

net session >nul 2>&1
if errorlevel 1 (
  echo Asking for Administrator...
  powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
  exit /b
)

if not exist "%~dp0install-oneclick.ps1" (
  echo Missing install-oneclick.ps1
  pause
  exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install-oneclick.ps1"
set "EC=%ERRORLEVEL%"
if not "%EC%"=="0" if not "%EC%"=="2" (
  echo.
  echo Install failed. Copy this window and send for help.
)
pause
exit /b %EC%