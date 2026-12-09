@echo off
rem 服务器 Windows：对外开放 8219，与 2.8.1/8199 并存（默认 GPU）
setlocal EnableExtensions
cd /d "%~dp0"

set "OCR_HOST=0.0.0.0"
set "OCR_PORT=8219"
set "OCR_DEVICE=gpu"
set "OCR_ENABLE_MKLDNN=0"
set "OCR_ENGINE=paddle_static"

if not exist "%~dp0.venv\Scripts\python.exe" (
  echo [OCR] 请先运行 install-server-ocr38.ps1
  pause
  exit /b 1
)

call "%~dp0start-ocr.cmd"