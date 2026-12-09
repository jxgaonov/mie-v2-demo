@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "HOST=127.0.0.1"
if not "%OCR_HOST%"=="" set "HOST=%OCR_HOST%"

rem 本机 OCR 默认 8209；远程服务器 OCR 3.8 为 192.168.2.33:8219（2.8.1 仍为 8199）
set "PORT=8209"
if not "%OCR_PORT%"=="" set "PORT=%OCR_PORT%"

rem CPU 加速试验（可在外部覆盖）：线程数默认=逻辑处理器数，开启 MKL-DNN
if not defined OCR_CPU_THREADS set "OCR_CPU_THREADS=%NUMBER_OF_PROCESSORS%"
if not defined OCR_ENABLE_MKLDNN set "OCR_ENABLE_MKLDNN=1"
if not defined OCR_ENGINE set "OCR_ENGINE=paddle_static"
if not defined OCR_DEVICE set "OCR_DEVICE=cpu"

rem 可选代表性预热图（png/jpg）：OCR_WARMUP_IMAGE=单文件 或 OCR_WARMUP_DIR=目录；默认可放 warmup\ 下
if not defined OCR_WARMUP_DIR set "OCR_WARMUP_DIR=%~dp0warmup"

rem 若资源管理器双击找不到解释器，可取消下一行注释并填入本机路径：
rem set "OCR_PYTHON=D:\OCR\.venv\Scripts\python.exe"

set "PY="
if not "%OCR_PYTHON%"=="" if exist "%OCR_PYTHON%" set "PY=%OCR_PYTHON%"
if not defined PY if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
if not defined PY (
  where python >nul 2>&1 && set "PY=python"
)
if not defined PY (
  where py >nul 2>&1 && set "USE_PY_LAUNCHER=1"
)

if not defined PY if not defined USE_PY_LAUNCHER (
  echo [OCR] 未找到 Python。请设置用户变量 OCR_PYTHON 或在本目录创建 .venv
  pause
  exit /b 1
)

if defined PY (
  echo [OCR] 使用解释器: %PY%
) else (
  echo [OCR] 使用解释器: py -3
)
echo [OCR] 监听 %HOST%:%PORT%  （关闭窗口或 Ctrl+C 停止）
echo [OCR] device=%OCR_DEVICE% threads=%OCR_CPU_THREADS% mkldnn=%OCR_ENABLE_MKLDNN% engine=%OCR_ENGINE%

if defined PY (
  "%PY%" -c "import fastapi,uvicorn,cv2,numpy" 2>nul
) else (
  py -3 -c "import fastapi,uvicorn,cv2,numpy" 2>nul
)
if errorlevel 1 (
  echo [OCR] 缺少服务依赖，请执行 pip install -r requirements-service.txt
  pause
  exit /b 1
)

if defined PY (
  "%PY%" -c "import paddle,paddleocr" 2>nul
) else (
  py -3 -c "import paddle,paddleocr" 2>nul
)
if errorlevel 1 (
  echo [OCR] 未安装 PaddlePaddle / PaddleOCR，请先按 MIE2-PaddleOCR-3.8.0 方案配置 OCR 环境
  pause
  exit /b 1
)

if defined PY (
  "%PY%" -m uvicorn ocr_service:app --host %HOST% --port %PORT% --workers 1 --app-dir "%~dp0"
) else (
  py -3 -m uvicorn ocr_service:app --host %HOST% --port %PORT% --workers 1 --app-dir "%~dp0"
)
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" pause
exit /b %EXIT_CODE%