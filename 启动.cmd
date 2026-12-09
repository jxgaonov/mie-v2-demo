@echo off
setlocal
cd /d "%~dp0"
title MIE 2.0 Demo

echo.
echo MIE 2.0 物料标签识别与订单核验
echo 工作台：http://127.0.0.1:8080  （OCR：192.168.2.33:8219 PaddleOCR 3.8）
echo 关闭本窗口即停止服务。
echo.

set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo 未找到项目虚拟环境 .venv，正在创建（需要 Python 3.11）...
  py -3 -m venv --system-site-packages .venv >nul 2>&1
  if not exist "%PY%" (
    echo 创建虚拟环境失败。请确认已安装 Python 3.11 并加入 PATH。
    pause
    exit /b 1
  )
)

"%PY%" -c "import fastapi, uvicorn, pydantic" >nul 2>&1
if errorlevel 1 (
  echo 虚拟环境缺少依赖，正在安装 fastapi / uvicorn / pydantic ...
  "%PY%" -m pip install -q --no-input fastapi uvicorn pydantic
  if errorlevel 1 (
    echo 依赖安装失败，请检查网络后重试。
    pause
    exit /b 1
  )
)
set "MIE_PORT=8080"
set "MIE_UIE_BASE_URL=http://192.168.2.33:8201"
set "NO_PROXY=192.168.2.33,%NO_PROXY%"
set "MIE_LAYOUT_MODE=enforce"
set "MIE_OCR_BASE_URL=http://192.168.2.33:8219"
set "MIE_OCR_SIGNATURE=paddleocr-3.8.0-v6-small-cpu-r1"
set "MIE_OCR_HTTP_JPEG_QUALITY=85"
start "" cmd /c "timeout /t 3 /nobreak >nul & start http://127.0.0.1:8080"
"%PY%" -m mie
if errorlevel 1 (
  echo.
  echo 启动失败。若提示端口被占用，请先关闭已打开的服务窗口。
  pause
)
endlocal
