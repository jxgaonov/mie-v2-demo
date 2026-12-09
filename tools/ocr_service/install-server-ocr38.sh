#!/usr/bin/env bash
#
# MIE 服务器侧：独立安装 PaddleOCR 3.8.0 HTTP 服务（与现有 2.8.1 / 8199 并存）
#
# 用法（在已拷贝到服务器的 ocr_service 目录内执行）：
#   chmod +x install-server-ocr38.sh start-ocr.sh
#   ./install-server-ocr38.sh
#
# 非交互示例：
#   OCR_DEVICE=cpu OCR_PORT=8219 OCR_HOST=0.0.0.0 ./install-server-ocr38.sh
#
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

log() { printf '[install] %s\n' "$*"; }
die() { printf '[install] ERROR: %s\n' "$*" >&2; exit 1; }

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || die "缺少命令: $1"
}

need_cmd uname
UNAME="$(uname -s)"
case "$UNAME" in
  Linux) ;;
  *)
    die "此脚本面向 Linux 服务器。Windows 请在本目录使用 start-ocr.cmd + install-server-ocr38.ps1（若有）。"
    ;;
esac

: "${OCR_DEVICE:=}"
: "${OCR_PORT:=8219}"
: "${OCR_HOST:=0.0.0.0}"
: "${PYTHON_BIN:=}"
: "${INSTALL_SYSTEMD:=}"
: "${SYSTEMD_USER:=}"

if [[ -z "$OCR_DEVICE" ]]; then
  printf 'Paddle 运行时 [cpu/gpu] (默认 cpu): '
  read -r OCR_DEVICE || true
  OCR_DEVICE="${OCR_DEVICE:-cpu}"
fi
OCR_DEVICE="$(echo "$OCR_DEVICE" | tr '[:upper:]' '[:lower:]')"
[[ "$OCR_DEVICE" == "cpu" || "$OCR_DEVICE" == "gpu" ]] || die "OCR_DEVICE 只能是 cpu 或 gpu"

if [[ -z "$PYTHON_BIN" ]]; then
  for candidate in python3.11 python3.10 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
      ver="$("$candidate" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
      major="${ver%%.*}"
      minor="${ver#*.}"
      if (( major == 3 && minor >= 9 && minor <= 12 )); then
        PYTHON_BIN="$candidate"
        break
      fi
    fi
  done
fi
[[ -n "$PYTHON_BIN" ]] || die "未找到 Python 3.9–3.12，请设置环境变量 PYTHON_BIN=/path/to/python3.11"

log "目录: $ROOT"
log "Python: $PYTHON_BIN ($("$PYTHON_BIN" --version 2>&1))"
log "设备: $OCR_DEVICE  监听: $OCR_HOST:$OCR_PORT"

if [[ -d "$ROOT/.venv" ]]; then
  log "检测到已有 .venv，将复用并升级依赖"
else
  log "创建虚拟环境 .venv ..."
  "$PYTHON_BIN" -m venv "$ROOT/.venv"
fi

PY="$ROOT/.venv/bin/python"
PIP="$ROOT/.venv/bin/pip"

log "升级 pip ..."
"$PIP" install --upgrade pip wheel setuptools

PADDLE_INDEX_CPU="https://www.paddlepaddle.org.cn/packages/stable/cpu/"
PADDLE_INDEX_GPU="https://www.paddlepaddle.org.cn/packages/stable/"

install_paddle_cpu() {
  log "安装 PaddlePaddle 3.2.0 (CPU) ..."
  "$PIP" install "paddlepaddle==3.2.0" -i "$PADDLE_INDEX_CPU"
}

install_paddle_gpu() {
  : "${CUDA_VARIANT:=}"
  if [[ -z "$CUDA_VARIANT" ]]; then
    printf 'GPU CUDA 变体 [cu118/cu126] (默认 cu118，与现场 CUDA 一致): '
    read -r CUDA_VARIANT || true
    CUDA_VARIANT="${CUDA_VARIANT:-cu118}"
  fi
  case "$CUDA_VARIANT" in
    cu118)
      log "安装 PaddlePaddle-GPU 3.2.0 (CUDA 11.8) ..."
      "$PIP" install "paddlepaddle-gpu==3.2.0" -i "$PADDLE_INDEX_GPU/cu118/"
      ;;
    cu126)
      log "安装 PaddlePaddle-GPU 3.2.0 (CUDA 12.6) ..."
      "$PIP" install "paddlepaddle-gpu==3.2.0" -i "$PADDLE_INDEX_GPU/cu126/"
      ;;
    *)
      die "不支持的 CUDA_VARIANT=$CUDA_VARIANT，请用 cu118 或 cu126"
      ;;
  esac
}

if [[ "$OCR_DEVICE" == "cpu" ]]; then
  install_paddle_cpu
else
  install_paddle_gpu
fi

log "安装 PaddleOCR 3.8.0 与服务依赖 ..."
"$PIP" install "paddleocr==3.8.0" -r "$ROOT/requirements-service.txt"

log "pip check ..."
"$PIP" check

log "冻结版本到 ocr-server-freeze.txt ..."
"$PIP" freeze >"$ROOT/ocr-server-freeze.txt"

log "校验 import ..."
"$PY" -c "
import paddle, paddleocr
print('PaddleOCR', paddleocr.__version__, 'PaddlePaddle', paddle.__version__, 'CUDA', paddle.is_compiled_with_cuda())
"

chmod +x "$ROOT/start-ocr.sh" 2>/dev/null || true

if [[ -z "$INSTALL_SYSTEMD" ]]; then
  printf '是否写入 systemd 单元 mie-ocr38.service? [y/N]: '
  read -r INSTALL_SYSTEMD || true
fi
if [[ "${INSTALL_SYSTEMD,,}" == "y" || "${INSTALL_SYSTEMD,,}" == "yes" ]]; then
  need_cmd systemctl
  UNIT_PATH="/etc/systemd/system/mie-ocr38.service"
  if [[ -n "$SYSTEMD_USER" ]]; then
    RUN_USER="$SYSTEMD_USER"
  else
    RUN_USER="$(id -un)"
  fi
  log "写入 $UNIT_PATH (User=$RUN_USER) ..."
  sudo tee "$UNIT_PATH" >/dev/null <<EOF
[Unit]
Description=MIE PaddleOCR 3.8 HTTP (port $OCR_PORT)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=$RUN_USER
WorkingDirectory=$ROOT
Environment=OCR_HOST=$OCR_HOST
Environment=OCR_PORT=$OCR_PORT
Environment=OCR_CPU_THREADS=$(
  nproc 2>/dev/null || echo 4
)
Environment=OCR_ENABLE_MKLDNN=1
Environment=OCR_ENGINE=paddle_static
ExecStart=$ROOT/.venv/bin/python -m uvicorn ocr_service:app --host $OCR_HOST --port $OCR_PORT --workers 1 --app-dir $ROOT
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
  sudo systemctl daemon-reload
  log "已创建 unit。启动: sudo systemctl enable --now mie-ocr38"
else
  log "跳过 systemd。手动启动: OCR_HOST=$OCR_HOST OCR_PORT=$OCR_PORT ./start-ocr.sh"
fi

cat <<EOF

================================================================================
安装完成（与 PaddleOCR 2.8.1 / 8199 互不干扰，使用独立 .venv）

健康检查:
  curl -sS http://127.0.0.1:$OCR_PORT/health | python3 -m json.tool

MIE 指向新服务（示例）:
  export MIE_OCR_BASE_URL=http://<服务器IP>:$OCR_PORT
  export MIE_OCR_SIGNATURE=paddleocr-3.8.0-v6-small-cpu-r1

旧服务保持:
  http://192.168.2.33:8199  (2.8.1)

首次推理会下载 PP-OCRv6_small 模型到 ~/.paddlex/official_models/
================================================================================
EOF