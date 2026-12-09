#!/usr/bin/env bash
# MIE PaddleOCR 3.8 CPU/GPU HTTP 服务（Linux）
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

: "${OCR_HOST:=0.0.0.0}"
: "${OCR_PORT:=8219}"
: "${OCR_CPU_THREADS:=$(nproc 2>/dev/null || echo 4)}"
: "${OCR_ENABLE_MKLDNN:=1}"
: "${OCR_ENGINE:=paddle_static}"

PY="${OCR_PYTHON:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PY" ]]; then
  echo "[OCR] 未找到解释器: $PY" >&2
  echo "      请先运行 ./install-server-ocr38.sh" >&2
  exit 1
fi

export OCR_HOST OCR_PORT OCR_CPU_THREADS OCR_ENABLE_MKLDNN OCR_ENGINE

echo "[OCR] python=$PY"
echo "[OCR] listen=$OCR_HOST:$OCR_PORT threads=$OCR_CPU_THREADS mkldnn=$OCR_ENABLE_MKLDNN engine=$OCR_ENGINE"
exec "$PY" -m uvicorn ocr_service:app --host "$OCR_HOST" --port "$OCR_PORT" --workers 1 --app-dir "$ROOT"