"""
MIE 2.0 本机 PaddleOCR 3.8.0 CPU HTTP 服务。

接口与 MIE `POST /api/ocr`、`GET /health` 契约一致；推理在单后台线程中执行。

`POST /api/ocr` 支持两种请求体（响应均为 JSON，可 Gzip）：
- `application/json` + `image_base64`（兼容旧客户端）
- `image/jpeg` / `image/png` / `application/octet-stream`：请求体为图像二进制
"""

from __future__ import annotations

import base64
import binascii
import asyncio
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse
from starlette.middleware.gzip import GZipMiddleware

SERVICE_ROOT = Path(__file__).resolve().parent

MAX_IMAGE_BYTES = int(os.environ.get("OCR_MAX_IMAGE_BYTES", str(8 * 1024 * 1024)))
MAX_IMAGE_PIXELS = int(os.environ.get("OCR_MAX_IMAGE_PIXELS", str(16_000_000)))

DEFAULT_DET_MODEL = os.environ.get("OCR_DET_MODEL", "PP-OCRv6_small_det")
DEFAULT_REC_MODEL = os.environ.get("OCR_REC_MODEL", "PP-OCRv6_small_rec")

log = logging.getLogger("mie.ocr_service")


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _default_cpu_threads() -> int:
    count = os.cpu_count() or 4
    return max(4, min(count, 16))


def _resolve_model_dir(env_name: str, folder_name: str) -> str | None:
    explicit = (os.environ.get(env_name) or "").strip()
    if explicit:
        return explicit
    candidate = SERVICE_ROOT / "models" / folder_name
    if candidate.is_dir() and (candidate / "inference.yml").exists():
        return str(candidate)
    return None


def _package_version(import_name: str) -> str:
    try:
        mod = __import__(import_name)
        return str(getattr(mod, "__version__", "unknown"))
    except Exception:
        return "unknown"


@dataclass(frozen=True)
class ServiceConfig:
    det_model: str
    rec_model: str
    det_model_dir: str | None
    rec_model_dir: str | None
    cpu_threads: int
    enable_mkldnn: bool
    device: str = "cpu"
    engine: str = "paddle_static"


def load_config() -> ServiceConfig:
    device = (os.environ.get("OCR_DEVICE") or "cpu").strip().lower()
    engine = (os.environ.get("OCR_ENGINE") or "paddle_static").strip()
    return ServiceConfig(
        det_model=DEFAULT_DET_MODEL,
        rec_model=DEFAULT_REC_MODEL,
        det_model_dir=_resolve_model_dir("OCR_DET_MODEL_DIR", "PP-OCRv6_small_det_infer"),
        rec_model_dir=_resolve_model_dir("OCR_REC_MODEL_DIR", "PP-OCRv6_small_rec_infer"),
        cpu_threads=max(1, min(_env_int("OCR_CPU_THREADS", _default_cpu_threads()), 16)),
        enable_mkldnn=_env_bool("OCR_ENABLE_MKLDNN", False),
        device=device,
        engine=engine,
    )


_WARMUP_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def _warmup_image_paths() -> list[Path]:
    """启动预热图：OCR_WARMUP_IMAGE > OCR_WARMUP_DIR > 本目录 warmup/。"""
    found: list[Path] = []
    seen: set[str] = set()

    def _add(path: Path) -> None:
        key = str(path.resolve()).lower()
        if key in seen or not path.is_file():
            return
        seen.add(key)
        found.append(path)

    explicit = (os.environ.get("OCR_WARMUP_IMAGE") or "").strip()
    if explicit:
        _add(Path(explicit))
    dir_raw = (os.environ.get("OCR_WARMUP_DIR") or "").strip()
    if dir_raw:
        warmup_dir = Path(dir_raw)
        if warmup_dir.is_dir():
            for suffix in _WARMUP_SUFFIXES:
                for path in sorted(warmup_dir.glob(f"*{suffix}")):
                    _add(path)
    if not found:
        default_dir = SERVICE_ROOT / "warmup"
        if default_dir.is_dir():
            for suffix in _WARMUP_SUFFIXES:
                for path in sorted(default_dir.glob(f"*{suffix}")):
                    _add(path)
    return found


def decode_image_bytes(raw: bytes) -> tuple[np.ndarray, float]:
    """解码 PNG/JPEG 二进制，返回 BGR 与耗时（毫秒）。"""
    started = time.perf_counter()
    if len(raw) > MAX_IMAGE_BYTES:
        raise PayloadTooLarge(f"compressed image exceeds {MAX_IMAGE_BYTES} bytes")
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("image decode failed (not a valid PNG or JPEG)")
    pixels = int(bgr.shape[0]) * int(bgr.shape[1])
    if pixels > MAX_IMAGE_PIXELS:
        raise PayloadTooLarge(f"image pixels {pixels} exceed limit {MAX_IMAGE_PIXELS}")
    if not bgr.flags["C_CONTIGUOUS"]:
        bgr = np.ascontiguousarray(bgr)
    ms = (time.perf_counter() - started) * 1000.0
    return bgr, ms


def decode_image_bgr(image_b64: str) -> tuple[np.ndarray, float]:
    """解码 Base64 PNG/JPEG，返回 BGR 与耗时（毫秒）。"""
    started = time.perf_counter()
    try:
        raw = base64.b64decode(image_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"invalid base64: {exc}") from exc
    bgr, _inner_ms = decode_image_bytes(raw)
    ms = (time.perf_counter() - started) * 1000.0
    return bgr, ms


_BINARY_IMAGE_CONTENT_TYPES = frozenset(
    {"image/jpeg", "image/jpg", "image/png", "application/octet-stream"}
)


class PayloadTooLarge(Exception):
    pass


def _poly_to_bbox(poly: Any) -> list[list[float]]:
    pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    return [[float(x), float(y)] for x, y in pts]


def paddle_result_to_lines(result: Any) -> list[dict[str, Any]]:
    """将单次 predict 结果转为 MIE 行列表（坐标为请求图像像素系）。"""
    if isinstance(result, dict) and result.get("error"):
        raise RuntimeError(str(result.get("error")))
    texts = list(result.get("rec_texts") or [])
    scores = list(result.get("rec_scores") or [])
    polys = list(result.get("rec_polys") or [])
    if not (len(texts) == len(scores) == len(polys)):
        raise RuntimeError(
            f"rec_texts/rec_scores/rec_polys length mismatch: "
            f"{len(texts)}, {len(scores)}, {len(polys)}"
        )
    lines: list[dict[str, Any]] = []
    order = 0
    for text, score, poly in zip(texts, scores, polys):
        text_s = "" if text is None else str(text)
        try:
            conf = float(score)
        except (TypeError, ValueError):
            conf = 0.0
        bbox = _poly_to_bbox(poly)
        if len(bbox) < 3:
            continue
        lines.append(
            {
                "block_id": f"B{len(lines) + 1}",
                "text": text_s,
                "confidence": conf,
                "bbox": bbox,
                "reading_order": order,
            }
        )
        order += 1
    return lines


def build_paddle_ocr(cfg: ServiceConfig):
    from paddleocr import PaddleOCR

    kwargs: dict[str, Any] = {
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
        "use_textline_orientation": False,
        "text_rec_score_thresh": 0.0,
        "device": cfg.device,
        "engine": cfg.engine,
        "cpu_threads": cfg.cpu_threads,
        "enable_mkldnn": cfg.enable_mkldnn,
    }
    if cfg.det_model_dir:
        kwargs["text_detection_model_dir"] = cfg.det_model_dir
    else:
        kwargs["text_detection_model_name"] = cfg.det_model
    if cfg.rec_model_dir:
        kwargs["text_recognition_model_dir"] = cfg.rec_model_dir
    else:
        kwargs["text_recognition_model_name"] = cfg.rec_model
    return PaddleOCR(**kwargs)


class InferenceGateway:
    """单线程 PaddleOCR 适配器：预热、独占推理、忙/未就绪语义。"""

    def __init__(self, cfg: ServiceConfig) -> None:
        self._cfg = cfg
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ocr-cpu")
        self._slot = threading.Semaphore(1)
        self._ready = threading.Event()
        self._init_error: str | None = None
        self._ocr: Any = None
        self._executor.submit(self._bootstrap).result()

    def _bootstrap(self) -> None:
        try:
            self._ocr = build_paddle_ocr(self._cfg)
            warm = np.zeros((32, 32, 3), dtype=np.uint8)
            self._ocr.predict(warm)
            for path in _warmup_image_paths():
                bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if bgr is None or bgr.size == 0:
                    log.warning("warmup skip unreadable image path=%s", path)
                    continue
                started = time.perf_counter()
                self._ocr.predict(bgr)
                ms = (time.perf_counter() - started) * 1000.0
                log.info(
                    "warmup image path=%s shape=%sx%s ms=%.1f",
                    path.name,
                    bgr.shape[1],
                    bgr.shape[0],
                    ms,
                )
            self._ready.set()
            log.info(
                "OCR engine warmed det=%s rec=%s device=%s engine=%s threads=%s mkldnn=%s",
                self._cfg.det_model,
                self._cfg.rec_model,
                self._cfg.device,
                self._cfg.engine,
                self._cfg.cpu_threads,
                self._cfg.enable_mkldnn,
            )
        except Exception as exc:
            self._init_error = str(exc)
            log.exception("OCR engine bootstrap failed")

    @property
    def ready(self) -> bool:
        return self._ready.is_set()

    @property
    def init_error(self) -> str | None:
        return self._init_error

    def predict(self, bgr: np.ndarray) -> tuple[list[dict[str, Any]], float]:
        if not self.ready:
            msg = self._init_error or "OCR engine is not ready"
            raise ServiceBusy("OCR_NOT_READY", msg)
        if not self._slot.acquire(blocking=False):
            raise ServiceBusy("OCR_BUSY", "OCR inference slot is occupied")

        def _run() -> tuple[list[dict[str, Any]], float]:
            started = time.perf_counter()
            outputs = self._ocr.predict(bgr)
            if not outputs:
                lines: list[dict[str, Any]] = []
            else:
                lines = paddle_result_to_lines(outputs[0])
            predict_ms = (time.perf_counter() - started) * 1000.0
            return lines, predict_ms

        try:
            return self._executor.submit(_run).result()
        finally:
            self._slot.release()


class ServiceBusy(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


CONFIG = load_config()
_GATEWAY: InferenceGateway | None = None


def _gateway() -> InferenceGateway:
    if _GATEWAY is None:
        raise ServiceBusy("OCR_NOT_READY", "service is starting")
    return _GATEWAY


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    global _GATEWAY
    _GATEWAY = InferenceGateway(CONFIG)
    yield


app = FastAPI(title="MIE PaddleOCR 3.8 CPU", version="1.0.0", lifespan=_lifespan)
app.add_middleware(GZipMiddleware, minimum_size=512)


def _error_response(
    status: int,
    *,
    error_code: str,
    error: str,
    request_id: str | None = None,
) -> JSONResponse:
    body: dict[str, Any] = {"success": False, "error_code": error_code, "error": error}
    if request_id:
        body["request_id"] = request_id
    return JSONResponse(status_code=status, content=body)


@app.get("/health")
def health() -> JSONResponse:
    try:
        gateway = _gateway()
    except ServiceBusy as exc:
        return _error_response(503, error_code=exc.code, error=exc.message)
    if not gateway.ready:
        return _error_response(
            503,
            error_code="OCR_NOT_READY",
            error=gateway.init_error or "warming up",
        )
    body = {
        "status": "ready",
        "paddleocr_version": _package_version("paddleocr"),
        "paddlepaddle_version": _package_version("paddle"),
        "paddlex_version": _package_version("paddlex"),
        "det_model": CONFIG.det_model,
        "rec_model": CONFIG.rec_model,
        "det_model_dir": CONFIG.det_model_dir,
        "rec_model_dir": CONFIG.rec_model_dir,
        "device": CONFIG.device,
        "engine": CONFIG.engine,
        "cpu_threads": CONFIG.cpu_threads,
        "enable_mkldnn": CONFIG.enable_mkldnn,
        "warmup_images": [p.name for p in _warmup_image_paths()],
        "ocr_request_modes": ["application/json", "image/jpeg", "image/png", "application/octet-stream"],
    }
    return JSONResponse(content=body)


async def _ocr_success_response(
    *,
    lines: list[dict[str, Any]],
    decode_ms: float,
    predict_ms: float,
    request_id: str | None,
    request_mode: str,
) -> JSONResponse:
    line_count = len(lines)
    log.info(
        "ocr ok request_id=%s mode=%s lines=%d decode_ms=%.1f predict_ms=%.1f",
        request_id or "-",
        request_mode,
        line_count,
        decode_ms,
        predict_ms,
    )
    return JSONResponse(
        content={
            "success": True,
            "lines": lines,
            "request_id": request_id,
            "request_mode": request_mode,
            "timings_ms": {
                "decode_ms": round(decode_ms, 1),
                "predict_and_convert_ms": round(predict_ms, 1),
            },
        }
    )


@app.post("/api/ocr")
async def api_ocr(
    request: Request,
    x_request_id: str | None = Header(default=None, alias="X-Request-ID"),
) -> JSONResponse:
    request_id = (x_request_id or "").strip() or None
    content_type = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
    request_mode = content_type or "unknown"
    bgr: np.ndarray | None = None
    decode_ms = 0.0

    if content_type == "application/json":
        try:
            body = await request.json()
        except Exception:
            return _error_response(
                400,
                error_code="OCR_BAD_REQUEST",
                error="request body must be JSON",
                request_id=request_id,
            )
        if not isinstance(body, dict):
            return _error_response(
                400,
                error_code="OCR_BAD_REQUEST",
                error="request body must be a JSON object",
                request_id=request_id,
            )
        image_b64 = body.get("image_base64")
        if not isinstance(image_b64, str) or not image_b64.strip():
            return _error_response(
                400,
                error_code="OCR_BAD_REQUEST",
                error='missing or invalid "image_base64"',
                request_id=request_id,
            )
        try:
            bgr, decode_ms = decode_image_bgr(image_b64.strip())
        except PayloadTooLarge as exc:
            return _error_response(413, error_code="OCR_PAYLOAD_TOO_LARGE", error=str(exc), request_id=request_id)
        except ValueError as exc:
            return _error_response(400, error_code="OCR_BAD_IMAGE", error=str(exc), request_id=request_id)
    elif content_type in _BINARY_IMAGE_CONTENT_TYPES:
        raw = await request.body()
        if not raw:
            return _error_response(
                400,
                error_code="OCR_BAD_REQUEST",
                error="empty image body",
                request_id=request_id,
            )
        try:
            bgr, decode_ms = decode_image_bytes(raw)
        except PayloadTooLarge as exc:
            return _error_response(413, error_code="OCR_PAYLOAD_TOO_LARGE", error=str(exc), request_id=request_id)
        except ValueError as exc:
            return _error_response(400, error_code="OCR_BAD_IMAGE", error=str(exc), request_id=request_id)
    else:
        return _error_response(
            415,
            error_code="OCR_BAD_REQUEST",
            error=(
                "unsupported Content-Type; use application/json with image_base64, "
                "or image/jpeg / image/png binary body"
            ),
            request_id=request_id,
        )

    try:
        gateway = _gateway()
    except ServiceBusy as exc:
        return _error_response(503, error_code=exc.code, error=exc.message, request_id=request_id)
    try:
        lines, predict_ms = await asyncio.to_thread(gateway.predict, bgr)
    except ServiceBusy as exc:
        return _error_response(503, error_code=exc.code, error=exc.message, request_id=request_id)
    except Exception as exc:
        log.exception("inference failed request_id=%s", request_id)
        return _error_response(
            500,
            error_code="OCR_INFERENCE_ERROR",
            error=str(exc),
            request_id=request_id,
        )

    return await _ocr_success_response(
        lines=lines,
        decode_ms=decode_ms,
        predict_ms=predict_ms,
        request_id=request_id,
        request_mode=request_mode,
    )


def _configure_logging() -> None:
    level = os.environ.get("OCR_LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


_configure_logging()