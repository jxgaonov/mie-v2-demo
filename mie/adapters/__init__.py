from __future__ import annotations

import base64
import threading
from typing import Any, Callable

import cv2
import numpy as np

from mie.domain.common import new_id, utc_now, warning
from mie.imaging.geometry import apply_polygon, invert_affine, letterbox_params, polygon_bounds, work_matrix


class FixtureCatalog:
    """按原图 SHA-256 提供附录夹具和测试脚本。未知图片不会走夹具。"""

    def __init__(self) -> None:
        self.by_sha: dict[str, dict] = {}
        self.images: dict[str, dict] = {}
        self._lock = threading.Lock()
        self._build_appendix()

    def register(self, sha256: str, script: dict) -> None:
        with self._lock:
            self.by_sha[sha256] = script

    def get(self, sha256: str | None) -> dict | None:
        if not sha256:
            return None
        return self.by_sha.get(sha256)

    def _build_appendix(self) -> None:
        img072, sha072 = _render(960, 640, [(40, 30, 500, 520), (560, 80, 920, 360)])
        img073, sha073 = _render(960, 640, [(80, 70, 520, 430)])
        supplier = [[40, 30], [500, 30], [500, 520], [40, 520]]
        stk = [[560, 80], [920, 80], [920, 360], [560, 360]]
        ppr = [[80, 70], [520, 70], [520, 430], [80, 430]]
        self.register(sha072, {
            "name": "IMG-072",
            "candidates": [
                {"role_hint": "supplier", "score": 0.93, "polygon_raw": supplier, "stack_order": 1},
                {"role_hint": "stk", "score": 0.95, "polygon_raw": stk, "stack_order": 2},
            ],
            "codes": [
                {
                    "symbology": "QR",
                    "payload": "STK-MAT-20261130-001234",
                    "quad_raw": [[600, 140], [880, 140], [880, 300], [600, 300]],
                }
            ],
            "ocr_blocks": _appendix_blocks(supplier),
            "parseq": {"batch_no": "00128", "score": 0.88},
            "vlm": {"batch_no": None},
            "allow_demo_uie": True,
        })
        self.register(sha073, {
            "name": "IMG-073",
            "candidates": [
                {"role_hint": "ppr", "score": 0.94, "polygon_raw": ppr, "stack_order": 1},
            ],
            "codes": [
                {
                    "symbology": "QR",
                    "payload": "PPR-20261130-0009",
                    "quad_raw": [[150, 150], [430, 150], [430, 330], [150, 330]],
                }
            ],
            "ocr_blocks": [],
            "allow_demo_uie": False,
        })
        self.images["img072"] = {"sha256": sha072, "png": img072, "media_type": "image/png"}
        self.images["img073"] = {"sha256": sha073, "png": img073, "media_type": "image/png"}

    def appendix_request_images(self) -> list[str]:
        return [
            base64.b64encode(self.images["img072"]["png"]).decode("ascii"),
            base64.b64encode(self.images["img073"]["png"]).decode("ascii"),
        ]


def _render(width: int, height: int, rects: list[tuple[int, int, int, int]]) -> tuple[bytes, str]:
    image = np.full((height, width, 3), 168, np.uint8)
    for left, top, right, bottom in rects:
        cv2.rectangle(image, (left, top), (right, bottom), (214, 214, 214), -1)
        cv2.rectangle(image, (left, top), (right, bottom), (20, 20, 20), 3)
        for y in range(top + 10, bottom - 8, 7):
            cv2.line(image, (left + 8, y), (right - 8, y), (45, 45, 45), 1)
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("fixture png encode failed")
    data = buf.tobytes()
    import hashlib

    return data, hashlib.sha256(data).hexdigest()


def _block(text: str, cx: float, cy: float, confidence: float, block_id: str, line_id: int) -> dict:
    w, h = 220.0, 34.0
    poly = [
        [cx - w / 2, cy - h / 2],
        [cx + w / 2, cy - h / 2],
        [cx + w / 2, cy + h / 2],
        [cx - w / 2, cy + h / 2],
    ]
    return {
        "block_id": block_id,
        "text": text,
        "confidence": confidence,
        "polygon_raw": [[round(p[0], 2), round(p[1], 2)] for p in poly],
        "line_id": line_id,
        "column_id": 0,
    }


def _appendix_blocks(label: list[list[float]]) -> list[dict]:
    x1, y1, x2, y2 = polygon_bounds(label)
    width = x2 - x1
    height = y2 - y1

    def center(nx: float, ny: float) -> tuple[float, float]:
        return x1 + nx * width, y1 + ny * height

    rows = [
        ("B1", "品名：聚乙烯树脂 HDPE 5502", 0.94, 0),
        ("B2", "LOT: 00123", 0.82, 1),
        ("B3", "生产日期：2026-11-20", 0.96, 2),
        ("B4", "有效期至：2028-11-19", 0.95, 3),
        ("B5", "净重：25kg", 0.94, 4),
        ("B6", "供应商：示例石化有限公司", 0.93, 5),
    ]
    anchors = [0.16, 0.40, 0.54, 0.66, 0.78, 0.90]
    blocks = []
    for (block_id, text, conf, line), ny in zip(rows, anchors):
        cx, cy = center(0.16, ny)
        blocks.append(_block(text, cx, cy, conf, block_id, line))
    return blocks


class Detector:
    def __init__(self, settings, catalog: FixtureCatalog) -> None:
        self.settings = settings
        self.catalog = catalog
        self.backend = "missing"
        self._session = None
        self._manifest = _load_manifest(settings)
        self.calls = 0
        self._lock = threading.Lock()
        if settings.engine_mode != "fixture":
            self._try_load()

    def _try_load(self) -> None:
        path = self.settings.detector_onnx
        if not path.exists():
            self.backend = "missing"
            return
        try:
            import onnxruntime as ort

            self._session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            self.backend = "onnx"
            dummy = np.zeros((1, 3, self.settings.detect_input, self.settings.detect_input), np.float32)
            self._session.run(None, {self._session.get_inputs()[0].name: dummy})
        except Exception:
            self._session = None
            self.backend = "missing"

    def detect(
        self,
        work_bgr: np.ndarray,
        raw_size: tuple[int, int],
        sha256: str,
        allow_fixture: bool = True,
    ) -> tuple[list[dict], list[dict]]:
        self.calls += 1
        warnings = []
        script = self.catalog.get(sha256) if allow_fixture else None
        if script:
            warnings.append(warning("FIXTURE_DETECTOR", "本图命中已登记夹具，检测框来自夹具脚本"))
            return [dict(item) for item in script.get("candidates") or []], warnings
        if self._session is None:
            warnings.append(warning("DETECTOR_MODEL_MISSING", "未找到 best.onnx，本图没有检测候选"))
            return [], warnings
        found = self._run_onnx(work_bgr, raw_size)
        return found, warnings

    def _run_onnx(self, work_bgr: np.ndarray, raw_size: tuple[int, int]) -> list[dict]:
        size = int(self._manifest.get("input_size", self.settings.detect_input))
        blob, scale, pad_x, pad_y = _letterbox_blob(work_bgr, size)
        with self._lock:
            outputs = self._session.run(None, {self._session.get_inputs()[0].name: blob})
        boxes = _decode_yolo(outputs[0], self._manifest, self.settings.detect_score)
        work_h, work_w = work_bgr.shape[:2]
        raw_w, raw_h = raw_size
        matrix = work_matrix(work_w, work_h, raw_w, raw_h)
        classes = self._manifest.get("classes") or ["supplier", "tpx"]
        candidates = []
        for box in boxes[: self.settings.detect_max_candidates]:
            x1 = (box["x1"] - pad_x) / scale
            y1 = (box["y1"] - pad_y) / scale
            x2 = (box["x2"] - pad_x) / scale
            y2 = (box["y2"] - pad_y) / scale
            work_poly = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
            raw_poly = apply_polygon(matrix, work_poly)
            name = classes[box["class_id"]] if box["class_id"] < len(classes) else "unknown"
            candidates.append({
                "role_hint": name,
                "score": box["score"],
                "polygon_raw": raw_poly,
                "polygon_work": work_poly,
                "class_name": name,
            })
        return candidates


class CodeReader:
    def __init__(self, catalog: FixtureCatalog) -> None:
        self.catalog = catalog
        self.calls = 0
        self._zxing = None
        try:
            import zxingcpp

            self._zxing = zxingcpp
        except Exception:
            self._zxing = None

    def read(self, raw_bgr: np.ndarray, sha256: str, window: tuple[int, int, int, int] | None) -> list[dict]:
        self.calls += 1
        found = []
        script = self.catalog.get(sha256)
        if script and window is not None:
            left, top, right, bottom = window
            for code in script.get("codes") or []:
                quad = code["quad_raw"]
                cx = sum(p[0] for p in quad) / len(quad)
                cy = sum(p[1] for p in quad) / len(quad)
                if left <= cx <= right and top <= cy <= bottom:
                    found.append({
                        "symbology": code.get("symbology") or "QR",
                        "payload": code["payload"],
                        "quad_raw": quad,
                        "source": "fixture",
                    })
        if window is None:
            return _merge_codes(found)
        left, top, right, bottom = window
        crop = raw_bgr[top:bottom, left:right]
        found.extend(self._decode_crop(crop, left, top))
        return _merge_codes(found)

    def _decode_crop(self, crop: np.ndarray, left: int, top: int) -> list[dict]:
        found = []
        if crop.size == 0:
            return found
        if self._zxing is not None:
            for item in self._zxing.read_barcodes(crop):
                pos = item.position
                quad = [[pos.top_left.x + left, pos.top_left.y + top], [pos.top_right.x + left, pos.top_right.y + top], [pos.bottom_right.x + left, pos.bottom_right.y + top], [pos.bottom_left.x + left, pos.bottom_left.y + top]]
                found.append({"symbology": str(item.format), "payload": item.text, "quad_raw": quad, "source": "zxing"})
            return found
        detector = cv2.QRCodeDetector()
        ok, points = detector.detect(crop)
        if not ok or points is None:
            return found
        value, pts, _ = detector.detectAndDecode(crop)
        if value and pts is not None:
            quad = [[float(p[0] + left), float(p[1] + top)] for p in pts.reshape(-1, 2)]
            found.append({"symbology": "QR", "payload": value, "quad_raw": quad, "source": "opencv-qr"})
        return found


class OcrEngine:
    def __init__(self, catalog: FixtureCatalog, settings=None) -> None:
        self.catalog = catalog
        self.settings = settings
        self.calls = 0
        self.backend = "missing"
        self._ocr = None
        if (getattr(settings, "ocr_base_url", "") or "").strip():
            self.backend = "paddleocr-http"
            return
        try:
            from paddleocr import PaddleOCR

            self._ocr = PaddleOCR(use_angle_cls=False, lang="ch", show_log=False)
            self.backend = "paddleocr"
        except Exception:
            self._ocr = None

    def signature(self) -> str:
        configured = (getattr(self.settings, "ocr_signature", "") or "").strip()
        if configured:
            return configured
        if self.backend and self.backend != "missing":
            return self.backend
        return ""

    def read(self, roi_bgr: np.ndarray, sha256: str, roi_to_raw: list[float] | None) -> tuple[list[dict], list[dict]]:
        self.calls += 1
        script = self.catalog.get(sha256)
        if script and script.get("ocr_blocks"):
            blocks = []
            for block in script["ocr_blocks"]:
                item = dict(block)
                item["polygon_roi"] = apply_polygon(invert_affine(roi_to_raw), block["polygon_raw"]) if roi_to_raw else block["polygon_raw"]
                blocks.append(item)
            return blocks, [warning("FIXTURE_OCR", "本图 OCR 原文来自夹具脚本")]
        if self.backend == "paddleocr-http":
            return _call_ocr_http(self.settings, roi_bgr, roi_to_raw)
        if self._ocr is None:
            return [], [warning("OCR_ENGINE_UNAVAILABLE", "未配置 OCR 地址，也未安装本地 PaddleOCR")]
        result = self._ocr.ocr(roi_bgr, cls=False)
        blocks = []
        rows = result[0] if result else []
        for index, row in enumerate(rows or []):
            box, (text, score) = row[0], row[1]
            poly = [[float(p[0]), float(p[1])] for p in box]
            raw_poly = apply_polygon(roi_to_raw, poly) if roi_to_raw else poly
            blocks.append({
                "block_id": f"B{index + 1}",
                "text": text,
                "confidence": float(score),
                "polygon_roi": poly,
                "polygon_raw": raw_poly,
                "line_id": index,
                "column_id": 0,
            })
        return blocks, []


class ParseqEngine:
    def __init__(self, catalog: FixtureCatalog) -> None:
        self.catalog = catalog
        self.calls = 0

    def read_lines(self, sha256: str, lines: list[dict]) -> tuple[list[dict], list[dict]]:
        self.calls += 1
        script = self.catalog.get(sha256) or {}
        override = (script.get("parseq") or {}) if script else {}
        outputs = []
        for line in lines:
            text = override.get("batch_no") if line.get("key") == "batch_no" and override else None
            if text is None:
                continue
            outputs.append({
                "line_id": line.get("line_id"),
                "label_id": line.get("label_id"),
                "text": text,
                "engine_score": float(override.get("score") or 0.8),
                "polygon_raw": line.get("polygon_raw"),
                "source_block_ids": line.get("block_ids") or [],
                "key": "batch_no",
            })
        warnings = [warning("FIXTURE_PARSEQ", "PARSeq 结果来自夹具脚本")] if script.get("parseq") else [warning("PARSEQ_ENGINE_UNAVAILABLE", "未接入独立 PARSeq，本行无法重读")]
        if not script.get("parseq"):
            return [], warnings
        return outputs, warnings


class VlmEngine:
    def __init__(self, settings, catalog: FixtureCatalog) -> None:
        self.settings = settings
        self.catalog = catalog
        self.calls = 0

    def complete(self, spec: dict) -> tuple[list[dict], list[dict]]:
        self.calls += 1
        script = self.catalog.get(spec.get("sha256"))
        if script and "vlm" in script:
            fields = []
            for key in spec.get("requested_fields") or []:
                if key in script["vlm"]:
                    fields.append({
                        "key": key,
                        "value_raw": script["vlm"][key],
                        "evidence_quote": None,
                        "polygon_roi": None,
                        "role_basis": None,
                        "reason": "UNCONFIRMED" if script["vlm"][key] in (None, "") else "FIXTURE",
                    })
            return fields, [warning("FIXTURE_VLM", "字段 VLM 使用夹具返回，未能解除冲突")]
        if not self.settings.vlm_base_url:
            return [], [warning("VLM_DISABLED", "未配置本地 Qwen 地址")]
        return _call_vlm_http(self.settings, spec)


class EngineBundle:
    def __init__(self, settings, repo=None) -> None:
        self.settings = settings
        self.catalog = FixtureCatalog()
        self.detector = Detector(settings, self.catalog)
        self.codes = CodeReader(self.catalog)
        self.ocr = OcrEngine(self.catalog, settings)
        self.parseq = ParseqEngine(self.catalog)
        self.vlm = VlmEngine(settings, self.catalog)
        from mie.adapters.layout import LayoutEngine
        from mie.adapters.uie import UieEngine

        self.layout = LayoutEngine(settings)
        self.uie = UieEngine(settings)
        self.gpu = GpuScheduler(settings.gpu_max_running)
        self.ocr_sched = OcrScheduler(repo, self.gpu, settings) if repo is not None else None
        self.vlm_sched = VlmScheduler(repo, self.gpu, settings) if repo is not None else None

    def bind_repo(self, repo) -> None:
        self.ocr_sched = OcrScheduler(repo, self.gpu, self.settings)
        self.vlm_sched = VlmScheduler(repo, self.gpu, self.settings)


class GpuScheduler:
    """单 GPU 一个运行槽。数值越小优先级越高：检测/首读 0，补读 1，VLM 2。"""

    def __init__(self, max_running: int = 1) -> None:
        self.max_running = max(1, max_running)
        self._cv = threading.Condition()
        self._running = 0
        self._seq = 0
        self._waiters: list[dict] = []

    def acquire(self, priority: int, timeout: float) -> dict | None:
        event = threading.Event()
        with self._cv:
            self._seq += 1
            ticket = {"priority": priority, "seq": self._seq, "event": event, "granted": False, "done": False, "released": False}
            self._waiters.append(ticket)
            self._grant()
        ok = event.wait(timeout)
        with self._cv:
            if not ok or not ticket["granted"]:
                ticket["done"] = True
                self._waiters = [item for item in self._waiters if not item["done"]]
                self._grant()
                return None
        return ticket

    def release(self, ticket: dict | None) -> None:
        if ticket is None:
            return
        with self._cv:
            if ticket.get("granted") and not ticket.get("released"):
                ticket["released"] = True
                self._running = max(0, self._running - 1)
            ticket["done"] = True
            self._waiters = [item for item in self._waiters if not item["done"]]
            self._grant()
            self._cv.notify_all()

    def _grant(self) -> None:
        while self._running < self.max_running:
            pending = [item for item in self._waiters if not item["granted"] and not item["done"]]
            if not pending:
                return
            pending.sort(key=lambda item: (item["priority"], item["seq"]))
            chosen = pending[0]
            chosen["granted"] = True
            self._running += 1
            chosen["event"].set()


class OcrScheduler:
    def __init__(self, repo, gpu: GpuScheduler, settings) -> None:
        self.repo = repo
        self.gpu = gpu
        self.settings = settings
        self._cpu = threading.Semaphore(getattr(settings, "ocr_cpu_workers", 1) or 1)

    def submit(self, spec: dict, runner: Callable[[], Any]) -> dict:
        existing = self.repo.ocr_get_by_key(spec["dispatch_key"])
        if existing:
            return _ocr_receipt(existing, replayed=True)
        kind = spec["kind"]
        optional = kind != "FIRST_READ"
        limit = self.settings.ocr_optional_max_pending if optional else self.settings.ocr_first_max_pending
        if self.repo.ocr_pending_count("OPTIONAL" if optional else "FIRST_READ") >= limit:
            if optional:
                return _skipped_ocr(spec, "OCR_QUEUE_FULL")
            return _skipped_ocr(spec, "OCR_QUEUE_TIMEOUT")
        remaining_ms = spec.get("remaining_ms", 10_000)
        estimate = 800 if kind == "FIRST_READ" else 500
        reserve = 0 if spec.get("manual") else self.settings.commit_reserve_ms
        if remaining_ms < estimate + reserve:
            return _skipped_ocr(spec, "OCR_BUDGET_EXHAUSTED" if optional else "OCR_QUEUE_TIMEOUT")
        request_id = new_id()
        row = {
            "request_id": request_id,
            "dispatch_key": spec["dispatch_key"],
            "kind": kind,
            "task_id": spec["task_id"],
            "raw_image_id": spec.get("raw_image_id"),
            "label_id": spec.get("label_id"),
            "stage_id": spec["stage_id"],
            "stage_revision": spec["stage_revision"],
            "run_attempt": spec.get("run_attempt") or 0,
            "state": "QUEUED",
            "device": spec.get("device") or self.settings.ocr_device,
            "input_ref": spec.get("input_ref"),
            "enqueue_seq": self.repo.db.next_seq(),
            "queued_at": utc_now(),
            "deadline_at": spec.get("deadline_at"),
            "reason": None,
        }
        try:
            self.repo.ocr_insert(row)
        except Exception:
            existing = self.repo.ocr_get_by_key(spec["dispatch_key"])
            if existing:
                return _ocr_receipt(existing, replayed=True)
            raise
        started = _now()
        self.repo.ocr_update(request_id, state="RUNNING", model_started_at=utc_now())
        device = row["device"]
        inference_started = _now()
        try:
            if device == "gpu":
                timeout = max(0.05, remaining_ms / 1000)
                ticket = self.gpu.acquire(0 if kind == "FIRST_READ" else 1, timeout)
                if ticket is None:
                    self.repo.ocr_update(request_id, state="TIMED_OUT", reason="OCR_QUEUE_TIMEOUT", finished_at=utc_now(), queue_ms=_ms(started))
                    return _skipped_ocr(spec, "OCR_QUEUE_TIMEOUT", request_id=request_id)
                try:
                    value = runner()
                finally:
                    self.gpu.release(ticket)
            else:
                with self._cpu:
                    value = runner()
        except Exception as exc:
            self.repo.ocr_update(
                request_id,
                state="FAILED",
                reason="OCR_ENGINE_ERROR",
                finished_at=utc_now(),
                queue_ms=_ms(started, inference_started),
                inference_ms=_ms(inference_started),
            )
            return _skipped_ocr(spec, "OCR_ENGINE_ERROR", request_id=request_id, message=str(exc))
        queue_ms = _ms(started, inference_started)
        inference_ms = _ms(inference_started)
        self.repo.ocr_update(
            request_id,
            state="DONE",
            finished_at=utc_now(),
            queue_ms=queue_ms,
            inference_ms=inference_ms,
        )
        return {
            "request_id": request_id,
            "state": "DONE",
            "reason": None,
            "queue_ms": queue_ms,
            "inference_ms": inference_ms,
            "total_wait_ms": queue_ms + inference_ms,
            "device": device,
            "kind": kind,
            "raw_image_id": spec.get("raw_image_id"),
            "label_id": spec.get("label_id"),
            "replayed": False,
            "value": value,
        }


class VlmScheduler:
    def __init__(self, repo, gpu: GpuScheduler, settings) -> None:
        self.repo = repo
        self.gpu = gpu
        self.settings = settings

    def submit(self, spec: dict, runner: Callable[[], Any]) -> dict:
        active = self.repo.vlm_active(spec["task_id"], spec["raw_image_id"], spec.get("run_attempt") or 0)
        if active and active.get("model_started"):
            if active["purpose"] == spec["purpose"] and active["stage_revision"] == spec["stage_revision"] and active["state"] in {"QUEUED", "RUNNING"}:
                return _vlm_receipt(active, replayed=True)
            return _vlm_skip(spec, "VLM_IMAGE_QUOTA_USED", request_id=active["request_id"])
        if self.repo.vlm_pending_count() >= self.settings.vlm_queue_max_pending:
            return _vlm_skip(spec, "VLM_QUEUE_FULL")
        remaining = spec.get("remaining_ms", 10_000)
        if remaining < 400 + self.settings.commit_reserve_ms:
            return _vlm_skip(spec, "VLM_BUDGET_EXHAUSTED")
        request_id = new_id()
        self.repo.vlm_insert({
            "request_id": request_id,
            "task_id": spec["task_id"],
            "raw_image_id": spec["raw_image_id"],
            "run_attempt": spec.get("run_attempt") or 0,
            "purpose": spec["purpose"],
            "stage_id": spec["stage_id"],
            "stage_revision": spec["stage_revision"],
            "state": "QUEUED",
            "priority": spec.get("priority", 1),
            "enqueue_seq": self.repo.db.next_seq(),
            "quota_reserved": 1,
            "queued_at": utc_now(),
            "deadline_at": spec.get("deadline_at"),
            "reason": None,
        })
        started = _now()
        self.repo.vlm_update(request_id, state="RUNNING", model_started=1, model_started_at=utc_now())
        limit_s = min(self.settings.vlm_hard_limit_ms, int(spec.get("max_inference_ms") or self.settings.vlm_hard_limit_ms)) / 1000
        box: dict[str, Any] = {}
        done = threading.Event()

        def _run() -> None:
            ticket = self.gpu.acquire(2, limit_s)
            box["queue_done"] = _now()
            if ticket is None:
                box["error"] = "slot"
                done.set()
                return
            try:
                box["value"] = runner()
            except Exception as exc:
                box["exc"] = exc
            finally:
                self.gpu.release(ticket)
                done.set()

        threading.Thread(target=_run, daemon=True).start()
        finished = done.wait(limit_s)
        queue_ms = _ms(started, box.get("queue_done", _now()))
        if not finished or box.get("error") == "slot":
            reason = "VLM_TIMEOUT" if box.get("queue_done") else "VLM_BUDGET_EXHAUSTED"
            if box.get("error") == "slot":
                reason = "VLM_BUDGET_EXHAUSTED"
            self.repo.vlm_update(request_id, state="TIMED_OUT", reason=reason, finished_at=utc_now(), queue_ms=queue_ms)
            return _vlm_skip(spec, reason, request_id=request_id, queue_ms=queue_ms)
        if "exc" in box:
            self.repo.vlm_update(request_id, state="FAILED", reason="VLM_INVALID_OUTPUT", finished_at=utc_now(), queue_ms=queue_ms)
            return _vlm_skip(spec, "VLM_INVALID_OUTPUT", request_id=request_id, message=str(box["exc"]))
        inference_ms = _ms(box.get("queue_done", started))
        self.repo.vlm_update(
            request_id,
            state="DONE",
            finished_at=utc_now(),
            queue_ms=queue_ms,
            inference_ms=inference_ms,
        )
        return {
            "request_id": request_id,
            "state": "DONE",
            "reason": None,
            "queue_ms": queue_ms,
            "inference_ms": inference_ms,
            "total_wait_ms": queue_ms + inference_ms,
            "device": self.settings.vlm_device,
            "purpose": spec["purpose"],
            "raw_image_id": spec["raw_image_id"],
            "label_id": spec.get("label_id"),
            "replayed": False,
            "value": box.get("value"),
        }


def _load_manifest(settings) -> dict:
    path = settings.detector_manifest
    if not path.exists():
        return {"classes": ["supplier", "tpx"], "input_size": 640, "box_format": "cxcywh"}
    import json

    return json.loads(path.read_text(encoding="utf-8"))


def _letterbox_blob(image: np.ndarray, size: int):
    h, w = image.shape[:2]
    scale, pad_x, pad_y = letterbox_params(w, h, size)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, np.uint8)
    left, top = int(round(pad_x)), int(round(pad_y))
    canvas[top : top + new_h, left : left + new_w] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    blob = rgb.transpose(2, 0, 1)[None]
    return blob, scale, pad_x, pad_y


def _decode_yolo(output, manifest: dict, score_floor: float) -> list[dict]:
    arr = np.array(output)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim == 2 and arr.shape[0] < arr.shape[1]:
        arr = arr.T
    if arr.size == 0:
        return []
    box_format = manifest.get("box_format", "cxcywh")
    if arr.shape[1] == 6 and manifest.get("embedded_nms"):
        boxes = []
        for row in arr:
            if float(row[4]) < score_floor:
                continue
            boxes.append({"x1": float(row[0]), "y1": float(row[1]), "x2": float(row[2]), "y2": float(row[3]), "score": float(row[4]), "class_id": int(row[5])})
        return boxes
    class_scores = arr[:, 4:]
    class_ids = class_scores.argmax(axis=1)
    scores = class_scores.max(axis=1)
    keep = []
    for index, score in enumerate(scores):
        if float(score) < score_floor:
            continue
        if box_format == "xyxy":
            x1, y1, x2, y2 = [float(v) for v in arr[index, :4]]
        else:
            cx, cy, bw, bh = [float(v) for v in arr[index, :4]]
            x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
        keep.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "score": float(score), "class_id": int(class_ids[index])})
    keep.sort(key=lambda item: item["score"], reverse=True)
    return _nms(keep, float(manifest.get("iou_threshold", 0.5)))


def _nms(boxes: list[dict], iou_thr: float) -> list[dict]:
    selected = []
    for box in boxes:
        if all(box.get("class_id") != prev.get("class_id") or _iou(box, prev) < iou_thr for prev in selected):
            selected.append(box)
    return selected


def _iou(a: dict, b: dict) -> float:
    ix1, iy1 = max(a["x1"], b["x1"]), max(a["y1"], b["y1"])
    ix2, iy2 = min(a["x2"], b["x2"]), min(a["y2"], b["y2"])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a["x2"] - a["x1"]) * max(0.0, a["y2"] - a["y1"])
    area_b = max(0.0, b["x2"] - b["x1"]) * max(0.0, b["y2"] - b["y1"])
    return inter / (area_a + area_b - inter + 1e-6)


def _merge_codes(found: list[dict]) -> list[dict]:
    merged = []
    for code in found:
        twin = None
        for prev in merged:
            if prev["payload"] == code["payload"]:
                from mie.imaging.geometry import iou_quad

                if iou_quad(prev["quad_raw"], code["quad_raw"]) >= 0.8:
                    twin = prev
                    break
        if twin is None:
            merged.append(code)
    return merged


def _ocr_receipt(row: dict, replayed: bool) -> dict:
    queue_ms = row.get("queue_ms") or 0
    inference_ms = row.get("inference_ms") or 0
    return {
        "request_id": row["request_id"],
        "state": row["state"],
        "reason": row.get("reason"),
        "queue_ms": queue_ms,
        "inference_ms": inference_ms,
        "total_wait_ms": (queue_ms or 0) + (inference_ms or 0),
        "device": row.get("device"),
        "kind": row.get("kind"),
        "raw_image_id": row.get("raw_image_id"),
        "label_id": row.get("label_id"),
        "replayed": replayed,
        "value": None,
    }


def _skipped_ocr(spec: dict, reason: str, request_id: str | None = None, message: str | None = None) -> dict:
    return {
        "request_id": request_id,
        "state": "SKIPPED" if reason != "OCR_QUEUE_TIMEOUT" else "TIMED_OUT",
        "reason": reason,
        "queue_ms": 0,
        "inference_ms": None,
        "total_wait_ms": 0,
        "device": spec.get("device"),
        "kind": spec.get("kind"),
        "raw_image_id": spec.get("raw_image_id"),
        "label_id": spec.get("label_id"),
        "replayed": False,
        "value": None,
        "message": message,
    }


def _vlm_receipt(row: dict, replayed: bool) -> dict:
    return {
        "request_id": row["request_id"],
        "state": row["state"],
        "reason": row.get("reason"),
        "queue_ms": row.get("queue_ms") or 0,
        "inference_ms": row.get("inference_ms"),
        "total_wait_ms": (row.get("queue_ms") or 0) + (row.get("inference_ms") or 0),
        "device": "gpu",
        "purpose": row.get("purpose"),
        "raw_image_id": row.get("raw_image_id"),
        "replayed": replayed,
        "value": None,
    }


def _vlm_skip(spec, reason, request_id=None, queue_ms=0, message=None) -> dict:
    return {
        "request_id": request_id,
        "state": "TIMED_OUT" if reason == "VLM_TIMEOUT" else "SKIPPED",
        "reason": reason,
        "queue_ms": queue_ms,
        "inference_ms": None,
        "total_wait_ms": queue_ms,
        "device": "gpu",
        "purpose": spec.get("purpose"),
        "raw_image_id": spec.get("raw_image_id"),
        "label_id": spec.get("label_id"),
        "replayed": False,
        "value": None,
        "message": message,
    }


def _now() -> float:
    import time

    return time.perf_counter()


def _ms(start: float, end: float | None = None) -> int:
    import time

    return int(((end if end is not None else time.perf_counter()) - start) * 1000)


def _call_ocr_http(settings, roi_bgr: np.ndarray, roi_to_raw: list[float] | None) -> tuple[list[dict], list[dict]]:
    ok, encoded = cv2.imencode(".png", roi_bgr)
    if not ok:
        return [], [warning("OCR_ENGINE_ERROR", "OCR 输入图像编码失败")]
    url = settings.ocr_base_url.rstrip("/") + "/api/ocr"
    timeout = max(1.0, (getattr(settings, "demo_stage_budget_ms", 30_000) or 30_000) / 1000)
    try:
        response = _http_post(
            url,
            {"image_base64": base64.b64encode(encoded.tobytes()).decode("ascii")},
            timeout,
        )
        response.raise_for_status()
        body = response.json()
    except Exception as exc:
        return [], [warning("OCR_ENGINE_ERROR", f"OCR 服务调用失败: {exc}")]
    if not isinstance(body, dict) or not body.get("success"):
        message = body.get("error") if isinstance(body, dict) else None
        return [], [warning("OCR_ENGINE_ERROR", message or "OCR 服务返回失败")]
    blocks = []
    for index, line in enumerate(body.get("lines") or []):
        poly = [[float(point[0]), float(point[1])] for point in (line.get("bbox") or [])]
        reading = line.get("reading_order")
        blocks.append({
            "block_id": line.get("block_id") or f"B{index + 1}",
            "text": line.get("text") or "",
            "confidence": float(line.get("confidence") or 0),
            "polygon_roi": poly,
            "polygon_raw": apply_polygon(roi_to_raw, poly) if roi_to_raw else poly,
            "line_id": reading if isinstance(reading, int) else index,
            "column_id": 0,
        })
    return blocks, []


def _vlm_payload(settings, spec: dict) -> dict:
    import json

    image = spec.get("image_base64") or ""
    prompt = {
        "requested_fields": spec.get("requested_fields") or [],
        "image_width": spec.get("image_width"),
        "image_height": spec.get("image_height"),
        "ocr_blocks": spec.get("ocr_blocks") or [],
        "candidates": spec.get("candidates") or [],
        "instruction": "只根据当前供应商安全区域的图片和 OCR 原文逐字段作答。每个字段给出 value_raw、evidence_quote 和 polygon_roi。evidence_quote 必须是图上原文的连续片段。无法判断时不要输出该字段。不要使用订单期望值。",
        "response_schema": {"fields": [{"key": "", "value_raw": "", "evidence_quote": "", "polygon_roi": [[0, 0]], "role_basis": ""}]},
    }
    content = [{"type": "text", "text": json.dumps(prompt, ensure_ascii=False)}]
    if image:
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}})
    return {
        "model": settings.vlm_model,
        "temperature": 0,
        "messages": [{"role": "user", "content": content}],
    }


def _call_vlm_http(settings, spec: dict) -> tuple[list[dict], list[dict]]:
    import json

    if not spec.get("image_base64"):
        return [], [warning("VLM_IMAGE_MISSING", "字段补读没有安全区域图片，已取消调用")]
    timeout = min(2.0, max(0.2, (spec.get("max_inference_ms") or 2000) / 1000))
    try:
        response = _http_post(
            settings.vlm_base_url.rstrip("/") + "/v1/chat/completions",
            _vlm_payload(settings, spec),
            timeout,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        parsed = json.loads(_strip_json(content))
    except Exception as exc:
        return [], [warning("VLM_INVALID_OUTPUT", f"VLM 输出无法验收: {exc}")]
    fields = parsed.get("fields") if isinstance(parsed, dict) else None
    if not isinstance(fields, list):
        return [], [warning("VLM_INVALID_OUTPUT", "VLM 缺少 fields 数组")]
    accepted, notes = _accept_vlm_fields(fields, spec)
    return accepted, notes


def _strip_json(content: str) -> str:
    text = (content or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text[: text.rfind("```")]
    return text.strip()


def _accept_vlm_fields(fields: list, spec: dict) -> tuple[list[dict], list[dict]]:
    allowed = set(spec.get("requested_fields") or [])
    corpus = "\n".join(block.get("text") or "" for block in spec.get("ocr_blocks") or [])
    folded = corpus.lower()
    width = float(spec.get("image_width") or 0)
    height = float(spec.get("image_height") or 0)
    accepted = []
    notes = []
    seen = set()
    for field in fields:
        if not isinstance(field, dict):
            notes.append(warning("VLM_FIELD_REJECTED", "字段补读条目不是对象"))
            continue
        key = field.get("key")
        if key not in allowed or key in seen:
            notes.append(warning("VLM_FIELD_REJECTED", f"字段 {key} 不在本次请求或重复"))
            continue
        quote = (field.get("evidence_quote") or "").strip()
        polygon = field.get("polygon_roi")
        if not field.get("value_raw") or not quote or quote.lower() not in folded:
            notes.append(warning("VLM_FIELD_REJECTED", f"字段 {key} 缺少可回指的原文"))
            continue
        if not _polygon_inside(polygon, width, height):
            notes.append(warning("VLM_FIELD_REJECTED", f"字段 {key} 的位置超出安全区域"))
            continue
        seen.add(key)
        accepted.append({
            "key": key,
            "value_raw": field.get("value_raw"),
            "evidence_quote": quote,
            "polygon_roi": polygon,
            "role_basis": field.get("role_basis") or "VLM",
        })
    return accepted, notes


def _polygon_inside(polygon, width: float, height: float) -> bool:
    if not isinstance(polygon, list) or len(polygon) < 3 or width <= 0 or height <= 0:
        return False
    for point in polygon:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            return False
        x, y = float(point[0]), float(point[1])
        if x < -2 or y < -2 or x > width + 2 or y > height + 2:
            return False
    return True


_HTTP = None


def _http_post(url: str, payload: dict, timeout: float):
    global _HTTP
    import httpx

    if _HTTP is None:
        _HTTP = httpx.Client()
    return _HTTP.post(url, json=payload, timeout=timeout)
