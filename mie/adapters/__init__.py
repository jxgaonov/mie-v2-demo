from __future__ import annotations

import base64
import json
import math
import os
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np

from mie.domain.common import elapsed_ms, new_id, sha256_bytes, utc_now, warning
from mie.imaging.geometry import apply_polygon, invert_affine, letterbox_params, work_matrix
from mie.imaging.labels import canonical_class_names, canonical_role, merge_supplier_detection_boxes


class FixtureCatalog:
    """按原图 SHA-256 查找已登记脚本。没有登记的图片不会走夹具。"""

    def __init__(self) -> None:
        self.by_sha: dict[str, dict] = {}
        self._lock = threading.Lock()

    def register(self, sha256: str, script: dict) -> None:
        with self._lock:
            self.by_sha[sha256] = script

    def get(self, sha256: str | None) -> dict | None:
        if not sha256:
            return None
        return self.by_sha.get(sha256)


class Detector:
    def __init__(self, settings, catalog: FixtureCatalog) -> None:
        self.settings = settings
        self.catalog = catalog
        self.backend = "missing"
        self._session = None
        self._manifest: dict = {}
        self.model: dict = {}
        self.fault: dict | None = None
        self.calls = 0
        self._lock = threading.Lock()
        self._intra_op_threads = None
        if settings.engine_mode != "fixture":
            self._try_load()

    def model_public(self) -> dict:
        return dict(self.model)

    def _try_load(self) -> None:
        onnx_path, manifest_path = self.settings.detector_pair()
        if not onnx_path.exists():
            self.backend = "missing"
            self.fault = None
            return
        digest = sha256_bytes(onnx_path.read_bytes())
        manifest, error = _read_manifest(manifest_path)
        self.model = {"sha256": digest, "class_order_verified": False}
        if error:
            self.backend = "fault"
            self.fault = error
            return
        self._manifest = manifest
        classes = list(manifest["classes"])
        self.model.update({
            "model_id": manifest.get("model_id"),
            "sha256": digest,
            "classes": classes,
            "roles": canonical_class_names(classes),
            "input_size": int(manifest["input_size"]),
            "box_format": manifest["box_format"],
            "embedded_nms": bool(manifest["embedded_nms"]),
            "class_order_verified": False,
        })
        expected = (manifest.get("model_sha256") or "").strip().lower()
        if expected and expected != digest:
            self.backend = "fault"
            self.fault = {
                "code": "DETECTOR_MANIFEST_MISMATCH",
                "message": "检测清单的 model_sha256 与 ONNX 文件不一致",
            }
            return
        try:
            from mie.adapters.ort_session import (
                OnnxSessionOpenError,
                log_onnx_session_ready,
                open_onnx_inference_session,
            )

            options = detector_session_options()
            self._intra_op_threads = int(options.intra_op_num_threads)

            def _warmup(session) -> None:
                self._check_session(manifest, session=session)

            opened = open_onnx_inference_session(
                onnx_path,
                device_mode=getattr(self.settings, "detector_device", "cpu") or "cpu",
                cuda_device_id=int(getattr(self.settings, "onnx_cuda_device_id", 0) or 0),
                sess_options=options,
                model_kind="detector",
                warmup=_warmup,
            )
            self._session = opened.session
            log_onnx_session_ready(opened)
        except DetectorFault as exc:
            self._session = None
            self.backend = "fault"
            self.fault = {"code": exc.code, "message": exc.message}
            return
        except OnnxSessionOpenError as exc:
            self._session = None
            self.backend = "fault"
            self.fault = {"code": "DETECTOR_INIT_FAILED", "message": f"检测模型初始化失败: {exc}"}
            return
        except Exception as exc:
            self._session = None
            self.backend = "fault"
            self.fault = {"code": "DETECTOR_INIT_FAILED", "message": f"检测模型初始化失败: {exc}"}
            return
        meta_names = _class_names_from_session(self._session)
        if meta_names is not None and meta_names != classes:
            self._session = None
            self.backend = "fault"
            self.fault = {
                "code": "DETECTOR_MANIFEST_MISMATCH",
                "message": f"清单类别 {classes} 与模型元数据 {meta_names} 不一致",
            }
            return
        if meta_names is not None:
            self.model["class_order_verified"] = True
        self.backend = "onnx"
        self.fault = None

    def _check_session(self, manifest: dict, session=None) -> None:
        session = session or self._session
        size = int(manifest["input_size"])
        shape = session.get_inputs()[0].shape
        if len(shape) == 4:
            height, width = _static_dim(shape[2]), _static_dim(shape[3])
            if height and width and (height != size or width != size):
                raise DetectorFault("DETECTOR_MANIFEST_MISMATCH", f"清单输入尺寸 {size} 与模型输入 {height}×{width} 不一致")
        dummy = np.zeros((1, 3, size, size), np.float32)
        outputs = session.run(None, {session.get_inputs()[0].name: dummy})
        expected = 6 if manifest["embedded_nms"] else 4 + len(manifest["classes"])
        if _prediction_rows(outputs[0], expected) is None:
            raise DetectorFault(
                "DETECTOR_MANIFEST_MISMATCH",
                f"模型输出宽度不是 {expected}，与清单类别数 {len(manifest['classes'])} 不配套",
            )

    def detect(
        self,
        work_bgr: np.ndarray,
        raw_size: tuple[int, int],
        _sha256: str,
    ) -> tuple[list[dict], list[dict], dict]:
        self.calls += 1
        timings = _blank_detect_timings()
        timings["provider"] = self._provider()
        timings["intra_op_threads"] = self._intra_op_threads
        if self._manifest.get("input_size"):
            timings["input_size"] = int(self._manifest["input_size"])
        if self.fault:
            timings["skipped_reason"] = self.fault["code"]
            return [], [warning(self.fault["code"], self.fault["message"])], timings
        if self._session is None:
            timings["skipped_reason"] = "DETECTOR_MODEL_MISSING"
            return [], [warning("DETECTOR_MODEL_MISSING", "未找到 best.onnx，本图没有检测候选")], timings
        try:
            found = self._run_onnx(work_bgr, raw_size, timings)
        except DetectorFault as exc:
            timings["skipped_reason"] = exc.code
            return [], [warning(exc.code, exc.message)], timings
        if found:
            found = merge_supplier_detection_boxes(found, self._geometry_profile(), image_height=int(raw_size[1]))
        timings["candidate_count"] = len(found)
        timings["provider"] = self._provider()
        return found, [], timings

    def _geometry_profile(self) -> dict:
        cached = getattr(self, "_geometry_cache", None)
        if cached is not None:
            return cached
        try:
            cached = json.loads(self.settings.geometry_profile.read_text(encoding="utf-8"))
        except Exception:
            cached = {}
        self._geometry_cache = cached
        return cached

    def _provider(self) -> str:
        session = self._session
        if session is None:
            return self.backend
        try:
            providers = session.get_providers()
        except Exception:
            return self.backend
        return providers[0] if providers else self.backend

    def _run_onnx(self, work_bgr: np.ndarray, raw_size: tuple[int, int], timings: dict) -> list[dict]:
        size = int(self._manifest["input_size"])
        timings["input_size"] = size
        started = time.perf_counter()
        blob, scale, pad_x, pad_y = _letterbox_blob(work_bgr, size)
        timings["preprocess_ms"] = elapsed_ms(started)
        waited = time.perf_counter()
        self._lock.acquire()
        try:
            timings["inference_lock_wait_ms"] = elapsed_ms(waited)
            ran = time.perf_counter()
            outputs = self._session.run(None, {self._session.get_inputs()[0].name: blob})
            timings["session_run_ms"] = elapsed_ms(ran)
        finally:
            self._lock.release()
        started = time.perf_counter()
        expected = 6 if self._manifest.get("embedded_nms") else 4 + len(self._manifest["classes"])
        rows = _prediction_rows(outputs[0], expected)
        if rows is None:
            raise DetectorFault("DETECTOR_OUTPUT_INVALID", "检测输出宽度与清单类别数不一致")
        boxes = _decode_yolo(rows, self._manifest, self.settings.detect_score)
        work_h, work_w = work_bgr.shape[:2]
        raw_w, raw_h = raw_size
        matrix = work_matrix(work_w, work_h, raw_w, raw_h)
        classes = list(self._manifest["classes"])
        candidates = []
        for box in boxes[: self.settings.detect_max_candidates]:
            class_id = _exact_class_id(box["class_id"], len(classes))
            if class_id is None:
                raise DetectorFault("DETECTOR_OUTPUT_INVALID", "检测输出了清单范围外的类别 ID")
            x1 = (box["x1"] - pad_x) / scale
            y1 = (box["y1"] - pad_y) / scale
            x2 = (box["x2"] - pad_x) / scale
            y2 = (box["y2"] - pad_y) / scale
            work_poly = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
            raw_poly = apply_polygon(matrix, work_poly)
            name = classes[class_id]
            candidates.append({
                "role_hint": canonical_role(name),
                "score": box["score"],
                "polygon_raw": raw_poly,
                "polygon_work": work_poly,
                "class_name": name,
                "class_id": class_id,
            })
        timings["postprocess_ms"] = elapsed_ms(started)
        timings["candidate_count"] = len(candidates)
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

    @property
    def backend(self) -> str:
        return "zxing" if self._zxing is not None else "opencv-qr"

    def read(self, raw_bgr: np.ndarray, sha256: str, window: tuple[int, int, int, int] | None, *, enhance: bool = False) -> list[dict]:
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
            return merge_codes(found)
        left, top, right, bottom = window
        crop = raw_bgr[top:bottom, left:right]
        if enhance:
            crop = _enhance_code_window(crop)
        found.extend(self._decode_crop(crop, left, top))
        return merge_codes(found)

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
        value, _straight = detector.decode(crop, points)
        pts = points
        if not value:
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

    def read(
        self,
        roi_bgr: np.ndarray | None,
        sha256: str,
        roi_to_raw: list[float] | None,
        *,
        roi_png_bytes: bytes | None = None,
        request_id: str | None = None,
    ) -> tuple[list[dict], list[dict], dict]:
        self.calls += 1
        script = self.catalog.get(sha256)
        if script and script.get("ocr_blocks"):
            blocks = []
            for block in script["ocr_blocks"]:
                item = dict(block)
                item["polygon_roi"] = apply_polygon(invert_affine(roi_to_raw), block["polygon_raw"]) if roi_to_raw else block["polygon_raw"]
                blocks.append(item)
            return blocks, [warning("FIXTURE_OCR", "本图 OCR 原文来自夹具脚本")], {}
        if self.backend == "paddleocr-http":
            return _call_ocr_http(
                self.settings,
                roi_bgr,
                roi_to_raw,
                png_bytes=roi_png_bytes,
                request_id=request_id,
            )
        if self._ocr is None:
            return [], [warning("OCR_ENGINE_UNAVAILABLE", "未配置 OCR 地址，也未安装本地 PaddleOCR")], {}
        if roi_bgr is None:
            return [], [warning("OCR_ENGINE_ERROR", "本地 OCR 缺少输入图像")], {}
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
        return blocks, [], {}


class ParseqEngine:
    def __init__(self, catalog: FixtureCatalog, settings=None) -> None:
        self.catalog = catalog
        self.settings = settings
        self.ocr = None
        self.calls = 0
        self.base_url = (getattr(settings, "parseq_base_url", "") or "").strip()
        self.backend = "parseq-http" if self.base_url else "unavailable"

    def bind_ocr(self, ocr) -> None:
        self.ocr = ocr

    def read_lines(self, sha256: str, lines: list[dict]) -> tuple[list[dict], list[dict]]:
        self.calls += 1
        script = self.catalog.get(sha256) or {}
        if script.get("parseq"):
            return self._from_fixture(script, lines)
        if self.backend == "parseq-http":
            return _call_parseq_http(self.settings, lines)
        ocr_backend = getattr(self.ocr, "backend", "missing")
        if self.ocr is not None and ocr_backend not in {"", "missing"}:
            return self._from_ocr(lines)
        return [], [warning("PARSEQ_ENGINE_UNAVAILABLE", "未接入独立 PARSeq，本行无法重读")]

    def _from_fixture(self, script: dict, lines: list[dict]) -> tuple[list[dict], list[dict]]:
        override = script.get("parseq") or {}
        outputs = []
        for line in lines:
            text = override.get("batch_no") if line.get("key") == "batch_no" else None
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
                "backend": "fixture",
            })
        return outputs, [warning("FIXTURE_PARSEQ", "PARSeq 结果来自夹具脚本")]

    def _from_ocr(self, lines: list[dict]) -> tuple[list[dict], list[dict]]:
        outputs = []
        notes = []
        used = False
        for line in lines:
            image = line.get("image")
            if image is None or getattr(image, "size", 0) == 0:
                notes.append(warning("REGION_UNRESOLVED", "无法确定批次重读区域", label_id=line.get("label_id")))
                continue
            used = True
            blocks, block_notes, _read_timings = _ocr_read(self.ocr, image, "", None)
            notes.extend(block_notes or [])
            text = "".join((block.get("text") or "").strip() for block in blocks)
            score = min((float(block.get("confidence") or 0) for block in blocks), default=0.0)
            outputs.append({
                "line_id": line.get("line_id"),
                "label_id": line.get("label_id"),
                "text": text,
                "engine_score": score,
                "polygon_raw": line.get("polygon_raw"),
                "source_block_ids": line.get("block_ids") or [],
                "key": line.get("key") or "batch_no",
                "backend": self.ocr.backend,
                "reason": None if text else "PARSEQ_EMPTY",
            })
        if used:
            notes.append(warning("OCR_REGION_REREAD", "PARSeq 未部署，本行使用局部 OCR 重读"))
        elif not notes:
            notes.append(warning("PARSEQ_ENGINE_UNAVAILABLE", "未接入独立 PARSeq，也没有可重读的局部图像"))
        return outputs, notes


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
        self.work_images = WorkImageCache()
        self.codes = CodeReader(self.catalog)
        self.ocr = OcrEngine(self.catalog, settings)
        self.parseq = ParseqEngine(self.catalog, settings)
        self.parseq.bind_ocr(self.ocr)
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
        ok = event.wait(max(0.0, timeout))
        with self._cv:
            granted = bool(ticket["granted"])
            if not ok or not granted:
                if granted and not ticket.get("released"):
                    ticket["released"] = True
                    self._running = max(0, self._running - 1)
                ticket["done"] = True
                self._waiters = [item for item in self._waiters if not item["done"]]
                self._grant()
                self._cv.notify_all()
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
        dispatch_db_ms = 0
        insert_started = _now()
        try:
            self.repo.ocr_insert(row)
        except Exception:
            existing = self.repo.ocr_get_by_key(spec["dispatch_key"])
            if existing:
                return _ocr_receipt(existing, replayed=True)
            raise
        dispatch_db_ms += _ms(insert_started)
        spec["request_id"] = request_id
        device = row["device"]
        slot_wait_started = _now()
        call_started: float | None = None
        value: Any = None
        ticket = None
        try:
            if device == "gpu":
                timeout = max(0.05, remaining_ms / 1000)
                ticket = self.gpu.acquire(0 if kind == "FIRST_READ" else 1, timeout)
                scheduler_wait_ms = _ms(slot_wait_started)
                if ticket is None:
                    update_started = _now()
                    self.repo.ocr_update(
                        request_id,
                        state="TIMED_OUT",
                        reason="OCR_QUEUE_TIMEOUT",
                        finished_at=utc_now(),
                        queue_ms=scheduler_wait_ms,
                        inference_ms=0,
                    )
                    dispatch_db_ms += _ms(update_started)
                    return _ocr_finish_skip(
                        spec,
                        "OCR_QUEUE_TIMEOUT",
                        request_id=request_id,
                        scheduler_wait_ms=scheduler_wait_ms,
                        dispatch_db_ms=dispatch_db_ms,
                    )
                update_started = _now()
                self.repo.ocr_update(request_id, state="RUNNING", model_started_at=utc_now())
                dispatch_db_ms += _ms(update_started)
                call_started = _now()
                value = runner()
            else:
                with self._cpu:
                    scheduler_wait_ms = _ms(slot_wait_started)
                    update_started = _now()
                    self.repo.ocr_update(request_id, state="RUNNING", model_started_at=utc_now())
                    dispatch_db_ms += _ms(update_started)
                    call_started = _now()
                    value = runner()
        except Exception as exc:
            scheduler_wait_ms = _ms(slot_wait_started, call_started) if call_started else _ms(slot_wait_started)
            ocr_call_ms = _ms(call_started) if call_started else 0
            update_started = _now()
            self.repo.ocr_update(
                request_id,
                state="FAILED",
                reason="OCR_ENGINE_ERROR",
                finished_at=utc_now(),
                queue_ms=scheduler_wait_ms,
                inference_ms=ocr_call_ms,
            )
            dispatch_db_ms += _ms(update_started)
            return _ocr_finish_skip(
                spec,
                "OCR_ENGINE_ERROR",
                request_id=request_id,
                message=str(exc),
                scheduler_wait_ms=scheduler_wait_ms,
                ocr_call_ms=ocr_call_ms,
                dispatch_db_ms=dispatch_db_ms,
            )
        finally:
            if ticket is not None:
                self.gpu.release(ticket)
        scheduler_wait_ms = _ms(slot_wait_started, call_started) if call_started else _ms(slot_wait_started)
        ocr_call_ms = _ms(call_started) if call_started else 0
        update_started = _now()
        self.repo.ocr_update(
            request_id,
            state="DONE",
            finished_at=utc_now(),
            queue_ms=scheduler_wait_ms,
            inference_ms=ocr_call_ms,
        )
        dispatch_db_ms += _ms(update_started)
        call_timings_ms = None
        if isinstance(value, dict):
            call_timings_ms = value.get("timings_ms")
        return _ocr_finish_done(
            request_id=request_id,
            spec=spec,
            device=device,
            kind=kind,
            scheduler_wait_ms=scheduler_wait_ms,
            ocr_call_ms=ocr_call_ms,
            dispatch_db_ms=dispatch_db_ms,
            call_timings_ms=call_timings_ms,
            value=value,
        )


class VlmCallError(Exception):
    """字段补读在发出请求之后失败。调度按 code 区分超时和故障。"""

    def __init__(self, code: str, message: str, *, http_status: int | None = None, phase: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.http_status = http_status
        self.phase = phase


class VlmScheduler:
    def __init__(self, repo, gpu: GpuScheduler, settings) -> None:
        self.repo = repo
        self.gpu = gpu
        self.settings = settings

    def submit(self, spec: dict, runner: Callable[[], Any]) -> dict:
        reserve_s = getattr(self.settings, "commit_reserve_ms", 70) / 1000
        now = _now()
        deadline = spec.get("deadline_perf")
        if not isinstance(deadline, (int, float)):
            deadline = now + max(0, int(spec.get("remaining_ms", 10_000))) / 1000
        if deadline - now <= reserve_s + 0.05:
            return _vlm_skip(spec, "VLM_BUDGET_EXHAUSTED", attempts=0)
        request_id = new_id()
        reserved = self.repo.vlm_reserve(
            {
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
            },
            int(getattr(self.settings, "vlm_queue_max_pending", 4) or 4),
        )
        if reserved["status"] == "full":
            return _vlm_skip(spec, "VLM_QUEUE_FULL", attempts=0)
        if reserved["status"] == "exists":
            active = reserved.get("row") or {}
            if (
                active.get("purpose") == spec["purpose"]
                and active.get("stage_revision") == spec["stage_revision"]
                and active.get("state") in {"QUEUED", "RUNNING"}
            ):
                return _vlm_receipt(active, replayed=True)
            return _vlm_skip(spec, "VLM_IMAGE_QUOTA_USED", request_id=active.get("request_id"), attempts=0)
        started = _now()
        box: dict[str, Any] = {}
        done = threading.Event()
        cancel = threading.Event()
        call_box = spec.get("call_box") if isinstance(spec.get("call_box"), dict) else None

        def _run() -> None:
            wait_s = max(0.0, deadline - _now() - reserve_s)
            ticket = self.gpu.acquire(2, wait_s)
            box["queue_done"] = _now()
            if ticket is None:
                box["error"] = "queue"
                done.set()
                return
            try:
                call_budget = deadline - _now() - reserve_s
                if call_budget < 0.05:
                    box["error"] = "budget"
                    return
                if not self.repo.vlm_settle(
                    request_id,
                    state="RUNNING",
                    model_started=1,
                    model_started_at=utc_now(),
                ):
                    box["error"] = "closed"
                    return
                box["started_call"] = True
                if call_box is not None:
                    call_box["budget_ms"] = int(call_budget * 1000)
                    call_box["cancel"] = cancel
                try:
                    box["value"] = runner()
                except VlmCallError as exc:
                    box["call_error"] = exc
                except Exception as exc:
                    box["call_error"] = VlmCallError("VLM_CALL_FAILED", str(exc), phase="call")
            finally:
                self.gpu.release(ticket)
                try:
                    self._settle_worker(request_id, box, started)
                finally:
                    done.set()

        threading.Thread(target=_run, daemon=True).start()
        finished = done.wait(max(0.0, deadline - _now()))
        total_wait_ms = _ms(started)
        queue_ms = _ms(started, box.get("queue_done", _now()))
        if not finished or box.get("error") in {"queue", "budget", "closed"}:
            cancel.set()
            if not finished:
                self.repo.vlm_mark_timeout(
                    request_id,
                    finished_at=utc_now(),
                    queue_ms=queue_ms,
                    total_wait_ms=total_wait_ms,
                )
                reason = "VLM_TIMEOUT" if box.get("started_call") else "VLM_QUEUE_TIMEOUT"
            else:
                reason = "VLM_BUDGET_EXHAUSTED" if box.get("error") == "budget" else "VLM_QUEUE_TIMEOUT"
                self.repo.vlm_mark_timeout(
                    request_id,
                    state="SKIPPED" if reason == "VLM_BUDGET_EXHAUSTED" else "TIMED_OUT",
                    reason=reason,
                    finished_at=utc_now(),
                    queue_ms=queue_ms,
                    total_wait_ms=total_wait_ms,
                )
            return _vlm_result(
                spec,
                request_id,
                "TIMED_OUT" if reason != "VLM_BUDGET_EXHAUSTED" else "SKIPPED",
                reason,
                queue_ms=queue_ms,
                total_wait_ms=total_wait_ms,
                attempts=0 if not box.get("started_call") else 1,
            )
        error = box.get("call_error")
        if isinstance(error, VlmCallError):
            state = "TIMED_OUT" if error.code == "VLM_TIMEOUT" else "FAILED"
            return _vlm_result(
                spec,
                request_id,
                state,
                error.code,
                queue_ms=queue_ms,
                inference_ms=_ms(box.get("queue_done", started)),
                total_wait_ms=total_wait_ms,
                message=str(error),
                http_status=error.http_status,
                phase=error.phase,
                attempts=1,
            )
        inference_ms = _ms(box.get("queue_done", started))
        return _vlm_result(
            spec,
            request_id,
            "DONE",
            None,
            queue_ms=queue_ms,
            inference_ms=inference_ms,
            total_wait_ms=queue_ms + inference_ms,
            value=box.get("value"),
            attempts=1,
        )

    def _settle_worker(self, request_id: str, box: dict, started: float) -> None:
        if box.get("error") or box.get("settled"):
            return
        error = box.get("call_error")
        queue_ms = _ms(started, box.get("queue_done", started))
        inference_ms = _ms(box.get("queue_done", started))
        if isinstance(error, VlmCallError):
            state = "TIMED_OUT" if error.code == "VLM_TIMEOUT" else "FAILED"
            box["settled"] = self.repo.vlm_settle(
                request_id,
                state=state,
                reason=error.code,
                finished_at=utc_now(),
                queue_ms=queue_ms,
                inference_ms=inference_ms,
                total_wait_ms=_ms(started),
                phase=error.phase,
                http_status=error.http_status,
            )
            return
        if "value" not in box:
            return
        box["settled"] = self.repo.vlm_settle(
            request_id,
            state="DONE",
            finished_at=utc_now(),
            queue_ms=queue_ms,
            inference_ms=inference_ms,
            total_wait_ms=_ms(started),
        )


class DetectorFault(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _read_manifest(path) -> tuple[dict | None, dict | None]:
    if not path.exists():
        return None, {"code": "DETECTOR_MANIFEST_INVALID", "message": "检测清单不存在，不能按默认两类继续检测"}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None, {"code": "DETECTOR_MANIFEST_INVALID", "message": "检测清单无法解析"}
    if not isinstance(data, dict):
        return None, {"code": "DETECTOR_MANIFEST_INVALID", "message": "检测清单不是对象"}
    error = _validate_manifest(data)
    if error:
        return None, error
    return data, None


def _validate_manifest(data: dict) -> dict | None:
    classes = data.get("classes")
    if not isinstance(classes, list) or not classes:
        return {"code": "DETECTOR_MANIFEST_INVALID", "message": "检测清单缺少有序类别"}
    seen = set()
    for name in classes:
        if not isinstance(name, str) or canonical_role(name) is None or name in seen:
            return {"code": "DETECTOR_MANIFEST_INVALID", "message": f"检测清单类别不合法或重复: {name}"}
        seen.add(name)
    size = _whole_number(data.get("input_size"))
    if size is None or size < 32:
        return {"code": "DETECTOR_MANIFEST_INVALID", "message": "检测清单缺少合法的 input_size"}
    if data.get("box_format") not in {"cxcywh", "xyxy"}:
        return {"code": "DETECTOR_MANIFEST_INVALID", "message": "检测清单的 box_format 只能是 cxcywh 或 xyxy"}
    if not isinstance(data.get("embedded_nms"), bool):
        return {"code": "DETECTOR_MANIFEST_INVALID", "message": "检测清单缺少 embedded_nms"}
    digest = data.get("model_sha256")
    if digest is not None and (not isinstance(digest, str) or not digest.strip()):
        return {"code": "DETECTOR_MANIFEST_INVALID", "message": "检测清单的 model_sha256 无效"}
    data["input_size"] = size
    return None


def _whole_number(value) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _static_dim(value) -> int | None:
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return _whole_number(value)


def _class_names_from_session(session) -> list[str] | None:
    meta = getattr(session.get_modelmeta(), "custom_metadata_map", None) or {}
    return _parse_class_names(meta.get("names"))


def _parse_class_names(raw) -> list[str] | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        value = json.loads(raw)
    except Exception:
        try:
            import ast

            value = ast.literal_eval(raw)
        except Exception:
            return None
    if isinstance(value, list) and value and all(isinstance(item, str) for item in value):
        return [str(item) for item in value]
    if isinstance(value, dict) and value:
        try:
            return [str(value[key]) for key in sorted(value, key=lambda item: int(item))]
        except Exception:
            return None
    return None


def _prediction_rows(output, width: int):
    arr = np.array(output)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        return None
    if arr.shape[1] == width:
        return arr
    if arr.shape[0] == width:
        return arr.T
    return None


def _exact_class_id(value, count: int) -> int | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    rounded = int(round(number))
    if abs(number - rounded) > 1e-3 or rounded < 0 or rounded >= count:
        return None
    return rounded


def _enhance_code_window(crop: np.ndarray) -> np.ndarray:
    if crop.size == 0:
        return crop
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    tile = max(1, min(8, height, width))
    equalized = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(tile, tile)).apply(gray)
    return cv2.cvtColor(equalized, cv2.COLOR_GRAY2BGR)


def detector_thread_count() -> int:
    """单张检测用有限的 CPU 线程，避免占满核心后和同进程的其他计算抢时间。"""
    return max(1, min(4, os.cpu_count() or 1))


def detector_session_options():
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = detector_thread_count()
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return options


class WorkImageCache:
    """只保留当前任务的工作图。换任务或进程重启后，检测改从磁盘解码。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._task_id: str | None = None
        self._images: dict[str, np.ndarray] = {}

    def put(self, task_id: str, asset_id: str, image: np.ndarray) -> None:
        kept = np.array(image, copy=True)
        kept.setflags(write=False)
        with self._lock:
            if task_id != self._task_id:
                self._images = {}
                self._task_id = task_id
            self._images[asset_id] = kept

    def get(self, task_id: str, asset_id: str) -> np.ndarray | None:
        with self._lock:
            if task_id != self._task_id:
                return None
            return self._images.get(asset_id)


def _blank_detect_timings() -> dict:
    return {
        "work_read_ms": None,
        "work_read_branch": None,
        "preprocess_ms": None,
        "inference_lock_wait_ms": None,
        "session_run_ms": None,
        "postprocess_ms": None,
        "provider": None,
        "intra_op_threads": None,
        "input_size": None,
        "candidate_count": 0,
        "skipped_reason": None,
    }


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


def _decode_yolo(arr: np.ndarray, manifest: dict, score_floor: float) -> list[dict]:
    if arr.size == 0:
        return []
    box_format = manifest.get("box_format", "cxcywh")
    if manifest.get("embedded_nms"):
        boxes = []
        for row in arr:
            score = float(row[4])
            if score < score_floor:
                continue
            boxes.append({
                "x1": float(row[0]),
                "y1": float(row[1]),
                "x2": float(row[2]),
                "y2": float(row[3]),
                "score": score,
                "class_id": float(row[5]),
            })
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


def merge_codes(found: list[dict]) -> list[dict]:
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
        "scheduler_wait_ms": queue_ms,
        "ocr_call_ms": inference_ms,
        "total_wait_ms": (queue_ms or 0) + (inference_ms or 0),
        "device": row.get("device"),
        "kind": row.get("kind"),
        "raw_image_id": row.get("raw_image_id"),
        "label_id": row.get("label_id"),
        "input_ref": row.get("input_ref"),
        "stage_revision": row.get("stage_revision"),
        "replayed": replayed,
        "value": None,
        "timings_ms": {
            "scheduler_wait_ms": queue_ms,
            "ocr_call_ms": inference_ms,
            "dispatch_db_ms": None,
        },
    }


def _ocr_finish_done(
    *,
    request_id: str,
    spec: dict,
    device: str,
    kind: str,
    scheduler_wait_ms: int,
    ocr_call_ms: int,
    dispatch_db_ms: int,
    call_timings_ms: dict | None,
    value: Any,
) -> dict:
    timings_ms = {
        "scheduler_wait_ms": scheduler_wait_ms,
        "ocr_call_ms": ocr_call_ms,
        "dispatch_db_ms": dispatch_db_ms,
    }
    if call_timings_ms:
        timings_ms["http"] = call_timings_ms
    return {
        "request_id": request_id,
        "state": "DONE",
        "reason": None,
        "queue_ms": scheduler_wait_ms,
        "inference_ms": ocr_call_ms,
        "scheduler_wait_ms": scheduler_wait_ms,
        "ocr_call_ms": ocr_call_ms,
        "total_wait_ms": scheduler_wait_ms + ocr_call_ms,
        "device": device,
        "kind": kind,
        "raw_image_id": spec.get("raw_image_id"),
        "label_id": spec.get("label_id"),
        "input_ref": spec.get("input_ref"),
        "stage_revision": spec.get("stage_revision"),
        "replayed": False,
        "timings_ms": timings_ms,
        "value": value,
    }


def _ocr_finish_skip(
    spec: dict,
    reason: str,
    *,
    request_id: str | None = None,
    message: str | None = None,
    scheduler_wait_ms: int = 0,
    ocr_call_ms: int | None = None,
    dispatch_db_ms: int | None = None,
) -> dict:
    return {
        "request_id": request_id,
        "state": "SKIPPED" if reason != "OCR_QUEUE_TIMEOUT" else "TIMED_OUT",
        "reason": reason,
        "queue_ms": scheduler_wait_ms,
        "inference_ms": ocr_call_ms,
        "scheduler_wait_ms": scheduler_wait_ms,
        "ocr_call_ms": ocr_call_ms,
        "total_wait_ms": scheduler_wait_ms + (ocr_call_ms or 0),
        "device": spec.get("device"),
        "kind": spec.get("kind"),
        "raw_image_id": spec.get("raw_image_id"),
        "label_id": spec.get("label_id"),
        "input_ref": spec.get("input_ref"),
        "stage_revision": spec.get("stage_revision"),
        "replayed": False,
        "value": None,
        "message": message,
        "timings_ms": {
            "scheduler_wait_ms": scheduler_wait_ms,
            "ocr_call_ms": ocr_call_ms,
            "dispatch_db_ms": dispatch_db_ms,
        },
    }


def _skipped_ocr(spec: dict, reason: str, request_id: str | None = None, message: str | None = None) -> dict:
    return _ocr_finish_skip(spec, reason, request_id=request_id, message=message)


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


def _vlm_skip(spec, reason, request_id=None, queue_ms=0, message=None, attempts=0) -> dict:
    return _vlm_result(
        spec,
        request_id,
        "TIMED_OUT" if reason in {"VLM_TIMEOUT", "VLM_QUEUE_TIMEOUT"} else "SKIPPED",
        reason,
        queue_ms=queue_ms,
        total_wait_ms=queue_ms,
        message=message,
        attempts=attempts,
    )


def _vlm_result(
    spec,
    request_id,
    state,
    reason,
    *,
    queue_ms=0,
    inference_ms=None,
    total_wait_ms=0,
    value=None,
    message=None,
    http_status=None,
    phase=None,
    attempts=0,
) -> dict:
    return {
        "request_id": request_id,
        "state": state,
        "reason": reason,
        "queue_ms": queue_ms,
        "inference_ms": inference_ms,
        "total_wait_ms": total_wait_ms,
        "device": "gpu",
        "purpose": spec.get("purpose"),
        "raw_image_id": spec.get("raw_image_id"),
        "label_id": spec.get("label_id"),
        "replayed": False,
        "value": value,
        "message": message,
        "http_status": http_status,
        "phase": phase,
        "attempts": attempts,
    }


def canonicalize_ocr_blocks(blocks: list[dict], *, label_id: str, stage_revision: int = 1) -> list[dict]:
    """为标签内 OCR 块分配稳定唯一的内部 block_id，保留服务侧编号便于排查。"""
    counts: dict[str, int] = {}
    stamped = f"{label_id}:r{stage_revision}"
    out: list[dict] = []
    for index, block in enumerate(blocks or []):
        item = dict(block)
        external = str(item.get("source_block_id") or item.get("block_id") or f"B{index + 1}")
        item["source_block_id"] = external
        seen = counts.get(external, 0)
        counts[external] = seen + 1
        suffix = f"#{seen}" if seen else ""
        item["block_id"] = f"{stamped}:{external}{suffix}"
        out.append(item)
    return out


def _ocr_read(engine, *args, **kwargs) -> tuple[list[dict], list[dict], dict]:
    out = engine.read(*args, **kwargs)
    if len(out) == 2:
        return out[0], out[1], {}
    return out


def _now() -> float:
    import time

    return time.perf_counter()


def _ms(start: float, end: float | None = None) -> int:
    import time

    return int(((end if end is not None else time.perf_counter()) - start) * 1000)


def _optional_timing_ms(value: Any) -> float | None:
    """非负有限毫秒数；用于透传 OCR 服务端计数字段。"""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number < 0:
        return None
    return round(number, 1)


def _ocr_http_json_only_response(response) -> bool:
    try:
        body = response.json()
    except Exception:
        return False
    if not isinstance(body, dict):
        return False
    error = f"{body.get('error_code') or ''} {body.get('error') or ''}".lower()
    return "json" in error or "image_base64" in error


def _ocr_http_transport(settings) -> str:
    mode = (getattr(settings, "ocr_http_transport", None) or "binary").strip().lower()
    return mode if mode in {"binary", "json"} else "binary"


def _ocr_http_image_media_type(input_format: str) -> str:
    if input_format == "png":
        return "image/png"
    return "image/jpeg"


def _ocr_http_jpeg_quality(settings) -> int:
    try:
        quality = int(getattr(settings, "ocr_http_jpeg_quality", 0) or 0)
    except (TypeError, ValueError):
        return 0
    return max(0, min(100, quality))


def _encode_ocr_http_image(
    settings,
    roi_bgr: np.ndarray | None,
    png_bytes: bytes | None,
) -> tuple[bytes | None, dict[str, Any], list[dict]]:
    timings: dict[str, Any] = {}
    quality = _ocr_http_jpeg_quality(settings)
    if quality <= 0:
        encoded: bytes | None = png_bytes
        if encoded is None:
            if roi_bgr is None:
                return None, timings, [warning("OCR_ENGINE_ERROR", "OCR 缺少输入图像")]
            encode_started = _now()
            ok, encoded_arr = cv2.imencode(".png", roi_bgr)
            timings["png_encode_ms"] = _ms(encode_started)
            if not ok:
                return None, timings, [warning("OCR_ENGINE_ERROR", "OCR 输入图像编码失败")]
            encoded = encoded_arr.tobytes()
        else:
            timings["png_encode_ms"] = 0
        timings["input_format"] = "png"
        return encoded, timings, []

    timings["png_encode_ms"] = 0
    bgr = roi_bgr
    if bgr is None:
        if not png_bytes:
            return None, timings, [warning("OCR_ENGINE_ERROR", "OCR 缺少输入图像")]
        decode_started = _now()
        buf = np.frombuffer(png_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        timings["roi_decode_ms"] = _ms(decode_started)
        if bgr is None:
            return None, timings, [warning("OCR_ENGINE_ERROR", "OCR ROI 解码失败")]
    encode_started = _now()
    ok, encoded_arr = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    timings["jpeg_encode_ms"] = _ms(encode_started)
    if not ok:
        return None, timings, [warning("OCR_ENGINE_ERROR", "OCR JPEG 编码失败")]
    timings["input_format"] = "jpeg"
    timings["jpeg_quality"] = quality
    return encoded_arr.tobytes(), timings, []


def _merge_ocr_server_timings(timings: dict[str, Any], body: dict | None) -> None:
    if not isinstance(body, dict):
        return
    server = body.get("timings_ms")
    if not isinstance(server, dict):
        return
    decode_ms = _optional_timing_ms(server.get("decode_ms"))
    predict_ms = _optional_timing_ms(server.get("predict_and_convert_ms"))
    if decode_ms is not None:
        timings["server_decode_ms"] = decode_ms
    if predict_ms is not None:
        timings["server_predict_and_convert_ms"] = predict_ms


def _call_parseq_http(settings, lines: list[dict]) -> tuple[list[dict], list[dict]]:
    regions = []
    for line in lines:
        image = line.get("image")
        if image is None or getattr(image, "size", 0) == 0:
            continue
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            continue
        regions.append({
            "line_id": line.get("line_id"),
            "label_id": line.get("label_id"),
            "image_base64": base64.b64encode(encoded.tobytes()).decode("ascii"),
        })
    if not regions:
        return [], [warning("REGION_UNRESOLVED", "没有可送重读的安全区域")]
    timeout = 2.0
    try:
        response = _http_post(settings.parseq_base_url.rstrip("/") + "/recognize", {"regions": regions}, timeout)
        response.raise_for_status()
        body = response.json()
    except Exception as exc:
        return [], [warning("PARSEQ_TIMEOUT", f"PARSeq 调用失败: {exc}")]
    results = body.get("results") if isinstance(body, dict) else None
    if not isinstance(results, list):
        return [], [warning("PARSEQ_EMPTY", "PARSeq 没有返回结果")]
    by_line = {line.get("line_id"): line for line in lines}
    outputs = []
    for item in results:
        if not isinstance(item, dict):
            continue
        line = by_line.get(item.get("line_id")) or {}
        text = item.get("text") or ""
        try:
            score = float(item.get("score") or 0)
        except (TypeError, ValueError):
            score = 0.0
        outputs.append({
            "line_id": item.get("line_id"),
            "label_id": line.get("label_id"),
            "text": text,
            "engine_score": score,
            "polygon_raw": line.get("polygon_raw"),
            "source_block_ids": line.get("block_ids") or [],
            "key": "batch_no",
            "backend": "parseq-http",
            "reason": None if text else "PARSEQ_EMPTY",
        })
    if not outputs:
        return [], [warning("PARSEQ_EMPTY", "PARSeq 没有返回文字")]
    return outputs, []


def _call_ocr_http(
    settings,
    roi_bgr: np.ndarray | None,
    roi_to_raw: list[float] | None,
    *,
    png_bytes: bytes | None = None,
    request_id: str | None = None,
) -> tuple[list[dict], list[dict], dict]:
    timings: dict[str, Any] = {}
    encoded, encode_timings, encode_notes = _encode_ocr_http_image(settings, roi_bgr, png_bytes)
    timings.update(encode_timings)
    if encode_notes:
        return [], encode_notes, timings
    assert encoded is not None
    timings["input_bytes"] = len(encoded)
    url = settings.ocr_base_url.rstrip("/") + "/api/ocr"
    timeout = max(1.0, (getattr(settings, "demo_stage_budget_ms", 30_000) or 30_000) / 1000)
    transport = _ocr_http_transport(settings)
    timings["http_transport"] = transport
    header_map: dict[str, str] = {}
    if request_id:
        header_map["X-Request-ID"] = request_id
    http_started = _now()
    body: Any = None
    try:
        response = None
        if transport == "binary":
            timings["base64_pack_ms"] = 0
            media_type = _ocr_http_image_media_type(str(timings.get("input_format") or "jpeg"))
            header_map["Content-Type"] = media_type
            response = _http_post_bytes(url, encoded, timeout, headers=header_map or None)
            if response.status_code in {400, 415} and _ocr_http_json_only_response(response):
                retry_started = _now()
                pack_started = _now()
                payload = {"image_base64": base64.b64encode(encoded).decode("ascii")}
                timings["base64_pack_ms"] = _ms(pack_started)
                retry_headers = {k: v for k, v in header_map.items() if k.lower() != "content-type"}
                response = _http_post_json(url, payload, timeout, headers=retry_headers or None)
                timings["http_transport"] = "json"
                timings["http_transport_fallback"] = True
                timings["http_roundtrip_ms"] = _ms(http_started)
                timings["http_binary_retry_ms"] = _ms(retry_started)
        if response is None:
            pack_started = _now()
            payload = {"image_base64": base64.b64encode(encoded).decode("ascii")}
            timings["base64_pack_ms"] = _ms(pack_started)
            response = _http_post_json(url, payload, timeout, headers=header_map or None)
        timings["http_roundtrip_ms"] = _ms(http_started)
        parse_started = _now()
        body = response.json()
        timings["json_parse_ms"] = _ms(parse_started)
        _merge_ocr_server_timings(timings, body if isinstance(body, dict) else None)
        response.raise_for_status()
    except Exception as exc:
        timings.setdefault("http_roundtrip_ms", _ms(http_started))
        timings["http_ok"] = False
        return [], [warning("OCR_ENGINE_ERROR", f"OCR 服务调用失败: {exc}")], timings
    if not isinstance(body, dict) or not body.get("success"):
        timings["http_ok"] = False
        message = body.get("error") if isinstance(body, dict) else None
        return [], [warning("OCR_ENGINE_ERROR", message or "OCR 服务返回失败")], timings
    timings["http_ok"] = True
    convert_started = _now()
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
    timings["coord_convert_ms"] = _ms(convert_started)
    return blocks, [], timings


def _vlm_payload(settings, spec: dict) -> dict:
    import json

    from mie.adapters.vlm_prompt import build_vlm_prompt, prompt_version_of

    image = spec.get("image_base64") or ""
    body = dict(spec)
    body["prompt_version"] = prompt_version_of(spec, settings)
    prompt = build_vlm_prompt(body)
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
    budget_ms = spec.get("call_budget_ms")
    if budget_ms is None:
        budget_ms = spec.get("max_inference_ms")
    try:
        budget_ms = None if budget_ms is None else int(budget_ms)
    except (TypeError, ValueError):
        budget_ms = None
    timeout = None if budget_ms is None else max(0.2, budget_ms / 1000)
    try:
        response = _post_vlm(
            settings.vlm_base_url.rstrip("/") + "/v1/chat/completions",
            _vlm_payload(settings, spec),
            timeout,
            spec.get("cancel"),
        )
        response.raise_for_status()
        choice = response.json()["choices"][0]
        if choice.get("finish_reason") == "length":
            raise VlmCallError("VLM_TRUNCATED", "VLM 输出被截断", phase="read")
        content = choice["message"]["content"]
        parsed = json.loads(_strip_json(content))
    except VlmCallError:
        raise
    except Exception as exc:
        raise _vlm_transport_error(exc) from exc
    fields = parsed.get("fields") if isinstance(parsed, dict) else None
    if not isinstance(fields, list):
        raise VlmCallError("VLM_INVALID_OUTPUT", "VLM 缺少 fields 数组", phase="parse")
    checked = dict(spec)
    checked.setdefault("prompt_version", getattr(settings, "prompt_version", None))
    notes: list[dict] = []
    if spec.get("field_diagnostic"):
        notes.append(warning(
            "VLM_RAW_FIELD_DIAGNOSTIC",
            "保留模型原始字段候选",
            detail={"raw_fields": _snapshot_vlm_fields(fields, spec)},
        ))
    accepted, audit_notes = _accept_vlm_fields(fields, checked)
    notes.extend(audit_notes)
    return accepted, notes


def _vlm_transport_error(exc: Exception) -> VlmCallError:
    import httpx

    if isinstance(exc, VlmCallError):
        return exc
    if isinstance(exc, httpx.TimeoutException):
        return VlmCallError("VLM_TIMEOUT", str(exc), phase="read")
    if isinstance(exc, httpx.ConnectError):
        return VlmCallError("VLM_CONNECT_FAILED", str(exc), phase="connect")
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if status == 404:
            return VlmCallError("VLM_MODEL_MISSING", str(exc), http_status=status, phase="http")
        return VlmCallError("VLM_HTTP_ERROR", str(exc), http_status=status, phase="http")
    return VlmCallError("VLM_INVALID_OUTPUT", str(exc), phase="parse")


def _post_vlm(url: str, payload: dict, timeout: float, cancel) -> Any:
    if cancel is None:
        return _http_post(url, payload, timeout)
    import httpx

    client = httpx.Client(timeout=timeout)

    def _watch() -> None:
        if cancel.wait(timeout + 0.05):
            client.close()

    threading.Thread(target=_watch, daemon=True).start()
    try:
        return client.post(url, json=payload)
    finally:
        client.close()


_VLM_PROBE = {"at": 0.0, "body": None}


def probe_vlm(settings) -> dict:
    """短超时、带缓存的后端探活。不占用识别用的 GPU 槽。"""
    if not getattr(settings, "vlm_base_url", ""):
        return {"status": "missing"}
    now = _now()
    cached = _VLM_PROBE.get("body")
    if cached is not None and now - float(_VLM_PROBE.get("at") or 0) < 30:
        return cached
    import httpx

    url = settings.vlm_base_url.rstrip("/") + "/v1/models"
    body = {"status": "unreachable"}
    try:
        response = httpx.get(url, timeout=0.3)
        if response.status_code >= 500:
            body = {"status": "unreachable", "http_status": response.status_code}
        elif response.status_code == 404:
            body = {"status": "model_unavailable", "http_status": 404}
        else:
            response.raise_for_status()
            payload = response.json()
            names = []
            if isinstance(payload, dict):
                for item in payload.get("data") or payload.get("models") or []:
                    if isinstance(item, dict):
                        names.append(str(item.get("id") or item.get("name") or ""))
                    elif isinstance(item, str):
                        names.append(item)
            names = [item for item in names if item]
            model = getattr(settings, "vlm_model", "") or ""
            if names and model and model not in names:
                body = {"status": "model_unavailable", "http_status": response.status_code}
            else:
                body = {"status": "ok", "http_status": response.status_code}
    except Exception:
        body = {"status": "unreachable"}
    _VLM_PROBE["at"] = now
    _VLM_PROBE["body"] = body
    return body


def _snapshot_vlm_fields(fields: list, spec: dict) -> list[dict]:
    body = []
    anchor = {
        "task_id": spec.get("task_id"),
        "raw_image_id": spec.get("raw_image_id"),
        "label_id": spec.get("label_id"),
        "ocr_stage_revision": spec.get("ocr_stage_revision"),
        "stage_revision": spec.get("stage_revision"),
    }
    for index, field in enumerate(fields or []):
        if not isinstance(field, dict):
            body.append({**anchor, "index": index, "reject_reason": "VLM_FIELD_REJECTED", "key": None})
            continue
        body.append({
            **anchor,
            "index": index,
            "candidate_id": f"{anchor.get('label_id') or 'label'}-{index}",
            "key": field.get("key"),
            "value_raw": field.get("value_raw"),
            "evidence_quote": field.get("evidence_quote"),
            "block_ids": field.get("block_ids"),
            "polygon_roi": field.get("polygon_roi"),
            "role_basis": field.get("role_basis"),
        })
    return body


def _strip_json(content: str) -> str:
    text = (content or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text[: text.rfind("```")]
    return text.strip()


def _accept_vlm_fields(fields: list, spec: dict) -> tuple[list[dict], list[dict]]:
    from mie.adapters.vlm_accept import accept_vlm_fields

    return accept_vlm_fields(fields, spec)


_HTTP = None


def _shared_http_client():
    global _HTTP
    import httpx

    if _HTTP is None:
        _HTTP = httpx.Client(trust_env=False)
    return _HTTP


def warmup_ocr_http(settings) -> None:
    """进程启动时预热到 OCR 的 HTTP 连接（忽略失败）。"""
    base = (getattr(settings, "ocr_base_url", "") or "").strip()
    if not base:
        return
    try:
        _shared_http_client().get(base.rstrip("/") + "/health", timeout=5.0)
    except Exception:
        pass


def _http_post_json(url: str, payload: dict, timeout: float, headers: dict | None = None):
    return _shared_http_client().post(url, json=payload, timeout=timeout, headers=headers)


def _http_post_bytes(url: str, payload: bytes, timeout: float, headers: dict | None = None):
    return _shared_http_client().post(url, content=payload, timeout=timeout, headers=headers)


def _http_post(url: str, payload: dict, timeout: float, headers: dict | None = None):
    return _http_post_json(url, payload, timeout, headers=headers)
