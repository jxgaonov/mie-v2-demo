"""版式模型（ONNX 或 NPZ）。进程内复用会话；加载失败不阻止收图。"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

_logger = logging.getLogger(__name__)

import numpy as np

from mie.imaging.geometry import apply_polygon
from mie.recognition.layout import (
    PREPROCESS_VERSION,
    forward,
    load_weights,
    rasterize,
    sha256_file,
    sigmoid,
)


def layout_snapshot(settings) -> dict:
    mode = getattr(settings, "layout_mode", "off") or "off"
    if mode not in {"off", "shadow", "enforce"}:
        mode = "off"
    snap = {
        "mode": mode,
        "release_id": None,
        "model_sha256": None,
        "thresholds": None,
        "compatibility": {"ocr_signatures": [], "geometry_profile_versions": []},
        "preprocess_version": PREPROCESS_VERSION,
        "max_ms": int(getattr(settings, "layout_max_ms", 50) or 50),
        "available": False,
        "enforce_allowed": False,
        "reason": "LAYOUT_MODE_OFF" if mode == "off" else "LAYOUT_RELEASE_UNAVAILABLE",
        "model_path": str(getattr(settings, "layout_model", "")),
        "manifest_path": str(getattr(settings, "layout_manifest", "")),
    }
    if mode == "off":
        return snap
    try:
        manifest = json.loads(Path(settings.layout_manifest).read_text(encoding="utf-8"))
        problem = manifest_problem(manifest, Path(settings.layout_model))
        if problem:
            snap["reason"] = problem
            return snap
        thresholds = manifest.get("thresholds")
        enforce_allowed = bool(manifest.get("enforce_allowed")) and thresholds_ok(thresholds)
        snap.update({
            "release_id": manifest.get("release_id"),
            "model_sha256": manifest.get("model_sha256"),
            "thresholds": thresholds,
            "compatibility": manifest.get("compatibility") or snap["compatibility"],
            "preprocess_version": manifest.get("preprocess_version"),
            "available": True,
            "enforce_allowed": enforce_allowed,
            "reason": None,
        })
        return snap
    except Exception:
        snap["reason"] = "LAYOUT_RELEASE_UNAVAILABLE"
        return snap


def manifest_problem(manifest: dict, model_path: Path) -> str | None:
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        return "LAYOUT_RELEASE_UNAVAILABLE"
    if manifest.get("preprocess_version") != PREPROCESS_VERSION:
        return "LAYOUT_RELEASE_UNAVAILABLE"
    inputs = manifest.get("inputs") or {}
    outputs = manifest.get("outputs") or {}
    if inputs.get("label_image") != [1, 1, 128, 256] or inputs.get("ocr_map") != [1, 1, 128, 256]:
        return "LAYOUT_RELEASE_UNAVAILABLE"
    if outputs.get("layout_supported_logit") != [1, 1] or outputs.get("structure_complete_logit") != [1, 1]:
        return "LAYOUT_RELEASE_UNAVAILABLE"
    if not model_path.is_file():
        return "LAYOUT_RELEASE_UNAVAILABLE"
    if sha256_file(model_path) != manifest.get("model_sha256"):
        return "LAYOUT_RELEASE_UNAVAILABLE"
    if manifest.get("enforce_allowed") and not thresholds_ok(manifest.get("thresholds")):
        return "LAYOUT_RELEASE_UNAVAILABLE"
    return None


def thresholds_ok(thresholds) -> bool:
    if not isinstance(thresholds, dict):
        return False
    return _unit(thresholds.get("a")) and _unit(thresholds.get("c"))


def _unit(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value) and 0 < float(value) < 1


class LayoutEngine:
    def __init__(self, settings) -> None:
        self.settings = settings
        self.mode = getattr(settings, "layout_mode", "off") or "off"
        self.max_ms = int(getattr(settings, "layout_max_ms", 50) or 50)
        self.ready = False
        self.reason = "LAYOUT_MODE_OFF" if self.mode == "off" else "LAYOUT_RELEASE_UNAVAILABLE"
        self.release_id = None
        self.model_sha256 = None
        self._weights = None
        self._session = None
        self._runner = None
        self._sem = threading.Semaphore(1)
        if self.mode == "off":
            return
        self._load(Path(settings.layout_model), Path(settings.layout_manifest))

    def _load(self, model_path: Path, manifest_path: Path) -> None:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            problem = manifest_problem(manifest, model_path)
            if problem:
                self.reason = problem
                return
            if model_path.suffix.lower() == ".onnx":
                from mie.adapters.ort_session import (
                    OnnxContractError,
                    layout_session_options,
                    log_onnx_session_ready,
                    open_onnx_inference_session,
                )

                blank = np.zeros((1, 1, 128, 256), np.float32)

                def _warmup(session) -> None:
                    names = {item.name for item in session.get_inputs()}
                    if not {"label_image", "ocr_map"} <= names:
                        raise OnnxContractError("版式 ONNX 输入名与清单不一致")
                    session.run(None, {"label_image": blank, "ocr_map": blank})

                opened = open_onnx_inference_session(
                    model_path,
                    device_mode=getattr(self.settings, "layout_device", "cpu") or "cpu",
                    cuda_device_id=int(getattr(self.settings, "onnx_cuda_device_id", 0) or 0),
                    sess_options=layout_session_options(),
                    model_kind="layout",
                    warmup=_warmup,
                )
                self._session = opened.session
                log_onnx_session_ready(opened)
            else:
                self._weights = load_weights(model_path)
                _logger.info("layout_backend_ready kind=layout backend=npz requested_device=n/a")
            self.release_id = manifest.get("release_id")
            self.model_sha256 = manifest.get("model_sha256")
            self.ready = True
            self.reason = None
            if self._weights is not None:
                blank = np.zeros((1, 1, 128, 256), np.float32)
                self._execute(blank, blank)
        except Exception:
            self.ready = False
            self._session = None
            self._weights = None
            self.reason = "LAYOUT_RELEASE_UNAVAILABLE"

    def predict(
        self,
        roi_bgr,
        blocks: list[dict],
        *,
        raw_to_roi,
        ocr_signature: str,
        geometry_version: str | None,
        release: dict,
        budget_ms: int,
    ) -> dict:
        timings = {"layout_queue": 0, "layout_preprocess": 0, "layout_inference": 0, "uie": 0}
        if self.mode == "off" or (release or {}).get("mode") == "off":
            return _result("SKIPPED", "LAYOUT_MODE_OFF", None, timings, release)
        if not self.ready:
            return _result("FAILED", self.reason or "LAYOUT_RELEASE_UNAVAILABLE", None, timings, release)
        if (release or {}).get("release_id") != self.release_id or (release or {}).get("model_sha256") != self.model_sha256:
            return _result("FAILED", "LAYOUT_RELEASE_UNAVAILABLE", None, timings, release)
        if not (ocr_signature or "").strip():
            return _result("FAILED", "LAYOUT_OCR_SIGNATURE_UNKNOWN", None, timings, release)
        compatibility = (release or {}).get("compatibility") or {}
        if ocr_signature not in (compatibility.get("ocr_signatures") or []):
            return _result("FAILED", "LAYOUT_OCR_INCOMPATIBLE", None, timings, release)
        if geometry_version not in (compatibility.get("geometry_profile_versions") or []):
            return _result("FAILED", "LAYOUT_OCR_INCOMPATIBLE", None, timings, release)
        if budget_ms <= 0:
            return _result("FAILED", "LAYOUT_BUDGET_EXCEEDED", None, timings, release)
        waited = time.perf_counter()
        if not self._sem.acquire(timeout=max(budget_ms, 1) / 1000):
            timings["layout_queue"] = int((time.perf_counter() - waited) * 1000)
            return _result("FAILED", "LAYOUT_BUDGET_EXCEEDED", None, timings, release)
        timings["layout_queue"] = int((time.perf_counter() - waited) * 1000)
        try:
            started = time.perf_counter()
            polygons, missing = _polygons(blocks, raw_to_roi)
            if roi_bgr is None or missing:
                return _result("FAILED", "LAYOUT_INPUT_MISSING", None, timings, release)
            label, ocr = rasterize(roi_bgr, polygons)
            prepared = time.perf_counter()
            timings["layout_preprocess"] = int((prepared - started) * 1000)
            logit_a, logit_c = self._execute(label, ocr)
            timings["layout_inference"] = int((time.perf_counter() - prepared) * 1000)
            elapsed = int((time.perf_counter() - started) * 1000)
            if elapsed > budget_ms or not _finite_logit(logit_a) or not _finite_logit(logit_c):
                reason = "LAYOUT_BUDGET_EXCEEDED" if elapsed > budget_ms else "LAYOUT_INFERENCE_FAILED"
                return _result("FAILED", reason, None, timings, release)
            scores = {"a": float(sigmoid(logit_a).reshape(-1)[0]), "c": float(sigmoid(logit_c).reshape(-1)[0])}
            return _result("OK", None, scores, timings, release)
        except Exception:
            return _result("FAILED", "LAYOUT_INFERENCE_FAILED", None, timings, release)
        finally:
            self._sem.release()

    def _execute(self, label: np.ndarray, ocr: np.ndarray):
        if self._runner is not None:
            return self._runner(label, ocr)
        if self._weights is not None:
            return forward(label, ocr, self._weights)
        outputs = self._session.run(None, {"label_image": label, "ocr_map": ocr})
        return outputs[0], outputs[1]


def _polygons(blocks: list[dict], raw_to_roi) -> tuple[list, bool]:
    polygons = []
    missing = False
    for block in blocks or []:
        if not (block.get("text") or "").strip():
            continue
        poly = block.get("polygon_roi")
        if not poly and block.get("polygon_raw") and raw_to_roi:
            poly = apply_polygon(raw_to_roi, block["polygon_raw"])
        if not poly or len(poly) < 3:
            missing = True
            continue
        polygons.append(poly)
    if not polygons:
        missing = True
    return polygons, missing


def _finite_logit(value) -> bool:
    array = np.asarray(value, np.float32)
    return array.shape == (1, 1) and bool(np.isfinite(array).all())


def _result(status: str, reason: str | None, scores, timings: dict, release: dict | None) -> dict:
    return {
        "status": status,
        "reason": reason,
        "scores": scores,
        "release_id": (release or {}).get("release_id"),
        "timings_ms": timings,
    }
