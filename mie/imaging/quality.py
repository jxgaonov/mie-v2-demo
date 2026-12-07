from __future__ import annotations

import time

import cv2
import numpy as np

from mie.domain.common import elapsed_ms
from mie.imaging.geometry import apply_polygon, clip_box, polygon_bounds, quad_from_box


_FULL_METRIC_KEYS = (
    "full_grayscale_ms",
    "full_focus_ms",
    "full_exposure_ms",
    "full_glare_ms",
    "full_out_of_frame_ms",
)


def inspect_image(
    bgr: np.ndarray,
    profile: dict,
    *,
    work_bgr: np.ndarray | None = None,
    work_to_raw: list | None = None,
    timings: dict | None = None,
    recompute_reason: str | None = None,
) -> dict:
    """整图质量门。只有严重失焦、严重曝光或必取区域出框才给出 RETAKE。

    metric_mode 缺省或 full 时按标准化原图计算。tiered 且调用方先给出工作图时，
    先在工作图上初筛；接近阈值、证据不足或拟重拍时，再用全尺寸结果裁决。
    """
    clock = timings if timings is not None else {}
    mode = _metric_mode(profile)
    raw_h, raw_w = bgr.shape[:2]
    for key in _FULL_METRIC_KEYS:
        clock.setdefault(key, None)
    if mode == "tiered" and work_bgr is not None:
        return _inspect_tiered(bgr, work_bgr, work_to_raw, profile, clock)
    measured = _measure(bgr, profile, clock, "", border_px=2, min_edge_pixels=20)
    result = _assemble(measured, profile)
    if mode == "tiered" and recompute_reason is None:
        _eligible, recompute_reason = tiered_eligibility(raw_w, raw_h, profile)
        recompute_reason = recompute_reason or "WORK_IMAGE_MISSING"
    result["diagnostics"] = _diagnostics(
        profile,
        source="full",
        compute_size=[int(measured["width"]), int(measured["height"])],
        recompute_reason=recompute_reason if mode == "tiered" else None,
        border_px=2,
        min_edge_pixels=20,
    )
    result["metrics"]["width"] = int(raw_w)
    result["metrics"]["height"] = int(raw_h)
    return result


def tiered_work_first(profile: dict, width: int, height: int) -> bool:
    """分级模式且原图适合缩图初筛时，先做工作图。"""
    if _metric_mode(profile) != "tiered":
        return False
    eligible, _reason = tiered_eligibility(width, height, profile)
    return eligible


def tiered_eligibility(width: int, height: int, profile: dict) -> tuple[bool, str | None]:
    """低分辨率和极窄图继续走全尺寸，避免把放大后的锐度当成原图锐度。"""
    tiered = profile.get("tiered") or {}
    metric_size = int(profile.get("metric_size") or 960)
    long_side = max(int(width), int(height))
    short_side = min(int(width), int(height))
    min_long = int(tiered.get("min_long_side") or metric_size)
    min_short = int(tiered.get("min_short_side") or 64)
    if long_side <= min_long:
        return False, "LOW_RESOLUTION"
    if short_side < min_short:
        return False, "NARROW"
    return True, None


def project_defect_polygon(polygon, matrix, raw_w: int, raw_h: int, work_w: int, work_h: int):
    """工作图上的缺陷框回到原图，并裁到图边。整幅缺陷保持原图满框。"""
    if not polygon:
        return polygon
    if _same_quad(polygon, _full_quad(work_w, work_h)):
        return _full_quad(raw_w, raw_h)
    if matrix is None:
        return _clip_quad(polygon, raw_w, raw_h)
    return _clip_quad(apply_polygon(matrix, polygon), raw_w, raw_h)


def _inspect_tiered(bgr, work_bgr, work_to_raw, profile: dict, clock: dict) -> dict:
    raw_h, raw_w = bgr.shape[:2]
    work_h, work_w = work_bgr.shape[:2]
    border_px, min_edge_pixels = _frame_params(raw_w, raw_h, work_w, work_h)
    measured = _measure(work_bgr, profile, clock, "", border_px=border_px, min_edge_pixels=min_edge_pixels)
    reason = _recompute_reason(measured, profile)
    if reason:
        confirmed = _measure(bgr, profile, clock, "full_", border_px=2, min_edge_pixels=20)
        result = _assemble(confirmed, profile)
        result["diagnostics"] = _diagnostics(
            profile,
            source="full",
            compute_size=[int(raw_w), int(raw_h)],
            recompute_reason=reason,
            border_px=2,
            min_edge_pixels=20,
        )
        result["metrics"]["width"] = int(raw_w)
        result["metrics"]["height"] = int(raw_h)
        return result
    result = _assemble(measured, profile)
    result["defects"] = [
        {
            **defect,
            "polygon_raw": project_defect_polygon(
                defect.get("polygon_raw"), work_to_raw, raw_w, raw_h, work_w, work_h
            ),
        }
        for defect in result["defects"]
    ]
    result["metrics"]["width"] = int(raw_w)
    result["metrics"]["height"] = int(raw_h)
    result["diagnostics"] = _diagnostics(
        profile,
        source="work",
        compute_size=[int(work_w), int(work_h)],
        recompute_reason=None,
        border_px=border_px,
        min_edge_pixels=min_edge_pixels,
    )
    return result


def _metric_mode(profile: dict) -> str:
    mode = str(profile.get("metric_mode") or "full").strip().lower()
    return mode if mode in {"full", "tiered"} else "full"


def _diagnostics(profile, *, source: str, compute_size, recompute_reason, border_px: int, min_edge_pixels: int) -> dict:
    return {
        "source": source,
        "compute_size": [int(compute_size[0]), int(compute_size[1])],
        "recompute_reason": recompute_reason,
        "profile_version": profile.get("version"),
        "metric_mode": _metric_mode(profile),
        "frame_border_px": int(border_px),
        "frame_min_edge_pixels": int(min_edge_pixels),
    }


def _frame_params(raw_w: int, raw_h: int, work_w: int, work_h: int) -> tuple[int, int]:
    if raw_w <= 0 or raw_h <= 0:
        return 2, 20
    linear = min(work_w / float(raw_w), work_h / float(raw_h))
    area = (work_w * work_h) / float(raw_w * raw_h)
    border = max(1, int(round(2 * linear)))
    pixels = max(8, int(round(20 * area)))
    return border, pixels


def _recompute_reason(measured: dict, profile: dict) -> str | None:
    """返回需要全尺寸复算的原因。空表示工作图结果可以直接裁决。"""
    tiered = profile.get("tiered") or {}
    calibrated = bool(tiered.get("calibrated"))
    confirm_retake = bool(tiered.get("confirm_retake_full", not calibrated))
    lap = float(measured["lap"])
    bright = float(measured["bright"])
    dark = float(measured["dark"])
    glare = float(measured["glare"])
    out = bool(measured["out"])
    if not calibrated:
        blur_floor = float(profile.get("blur_floor", 12))
        bright_lim = float(profile.get("bright_clip_fraction", 0.45))
        dark_lim = float(profile.get("dark_clip_fraction", 0.45))
        glare_lim = float(profile.get("glare_region_limit", 0.28))
        proposed = lap < blur_floor or bright >= bright_lim or dark >= dark_lim or out
        if proposed and confirm_retake:
            return "PROPOSED_RETAKE"
        near = (
            lap < blur_floor * 2.5
            or bright >= bright_lim * 0.5
            or dark >= dark_lim * 0.5
            or glare >= glare_lim * 0.45
        )
        if near:
            return "NEAR_THRESHOLD"
        return None
    reasons = []
    blur_pass = tiered.get("blur_pass")
    blur_fail = tiered.get("blur_floor")
    if blur_pass is None or blur_fail is None:
        reasons.append("UNCALIBRATED")
    else:
        if lap >= float(blur_pass):
            pass
        elif lap < float(blur_fail):
            reasons.append("PROPOSED_RETAKE")
        else:
            reasons.append("NEAR_THRESHOLD")
    glare_pass = tiered.get("glare_pass")
    glare_fail = tiered.get("glare_limit")
    if glare_pass is None or glare_fail is None:
        reasons.append("UNCALIBRATED")
    else:
        if glare <= float(glare_pass):
            pass
        elif glare >= float(glare_fail):
            reasons.append("PROPOSED_RETAKE")
        else:
            reasons.append("NEAR_THRESHOLD")
    bright_lim = float(profile.get("bright_clip_fraction", 0.45))
    dark_lim = float(profile.get("dark_clip_fraction", 0.45))
    if bright >= bright_lim or dark >= dark_lim or out:
        reasons.append("PROPOSED_RETAKE")
    elif bright >= bright_lim * 0.5 or dark >= dark_lim * 0.5:
        reasons.append("NEAR_THRESHOLD")
    if "UNCALIBRATED" in reasons:
        return "UNCALIBRATED"
    if "NEAR_THRESHOLD" in reasons and "PROPOSED_RETAKE" in reasons:
        return "CONTRADICTORY"
    if "PROPOSED_RETAKE" in reasons:
        return "PROPOSED_RETAKE" if confirm_retake else None
    if "NEAR_THRESHOLD" in reasons:
        return "NEAR_THRESHOLD"
    return None


def _measure(bgr, profile: dict, timings: dict, prefix: str, *, border_px: int, min_edge_pixels: int) -> dict:
    started = time.perf_counter()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _stamp(timings, prefix, "grayscale_ms", started)
    height, width = gray.shape[:2]
    started = time.perf_counter()
    focus = profile.get("focus_roi") or [0.1, 0.1, 0.9, 0.9]
    x1 = int(focus[0] * width)
    y1 = int(focus[1] * height)
    x2 = int(focus[2] * width)
    y2 = int(focus[3] * height)
    roi = gray[y1:y2, x1:x2]
    if roi.size == 0:
        roi = gray
    lap = float(cv2.Laplacian(roi, cv2.CV_64F).var())
    _stamp(timings, prefix, "focus_ms", started)
    started = time.perf_counter()
    bright = float((gray >= 250).mean())
    dark = float((gray <= 5).mean())
    _stamp(timings, prefix, "exposure_ms", started)
    started = time.perf_counter()
    glare_ratio, glare_box = _glare_fraction(gray)
    _stamp(timings, prefix, "glare_ms", started)
    started = time.perf_counter()
    out_of_frame, frame_box = _out_of_frame(gray, border_px=border_px, min_edge_pixels=min_edge_pixels)
    _stamp(timings, prefix, "out_of_frame_ms", started)
    return {
        "lap": lap,
        "bright": bright,
        "dark": dark,
        "glare": glare_ratio,
        "glare_box": glare_box,
        "out": out_of_frame,
        "frame_box": frame_box,
        "width": int(width),
        "height": int(height),
    }


def _stamp(timings: dict, prefix: str, name: str, started: float) -> None:
    timings[f"{prefix}{name}"] = elapsed_ms(started)


def _assemble(measured: dict, profile: dict) -> dict:
    width = int(measured["width"])
    height = int(measured["height"])
    lap = float(measured["lap"])
    bright = float(measured["bright"])
    dark = float(measured["dark"])
    glare_ratio = float(measured["glare"])
    defects = []
    blur_floor = float(profile.get("blur_floor", 12))
    bright_lim = float(profile.get("bright_clip_fraction", 0.45))
    dark_lim = float(profile.get("dark_clip_fraction", 0.45))
    glare_lim = float(profile.get("glare_region_limit", 0.28))
    rules = set(profile.get("retake_evidence_rules") or [])
    severe_blur = lap < blur_floor
    severe_exposure = bright >= bright_lim or dark >= dark_lim
    if severe_blur:
        defects.append({"code": "SEVERE_BLUR", "polygon_raw": _full_quad(width, height), "severity": "high", "value": lap})
    elif lap < blur_floor * 2.5:
        defects.append({"code": "SOFT_FOCUS", "polygon_raw": _full_quad(width, height), "severity": "low", "value": lap})
    if bright >= bright_lim * 0.5 and bright < bright_lim:
        defects.append({"code": "BRIGHT_CLIP", "polygon_raw": _full_quad(width, height), "severity": "low", "value": bright})
    if severe_exposure:
        code = "SEVERE_OVEREXPOSURE" if bright >= bright_lim else "SEVERE_UNDEREXPOSURE"
        defects.append({"code": code, "polygon_raw": _full_quad(width, height), "severity": "high", "value": max(bright, dark)})
    if glare_ratio >= glare_lim * 0.45:
        defects.append({
            "code": "GLARE",
            "polygon_raw": measured["glare_box"] or _full_quad(width, height),
            "severity": "high" if glare_ratio >= glare_lim else "low",
            "value": glare_ratio,
        })
    if measured["out"]:
        defects.append({
            "code": "REQUIRED_REGION_OUT_OF_FRAME",
            "polygon_raw": measured["frame_box"] or _full_quad(width, height),
            "severity": "high",
        })
    retake_codes = []
    if severe_blur and "SEVERE_BLUR" in rules:
        retake_codes.append("SEVERE_BLUR")
    if severe_exposure and "SEVERE_EXPOSURE" in rules:
        retake_codes.append("SEVERE_EXPOSURE")
    if measured["out"] and "REQUIRED_REGION_OUT_OF_FRAME" in rules:
        retake_codes.append("REQUIRED_REGION_OUT_OF_FRAME")
    high = [item for item in defects if item["severity"] == "high"]
    if retake_codes:
        status = "RETAKE"
        hint = _retake_hint(retake_codes)
    elif high or any(item["severity"] == "low" for item in defects):
        status = "PASS_WITH_WARNING" if defects else "PASS"
        hint = None
        if not defects:
            status = "PASS"
    else:
        status = "PASS"
        hint = None
    return {
        "quality_status": status,
        "metrics": {
            "laplacian_var": round(lap, 4),
            "bright_clip_fraction": round(bright, 4),
            "dark_clip_fraction": round(dark, 4),
            "glare_fraction": round(glare_ratio, 4),
            "width": width,
            "height": height,
        },
        "defects": defects,
        "retake_hint": hint,
        "retake_codes": retake_codes,
    }


def _same_quad(left, right) -> bool:
    if not left or not right or len(left) != len(right):
        return False
    for a, b in zip(left, right):
        if abs(float(a[0]) - float(b[0])) > 0.5 or abs(float(a[1]) - float(b[1])) > 0.5:
            return False
    return True


def _clip_quad(polygon, width: int, height: int):
    limit_x = float(max(0, width - 1))
    limit_y = float(max(0, height - 1))
    xs = [min(max(float(point[0]), 0.0), limit_x) for point in polygon]
    ys = [min(max(float(point[1]), 0.0), limit_y) for point in polygon]
    if max(xs) <= min(xs) or max(ys) <= min(ys):
        return _full_quad(width, height)
    return quad_from_box(min(xs), min(ys), max(xs), max(ys))


def _retake_hint(codes: list[str]) -> str:
    if "SEVERE_BLUR" in codes:
        return "对焦在标签文字后重拍"
    if "SEVERE_EXPOSURE" in codes:
        return "避开过曝或过暗后重拍"
    if "REQUIRED_REGION_OUT_OF_FRAME" in codes:
        return "将标签完整放入取景区域后重拍"
    return "请重拍"


def _full_quad(w: int, h: int) -> list[list[float]]:
    return quad_from_box(0, 0, float(w - 1), float(h - 1))


def _glare_fraction(gray: np.ndarray) -> tuple[float, list | None]:
    bright = gray >= 245
    blur = cv2.GaussianBlur(gray, (9, 9), 0)
    low_tex = cv2.Laplacian(blur, cv2.CV_32F)
    low = np.abs(low_tex) < 2.5
    mask = (bright & low).astype(np.uint8) * 255
    ratio = float(mask.mean() / 255.0)
    box = None
    if ratio > 0:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            c = max(contours, key=cv2.contourArea)
            x, y, bw, bh = cv2.boundingRect(c)
            box = quad_from_box(x, y, x + bw, y + bh)
    return ratio, box


def _out_of_frame(gray: np.ndarray, *, border_px: int = 2, min_edge_pixels: int = 20) -> tuple[bool, list | None]:
    """中心几乎没有边缘、有效内容挤在边角且面积很小时，视为严重出框。"""
    height, width = gray.shape[:2]
    edges = cv2.Canny(gray, 40, 120)
    if edges.mean() < 1.0:
        return False, None
    cx1, cy1, cx2, cy2 = int(width * 0.2), int(height * 0.2), int(width * 0.8), int(height * 0.8)
    center = float(edges[cy1:cy2, cx1:cx2].mean())
    total = float(edges.mean()) + 1e-6
    ys, xs = np.where(edges > 0)
    if len(xs) < min_edge_pixels:
        return False, None
    bw = xs.max() - xs.min() + 1
    bh = ys.max() - ys.min() + 1
    cover = (bw * bh) / float(width * height)
    edge = int(border_px)
    touches_border = xs.min() <= edge or ys.min() <= edge or xs.max() >= width - (edge + 1) or ys.max() >= height - (edge + 1)
    if center < total * 0.15 and cover < 0.18 and touches_border:
        box = clip_box(float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()), width, height)
        if box is None:
            return True, None
        return True, quad_from_box(*box)
    return False, None


def content_bbox(gray: np.ndarray) -> tuple[int, int, int, int] | None:
    edges = cv2.Canny(gray, 40, 120)
    ys, xs = np.where(edges > 0)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def metric_summary(result: dict) -> str:
    status = result["quality_status"]
    lap = result["metrics"]["laplacian_var"]
    if status == "RETAKE":
        return result.get("retake_hint") or "需重拍"
    return f"{status}，清晰度 {lap}"


def bounds_or_none(polygon) -> tuple[float, float, float, float] | None:
    if not polygon:
        return None
    return polygon_bounds(polygon)
