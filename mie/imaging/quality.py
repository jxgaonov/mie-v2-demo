from __future__ import annotations

import cv2
import numpy as np

from mie.imaging.geometry import clip_box, polygon_bounds, quad_from_box


def inspect_image(bgr: np.ndarray, profile: dict) -> dict:
    """整图质量门。只有严重失焦、严重曝光或必取区域出框才给出 RETAKE。"""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    focus = profile.get("focus_roi") or [0.1, 0.1, 0.9, 0.9]
    x1 = int(focus[0] * w)
    y1 = int(focus[1] * h)
    x2 = int(focus[2] * w)
    y2 = int(focus[3] * h)
    roi = gray[y1:y2, x1:x2]
    if roi.size == 0:
        roi = gray
    lap = float(cv2.Laplacian(roi, cv2.CV_64F).var())
    bright = float((gray >= 250).mean())
    dark = float((gray <= 5).mean())
    glare_ratio, glare_box = _glare_fraction(gray)
    out_of_frame, frame_box = _out_of_frame(gray)

    defects = []
    blur_floor = float(profile.get("blur_floor", 12))
    bright_lim = float(profile.get("bright_clip_fraction", 0.45))
    dark_lim = float(profile.get("dark_clip_fraction", 0.45))
    glare_lim = float(profile.get("glare_region_limit", 0.28))
    rules = set(profile.get("retake_evidence_rules") or [])

    severe_blur = lap < blur_floor
    severe_exposure = bright >= bright_lim or dark >= dark_lim
    if severe_blur:
        defects.append({"code": "SEVERE_BLUR", "polygon_raw": _full_quad(w, h), "severity": "high", "value": lap})
    elif lap < blur_floor * 2.5:
        defects.append({"code": "SOFT_FOCUS", "polygon_raw": _full_quad(w, h), "severity": "low", "value": lap})
    if bright >= bright_lim * 0.5 and bright < bright_lim:
        defects.append({"code": "BRIGHT_CLIP", "polygon_raw": _full_quad(w, h), "severity": "low", "value": bright})
    if severe_exposure:
        code = "SEVERE_OVEREXPOSURE" if bright >= bright_lim else "SEVERE_UNDEREXPOSURE"
        defects.append({"code": code, "polygon_raw": _full_quad(w, h), "severity": "high", "value": max(bright, dark)})
    if glare_ratio >= glare_lim * 0.45:
        defects.append({
            "code": "GLARE",
            "polygon_raw": glare_box or _full_quad(w, h),
            "severity": "high" if glare_ratio >= glare_lim else "low",
            "value": glare_ratio,
        })
    if out_of_frame:
        defects.append({
            "code": "REQUIRED_REGION_OUT_OF_FRAME",
            "polygon_raw": frame_box or _full_quad(w, h),
            "severity": "high",
        })

    retake_codes = []
    if severe_blur and "SEVERE_BLUR" in rules:
        retake_codes.append("SEVERE_BLUR")
    if severe_exposure and "SEVERE_EXPOSURE" in rules:
        retake_codes.append("SEVERE_EXPOSURE")
    if out_of_frame and "REQUIRED_REGION_OUT_OF_FRAME" in rules:
        retake_codes.append("REQUIRED_REGION_OUT_OF_FRAME")

    high = [d for d in defects if d["severity"] == "high"]
    if retake_codes:
        status = "RETAKE"
        hint = _retake_hint(retake_codes)
    elif high or any(d["severity"] == "low" for d in defects):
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
            "width": w,
            "height": h,
        },
        "defects": defects,
        "retake_hint": hint,
        "retake_codes": retake_codes,
    }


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


def _out_of_frame(gray: np.ndarray) -> tuple[bool, list | None]:
    """中心几乎没有边缘、有效内容挤在边角且面积很小时，视为严重出框。"""
    h, w = gray.shape[:2]
    edges = cv2.Canny(gray, 40, 120)
    if edges.mean() < 1.0:
        return False, None
    cx1, cy1, cx2, cy2 = int(w * 0.2), int(h * 0.2), int(w * 0.8), int(h * 0.8)
    center = float(edges[cy1:cy2, cx1:cx2].mean())
    total = float(edges.mean()) + 1e-6
    ys, xs = np.where(edges > 0)
    if len(xs) < 20:
        return False, None
    bw = xs.max() - xs.min() + 1
    bh = ys.max() - ys.min() + 1
    cover = (bw * bh) / float(w * h)
    touches_border = xs.min() <= 2 or ys.min() <= 2 or xs.max() >= w - 3 or ys.max() >= h - 3
    if center < total * 0.15 and cover < 0.18 and touches_border:
        box = clip_box(float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()), w, h)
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
