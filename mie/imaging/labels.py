from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np

from mie.imaging.geometry import (
    apply_point,
    centroid,
    clip_box,
    identity,
    invert_homography,
    multiply,
    point_in_polygon,
    polygon_area,
    polygon_bounds,
    quad_from_box,
    roundtrip_error,
    scale_matrix,
    supplier_fragment_merge_enabled,
    supplier_fragments_related,
    translate_matrix,
    union_bounds_quad,
)

# 插值需要邻域像素。局部窗口比标签外接框多留这一圈，窗口外仍用中性背景。
CROP_SAMPLE_MARGIN = 2

# 训练名和角色名。清单可以写标注时的类名，角色判定只看右侧的规范名。
_ROLE_BY_CLASS = {
    "supplier": "supplier",
    "supplier_label": "supplier",
    "tpx": "tpx",
    "txp": "tpx",
    "tpx_label": "tpx",
    "txp_label": "tpx",
    "stk": "stk",
    "ppr": "ppr",
}


def canonical_role(name: str | None) -> str | None:
    return _ROLE_BY_CLASS.get((name or "").strip().lower())


def canonical_class_names(names: Sequence[str]) -> list[str]:
    roles = []
    for name in names:
        role = canonical_role(str(name))
        if role and role not in roles:
            roles.append(role)
    return roles


def search_window(polygon: Sequence[Sequence[float]], width: int, height: int, profile: dict) -> tuple[int, int, int, int] | None:
    x1, y1, x2, y2 = polygon_bounds(polygon)
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    ratio = float(profile.get("expand_ratio", 0.03))
    cap = float(profile.get("expand_px_cap", 48))
    dx = min(cap, bw * ratio)
    dy = min(cap, bh * ratio)
    return clip_box(x1 - dx, y1 - dy, x2 + dx, y2 + dy, width, height)


def refine_boundary(raw_bgr: np.ndarray, polygon: Sequence[Sequence[float]], profile: dict) -> dict:
    """沿候选外沿收边。不合格时回退到检测矩形，并写明原因。"""
    h, w = raw_bgr.shape[:2]
    window = search_window(polygon, w, h, profile)
    if window is None:
        return _rect_fallback(polygon, w, h, "WINDOW_EMPTY", 0.0, None)
    left, top, right, bottom = window
    crop = raw_bgr[top:bottom, left:right]
    quads = _contour_quads(crop)
    support = max((item["score"] for item in quads), default=0.0)
    score_min = float(profile.get("quad_score_min", 0.35))
    for item in sorted(quads, key=lambda row: row["score"], reverse=True):
        if item["score"] < score_min:
            break
        polygon_raw = [[p[0] + left, p[1] + top] for p in item["quad"]]
        if _quad_acceptable(polygon_raw, polygon, profile):
            return {
                "ok": True,
                "polygon_raw": [[float(p[0]), float(p[1])] for p in polygon_raw],
                "geometry_source": "CV_CONTOUR",
                "geometry_reason": None,
                "edge_support": float(item["score"]),
                "window": [left, top, right, bottom],
                "reason": None,
            }
    if not quads:
        reason = "NO_CONTOUR"
    elif support < score_min:
        reason = "LOW_EDGE_SUPPORT"
    else:
        reason = "QUAD_REJECTED"
    return _rect_fallback(polygon, w, h, reason, support, [left, top, right, bottom])


def _rect_fallback(polygon, width: int, height: int, reason: str, support: float, window) -> dict:
    x1, y1, x2, y2 = polygon_bounds(polygon)
    box = clip_box(x1, y1, x2, y2, width, height)
    if box is None:
        return {
            "ok": False,
            "reason": "WINDOW_EMPTY",
            "geometry_reason": "WINDOW_EMPTY",
            "geometry_source": "SAFE_RECT",
            "edge_support": float(support),
            "polygon_raw": [[float(p[0]), float(p[1])] for p in polygon],
            "window": window,
        }
    polygon_raw = quad_from_box(*box)
    return {
        "ok": reason != "WINDOW_EMPTY",
        "polygon_raw": [[float(p[0]), float(p[1])] for p in polygon_raw],
        "geometry_source": "SAFE_RECT",
        "geometry_reason": reason,
        "edge_support": float(support),
        "window": window,
        "reason": reason,
    }


def _contour_quads(crop: np.ndarray) -> list[dict]:
    if crop.size == 0:
        return []
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 140)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    h, w = gray.shape[:2]
    area_img = float(h * w)
    found = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < area_img * 0.05 or area > area_img * 0.98:
            continue
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            rect = cv2.minAreaRect(contour)
            box = cv2.boxPoints(rect)
            approx = box.reshape(-1, 1, 2)
        pts = approx.reshape(-1, 2).astype(float)
        if len(pts) != 4:
            continue
        ordered = _order_quad(pts)
        margin = _border_distance(ordered, w, h)
        score = min(1.0, area / area_img) * 0.7 + max(0.0, 1.0 - margin / 40.0) * 0.3
        found.append({"quad": ordered, "score": float(score)})
    return found


def _border_distance(quad: list, w: int, h: int) -> float:
    x1, y1, x2, y2 = polygon_bounds(quad)
    return min(x1, y1, w - x2, h - y2)


def _order_quad(pts: np.ndarray) -> list[list[float]]:
    pts = np.array(pts, dtype=float)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(d)]
    bl = pts[np.argmax(d)]
    return [[float(tl[0]), float(tl[1])], [float(tr[0]), float(tr[1])], [float(br[0]), float(br[1])], [float(bl[0]), float(bl[1])]]


def _quad_acceptable(fitted: Sequence[Sequence[float]], original: Sequence[Sequence[float]], profile: dict) -> bool:
    if not _valid_quad(fitted):
        return False
    if polygon_area(fitted) < 16:
        return False
    fx1, fy1, fx2, fy2 = polygon_bounds(fitted)
    ox1, oy1, ox2, oy2 = polygon_bounds(original)
    if fx1 < ox1 - 80 or fy1 < oy1 - 80 or fx2 > ox2 + 80 or fy2 > oy2 + 80:
        return False
    det_area = max(polygon_area(original), 1.0)
    ratio = polygon_area(fitted) / det_area
    if ratio < float(profile.get("quad_area_ratio_min", 0.45)):
        return False
    if ratio > float(profile.get("quad_area_ratio_max", 2.0)):
        return False
    overlap = _intersection_area(fitted, original) / polygon_area(fitted)
    return overlap >= float(profile.get("quad_overlap_min", 0.7))


def _valid_quad(polygon: Sequence[Sequence[float]]) -> bool:
    if len(polygon) != 4:
        return False
    pts = []
    for point in polygon:
        if len(point) < 2:
            return False
        x, y = float(point[0]), float(point[1])
        if not math.isfinite(x) or not math.isfinite(y):
            return False
        pts.append((x, y))
    for i, a in enumerate(pts):
        for b in pts[i + 1 :]:
            if abs(a[0] - b[0]) < 1.0 and abs(a[1] - b[1]) < 1.0:
                return False
    return _convex(pts) and polygon_area(pts) > 1e-6


def _convex(polygon: Sequence[Sequence[float]]) -> bool:
    sign = 0
    count = len(polygon)
    for index in range(count):
        x1, y1 = polygon[index]
        x2, y2 = polygon[(index + 1) % count]
        x3, y3 = polygon[(index + 2) % count]
        cross = (x2 - x1) * (y3 - y2) - (y2 - y1) * (x3 - x2)
        if abs(cross) < 1e-6:
            continue
        current = 1 if cross > 0 else -1
        if sign and current != sign:
            return False
        sign = current
    return sign != 0


def _intersection_area(left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]) -> float:
    if len(left) < 3 or len(right) < 3:
        return 0.0
    first = np.asarray(left, dtype=np.float32).reshape(-1, 2)
    second = np.asarray(right, dtype=np.float32).reshape(-1, 2)
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        return 0.0
    try:
        area, _ = cv2.intersectConvexConvex(first, second)
    except cv2.error:
        return 0.0
    return float(max(0.0, area))


def build_visible_mask(
    width: int,
    height: int,
    polygon: Sequence[Sequence[float]],
    occluders: list[Sequence[Sequence[float]]] | None = None,
    ambiguous: list[Sequence[Sequence[float]]] | None = None,
) -> np.ndarray:
    mask = np.zeros((height, width), np.uint8)
    _fill(mask, polygon, 255)
    for other in occluders or []:
        _fill(mask, other, 0)
    for other in ambiguous or []:
        _fill(mask, other, 0)
    return mask


def label_sample_window(
    polygon: Sequence[Sequence[float]],
    width: int,
    height: int,
    margin: int,
) -> tuple[int, int, int, int] | None:
    """覆盖取整后的顶点和浮点外接框，避免局部掩码少画或多画一行。"""
    if len(polygon) < 1 or width <= 0 or height <= 0:
        return None
    x1, y1, x2, y2 = polygon_bounds(polygon)
    tight = clip_box(x1 - margin, y1 - margin, x2 + margin, y2 + margin, width, height)
    xs = [int(round(float(point[0]))) for point in polygon]
    ys = [int(round(float(point[1]))) for point in polygon]
    left = max(0, min(xs) - margin)
    top = max(0, min(ys) - margin)
    right = min(width, max(xs) + 1 + margin)
    bottom = min(height, max(ys) + 1 + margin)
    if tight is not None:
        left = min(left, tight[0])
        top = min(top, tight[1])
        right = max(right, tight[2])
        bottom = max(bottom, tight[3])
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def rasterize_visible_mask(
    width: int,
    height: int,
    polygon: Sequence[Sequence[float]],
    occluders: list[Sequence[Sequence[float]]] | None = None,
    ambiguous: list[Sequence[Sequence[float]]] | None = None,
    *,
    margin: int = CROP_SAMPLE_MARGIN,
) -> dict | None:
    """在标签附近栅格化可见掩码。顶点先按整图规则取整，再减去窗口原点。"""
    window = label_sample_window(polygon, width, height, margin)
    if window is None:
        return None
    left, top, right, bottom = window
    mask = np.zeros((bottom - top, right - left), np.uint8)
    _fill(mask, polygon, 255, left, top)
    for other in occluders or []:
        _fill(mask, other, 0, left, top)
    for other in ambiguous or []:
        _fill(mask, other, 0, left, top)
    return {"mask": mask, "origin": (left, top), "window": window}


def _fill(mask: np.ndarray, polygon: Sequence[Sequence[float]], value: int, origin_x: int = 0, origin_y: int = 0) -> None:
    if len(polygon) < 3:
        return
    pts = np.array(
        [[int(round(p[0])) - origin_x, int(round(p[1])) - origin_y] for p in polygon],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [pts], int(value))


def mask_regions(mask: np.ndarray, origin: Sequence[int] = (0, 0)) -> list[dict]:
    if mask.size == 0:
        return []
    ox, oy = int(origin[0]), int(origin[1])
    contours, hierarchy = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    hierarchy = hierarchy[0]
    regions = []
    for idx, contour in enumerate(contours):
        if hierarchy[idx][3] != -1:
            continue
        outer = [[float(p[0][0] + ox), float(p[0][1] + oy)] for p in contour]
        if len(outer) < 3:
            continue
        holes = []
        child = hierarchy[idx][2]
        while child != -1:
            hole = [[float(p[0][0] + ox), float(p[0][1] + oy)] for p in contours[child]]
            if len(hole) >= 3:
                holes.append(hole)
            child = hierarchy[child][0]
        regions.append({"outer": outer, "holes": holes})
    return regions


def warp_safe_roi(
    raw_bgr: np.ndarray,
    polygon: Sequence[Sequence[float]],
    visible_mask: np.ndarray,
    profile: dict,
    *,
    mask_origin: Sequence[int] = (0, 0),
) -> dict:
    """输出安全三通道 ROI、二值掩码和 raw/roi 互逆矩阵。

    几何和返回的 raw_to_roi 与整图路径相同。采样只读取标签窗口，
    窗口到 ROI 的矩阵是 H_raw_to_roi @ T(left, top)。
    """
    h, w = raw_bgr.shape[:2]
    x1, y1, x2, y2 = polygon_bounds(polygon)
    box = clip_box(x1, y1, x2, y2, w, h)
    if box is None:
        return {"crop_status": "UNAVAILABLE", "reason": "WINDOW_EMPTY"}
    left, top, right, bottom = box
    side_limit = int(profile.get("max_canvas_side", 1600))
    roi_w = right - left
    roi_h = bottom - top
    if roi_w < 2 or roi_h < 2:
        return {"crop_status": "UNAVAILABLE", "reason": "WINDOW_EMPTY"}
    scale = min(1.0, side_limit / max(roi_w, roi_h))
    out_w = max(1, int(round(roi_w * scale)))
    out_h = max(1, int(round(roi_h * scale)))
    neutral = tuple(int(v) for v in profile.get("neutral_bgr", [114, 114, 114]))
    method = "SLICE"
    matrix_raw_to_roi = scale_matrix(scale, scale, -left * scale, -top * scale)
    tilt = _tilt_degrees(polygon)
    if tilt >= float(profile.get("affine_tilt_deg", 5.0)) and _quad_supported(polygon):
        method = "AFFINE"
        matrix_raw_to_roi, out_w, out_h = _affine_from_quad(polygon, side_limit)
    try:
        roi_to_raw = invert_homography(matrix_raw_to_roi)
    except ValueError:
        matrix_raw_to_roi = scale_matrix(scale, scale, -left * scale, -top * scale)
        roi_to_raw = scale_matrix(1 / scale, 1 / scale, left, top) if scale != 1 else translate_matrix(left, top)
        method = "SLICE"
    direct = method == "SLICE" and abs(scale - 1.0) < 1e-9 and out_w == roi_w and out_h == roi_h
    sampled = _sample_local(raw_bgr, visible_mask, polygon, mask_origin, 0 if direct else CROP_SAMPLE_MARGIN)
    if sampled is None:
        return {"crop_status": "UNAVAILABLE", "reason": "WINDOW_EMPTY"}
    local_bgr, local_mask, sx1, sy1 = sampled
    safe = None
    mask_u8 = None
    if direct:
        ix1, iy1 = left - sx1, top - sy1
        if ix1 >= 0 and iy1 >= 0 and iy1 + roi_h <= local_bgr.shape[0] and ix1 + roi_w <= local_bgr.shape[1]:
            safe = local_bgr[iy1 : iy1 + roi_h, ix1 : ix1 + roi_w].copy()
            mask_u8 = local_mask[iy1 : iy1 + roi_h, ix1 : ix1 + roi_w].copy()
            safe[mask_u8 == 0] = neutral
    if safe is None or mask_u8 is None:
        neutralized = local_bgr.copy()
        neutralized[local_mask == 0] = neutral
        window_to_roi = multiply(matrix_raw_to_roi, translate_matrix(float(sx1), float(sy1)))
        matrix = np.array(window_to_roi, dtype=np.float64).reshape(3, 3)
        safe = cv2.warpPerspective(
            neutralized,
            matrix,
            (out_w, out_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=neutral,
        )
        mask_u8 = cv2.warpPerspective(
            local_mask,
            matrix,
            (out_w, out_h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        safe[mask_u8 == 0] = neutral
    safe_pixels = int((mask_u8 > 0).sum())
    if safe_pixels < int(profile.get("min_safe_pixels", 64)):
        return {
            "crop_status": "UNAVAILABLE",
            "reason": "NO_SAFE_REGION",
            "polygon_raw": [[float(p[0]), float(p[1])] for p in polygon],
            "safe_pixels": safe_pixels,
        }
    probe = [[polygon[0][0], polygon[0][1]], [polygon[1][0], polygon[1][1]]]
    try:
        error = roundtrip_error(matrix_raw_to_roi, probe)
    except ValueError:
        error = 1e9
    if error > float(profile.get("mapping_error_px", 2.0)) * 5:
        return {"crop_status": "UNAVAILABLE", "reason": "MAPPING_ERROR", "mapping_error_px": error}
    return {
        "crop_status": "READY",
        "reason": None,
        "image": safe,
        "mask": mask_u8,
        "roi_size_px": [out_w, out_h],
        "raw_to_roi": [float(v) for v in matrix_raw_to_roi],
        "roi_to_raw": [float(v) for v in roi_to_raw],
        "geometry_method": method,
        "safe_pixels": safe_pixels,
        "mapping_error_px": error,
        "origin": [left, top],
    }


def supplier_full_image_polygon(width: int, height: int) -> list[list[float]]:
    return quad_from_box(0, 0, float(max(0, width - 1)), float(max(0, height - 1)))


def supplier_full_image_fallback_enabled(business: dict) -> bool:
    value = business.get("supplier_full_image_fallback", True)
    if value is False:
        return False
    if isinstance(value, str) and value.strip().lower() in {"0", "false", "no", "off"}:
        return False
    return True


def supplier_full_image_fallback_allowed(decided: list[dict], business: dict) -> bool:
    """同图已有确认的内部码标签时不整图兜底，避免多标合影误识别。"""
    if not supplier_full_image_fallback_enabled(business):
        return False
    for cand in decided:
        if cand.get("role_status") == "CONFIRMED" and cand.get("role") in {"stk", "ppr"}:
            return False
    return True


def warp_supplier_full_image(raw_bgr: np.ndarray, width: int, height: int, profile: dict) -> dict:
    """供应商标签常规裁剪失败时，用整图生成安全 ROI。"""
    polygon = supplier_full_image_polygon(width, height)
    local = rasterize_visible_mask(width, height, polygon, [], [])
    if local is None:
        return {"crop_status": "UNAVAILABLE", "reason": "WINDOW_EMPTY"}
    warped = warp_safe_roi(raw_bgr, polygon, local["mask"], profile, mask_origin=local["origin"])
    if warped.get("crop_status") != "READY":
        return warped
    return {
        **warped,
        "polygon_raw": polygon,
        "visible_regions": mask_regions(local["mask"], local["origin"]),
        "geometry_source": "FULL_IMAGE",
        "geometry_reason": "SUPPLIER_CROP_FALLBACK",
    }


def _sample_local(raw_bgr, visible_mask, polygon, mask_origin, margin: int):
    height, width = raw_bgr.shape[:2]
    sample = label_sample_window(polygon, width, height, margin)
    if sample is None:
        return None
    sx1, sy1, sx2, sy2 = sample
    ox, oy = int(mask_origin[0]), int(mask_origin[1])
    mask_h, mask_w = visible_mask.shape[:2]
    mx1, my1 = sx1 - ox, sy1 - oy
    mx2, my2 = sx2 - ox, sy2 - oy
    if not (mx1 >= 0 and my1 >= 0 and mx2 <= mask_w and my2 <= mask_h):
        if ox == 0 and oy == 0 and mask_h == height and mask_w == width:
            mx1, my1, mx2, my2 = sx1, sy1, sx2, sy2
        else:
            mx1 = max(0, mx1)
            my1 = max(0, my1)
            mx2 = min(mask_w, mx2)
            my2 = min(mask_h, my2)
            sx1, sy1 = ox + mx1, oy + my1
            sx2, sy2 = ox + mx2, oy + my2
    if mx2 <= mx1 or my2 <= my1:
        return None
    local_mask = visible_mask[my1:my2, mx1:mx2]
    local_bgr = raw_bgr[sy1:sy2, sx1:sx2]
    if local_bgr.shape[0] != local_mask.shape[0] or local_bgr.shape[1] != local_mask.shape[1]:
        return None
    return local_bgr, local_mask, sx1, sy1


def _tilt_degrees(polygon: Sequence[Sequence[float]]) -> float:
    if len(polygon) < 2:
        return 0.0
    x1, y1 = polygon[0]
    x2, y2 = polygon[1]
    return abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))


def _quad_supported(polygon: Sequence[Sequence[float]]) -> bool:
    return len(polygon) == 4 and polygon_area(polygon) > 16


def _affine_from_quad(polygon: Sequence[Sequence[float]], side_limit: int) -> tuple[list[float], int, int]:
    width = math.hypot(polygon[1][0] - polygon[0][0], polygon[1][1] - polygon[0][1])
    height = math.hypot(polygon[3][0] - polygon[0][0], polygon[3][1] - polygon[0][1])
    width = max(2.0, width)
    height = max(2.0, height)
    scale = min(1.0, side_limit / max(width, height))
    out_w = max(2, int(round(width * scale)))
    out_h = max(2, int(round(height * scale)))
    src = np.array(polygon, dtype=np.float32)
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(src, dst)
    return matrix.reshape(-1).astype(float).tolist(), out_w, out_h


def map_roi_point(roi_to_raw: Sequence[float], x: float, y: float) -> tuple[float, float]:
    return apply_point(roi_to_raw, x, y)


def code_owner(code_quad: Sequence[Sequence[float]], candidates: list[dict], cover_min: float) -> dict:
    """按码四边形与原检测框的相交面积归属。扩边只用于找码，不参与归属。"""
    if not _valid_quad(code_quad):
        return {"owner_status": "UNBOUND", "owner_candidate_id": None, "coverage": 0.0, "conflict_candidate_ids": []}
    area = polygon_area(code_quad)
    cx, cy = centroid(code_quad)
    hits = []
    best = 0.0
    for cand in candidates:
        poly = cand["polygon_raw"]
        cover = _intersection_area(code_quad, poly) / area if area > 1e-6 else 0.0
        best = max(best, cover)
        if cover >= cover_min and point_in_polygon(cx, cy, poly):
            hits.append((cover, cand))
    if len(hits) == 1:
        return {
            "owner_status": "BOUND",
            "owner_candidate_id": hits[0][1]["candidate_id"],
            "coverage": hits[0][0],
            "conflict_candidate_ids": [],
        }
    if len(hits) > 1:
        return {
            "owner_status": "CONFLICT",
            "owner_candidate_id": None,
            "coverage": max(item[0] for item in hits),
            "conflict_candidate_ids": [item[1]["candidate_id"] for item in hits],
        }
    return {"owner_status": "UNBOUND", "owner_candidate_id": None, "coverage": best, "conflict_candidate_ids": []}


# 已解码且已归属到检测框，但字符串不满足该角色配置的前缀或长度。
FORMAT_MISMATCH_TEXT = "已扫码并归属，码格式不符合配置"


def configured_prefixes(rule: dict | None) -> list[str]:
    """显式 prefixes 与旧字段 prefix 合并。"""
    if not rule:
        return []
    found: list[str] = []
    for item in rule.get("prefixes") or []:
        text = str(item or "")
        if text and text not in found:
            found.append(text)
    legacy = str(rule.get("prefix") or "")
    if legacy and legacy not in found:
        found.append(legacy)
    return found


def _letter_head(prefix: str) -> str:
    """只保留开头连续字母。STK-、STK: 和 STK 都按 STK 判断。"""
    chars = []
    for ch in prefix:
        if not ch.isalpha():
            break
        chars.append(ch)
    return "".join(chars)


def protocol_of(payload: str, protocols: dict) -> tuple[str | None, str]:
    """STK 开头是原料/库存标签，PPR 开头是备料标签。

    只看这几个字母，后面有没有符号不参与判断。长度不在配置内仍记为 INVALID，原文不改写。
    """
    text = payload or ""
    ranked: list[tuple[str, str, dict]] = []
    seen: set[tuple[str, str]] = set()
    for role, rule in protocols.items():
        for prefix in configured_prefixes(rule):
            head = _letter_head(prefix)
            key = (role, head)
            if head and key not in seen:
                seen.add(key)
                ranked.append((role, head, rule))
    ranked.sort(key=lambda item: (-len(item[1]), item[0]))
    for role, head, rule in ranked:
        if text.startswith(head):
            length = len(text)
            if rule.get("min_length", 1) <= length <= rule.get("max_length", 256):
                return role, "VALID"
            return role, "INVALID"
    return None, "UNCONFIGURED"


def code_retry_decision(cand: dict, codes: list[dict]) -> str:
    """有码类提示且首读没有唯一有效码、也没有角色冲突时返回空字符串，表示可以补读。"""
    hint = (cand.get("role_hint") or "").lower()
    if any(cand.get("candidate_id") in (code.get("conflict_candidate_ids") or []) for code in codes):
        return "CONFLICT"
    owned = [
        code
        for code in codes
        if code.get("owner_candidate_id") == cand.get("candidate_id") and code.get("owner_status") == "BOUND"
    ]
    valid = [code for code in owned if code.get("protocol_status") == "VALID" and code.get("protocol_role") in {"stk", "ppr"}]
    roles = {code.get("protocol_role") for code in valid}
    if len(roles) > 1 or (valid and hint == "supplier"):
        return "CONFLICT"
    if len(roles) == 1 and hint in {"stk", "ppr"} and hint != next(iter(roles)):
        return "CONFLICT"
    if roles:
        return "NOT_NEEDED"
    # 已经扫到并归属，只是格式不在配置里。再读一次不会把原文变成合法前缀。
    if any(code.get("protocol_status") == "INVALID" and code.get("protocol_role") in {"stk", "ppr"} for code in owned):
        return "FORMAT"
    if hint in {"tpx", "stk", "ppr"}:
        return ""
    return "NOT_NEEDED"


def assign_roles(candidates: list[dict], codes: list[dict], *, class_names: list[str]) -> list[dict]:
    """按 §6.2 的顺序确认角色。返回带 role、role_status、role_evidence 的候选副本。"""
    by_id = {c["candidate_id"]: c for c in candidates}
    grouped: dict[str, list[dict]] = {c["candidate_id"]: [] for c in candidates}
    for code in codes:
        owner = code.get("owner_candidate_id")
        if owner in grouped and code.get("owner_status") == "BOUND":
            grouped[owner].append(code)
    decided = []
    for cand in candidates:
        owned = grouped.get(cand["candidate_id"], [])
        hint = (cand.get("role_hint") or "").lower()
        valid = [c for c in owned if c.get("protocol_status") == "VALID" and c.get("protocol_role") in {"stk", "ppr"}]
        roles = {c.get("protocol_role") for c in valid}
        evidence = []
        conflict = len(roles) > 1
        supplier_hint = hint == "supplier" or (hint == "" and not valid)
        internal_hint = hint in {"stk", "ppr", "tpx"}
        if conflict or (valid and supplier_hint and "supplier" in class_names and hint == "supplier" and roles):
            # 内部有效码与可信供应商版式提示冲突。
            if valid and hint == "supplier":
                conflict = True
        if conflict:
            decided.append(_with_role(cand, "unknown", "UNCERTAIN", ["CODE_ROLE_CONFLICT"]))
            continue
        if len(roles) == 1 and (internal_hint or hint in {"", "tpx", "stk", "ppr"} or "tpx" in class_names or len(class_names) <= 2):
            role = next(iter(roles))
            if hint in {"stk", "ppr"} and hint != role:
                decided.append(_with_role(cand, "unknown", "UNCERTAIN", ["HINT_PROTOCOL_CONFLICT"]))
                continue
            evidence = ["PROTOCOL_VALID", "UNIQUE_CODE", f"HINT_{hint or 'none'}"]
            decided.append(_with_role(cand, role, "CONFIRMED", evidence))
            continue
        invalid = [c for c in owned if c.get("protocol_status") == "INVALID" and c.get("protocol_role") in {"stk", "ppr"}]
        invalid_roles = {c.get("protocol_role") for c in invalid}
        if not valid and len(invalid_roles) == 1:
            role = next(iter(invalid_roles))
            if hint == "supplier":
                decided.append(_with_role(cand, "unknown", "UNCERTAIN", ["CODE_ROLE_CONFLICT", "PROTOCOL_FORMAT_MISMATCH"]))
                continue
            if hint in {"stk", "ppr"} and hint != role:
                decided.append(_with_role(cand, "unknown", "UNCERTAIN", ["HINT_PROTOCOL_CONFLICT", "PROTOCOL_FORMAT_MISMATCH"]))
                continue
            decided.append(_with_role(cand, role, "FORMAT_MISMATCH", ["CODE_BOUND", "PROTOCOL_FORMAT_MISMATCH"]))
            continue
        if not valid and len(invalid_roles) > 1:
            decided.append(_with_role(cand, "unknown", "UNCERTAIN", ["CODE_ROLE_CONFLICT", "PROTOCOL_FORMAT_MISMATCH"]))
            continue
        if not valid and internal_hint and hint in {"stk", "ppr"}:
            # 没有读出内部码时，仅有模型提示不足以单独确认。保留码支路做受限复读。
            decided.append(_with_role(cand, hint, "UNCONFIRMED_RETRY", ["MODEL_HINT", "CODE_UNREAD"]))
            continue
        if hint == "supplier" and not valid:
            decided.append(_with_role(cand, "supplier", "CONFIRMED", ["MODEL_HINT", "NO_EXCLUSIVE_INTERNAL_CODE"]))
            continue
        if hint == "tpx":
            decided.append(_with_role(cand, "unknown", "UNCERTAIN", ["TPX_ROLE_UNSPLIT"]))
            continue
        decided.append(_with_role(cand, "unknown", "UNCERTAIN", ["INSUFFICIENT_ROLE_EVIDENCE"]))
    return decided


def _with_role(cand: dict, role: str, status: str, evidence: list[str]) -> dict:
    out = dict(cand)
    out["role"] = role
    out["role_status"] = status
    out["role_evidence"] = evidence
    return out


def merge_supplier_detection_boxes(
    candidates: list[dict],
    profile: dict | None,
    *,
    image_height: int | None = None,
) -> list[dict]:
    """检测出口：合并同图内应视为一张标的 supplier 碎片框。"""
    if not candidates or not supplier_fragment_merge_enabled(profile):
        return candidates
    suppliers: list[dict] = []
    others: list[dict] = []
    for cand in candidates:
        hint = cand.get("role_hint")
        if not hint:
            hint = canonical_role(str(cand.get("class_name") or ""))
        if hint == "supplier":
            suppliers.append(cand)
        else:
            others.append(cand)
    if len(suppliers) <= 1:
        return candidates
    merged, _remap = _merge_supplier_candidates(
        suppliers,
        profile,
        tag_role_evidence=False,
        image_height=image_height,
    )
    return others + merged


def merge_supplier_fragments(
    decided: list[dict],
    codes: list[dict],
    profile: dict | None,
    *,
    image_height: int | None = None,
) -> tuple[list[dict], dict[str, str]]:
    """CROP 前：在角色已确认后再合并 supplier，并返回被吸收候选 ID 的映射。"""
    if not decided or not supplier_fragment_merge_enabled(profile):
        return decided, {}
    eligible: list[dict] = []
    for cand in decided:
        if cand.get("role") != "supplier" or cand.get("role_status") != "CONFIRMED":
            continue
        cid = cand.get("candidate_id") or ""
        if _supplier_has_exclusive_internal_code(cid, codes):
            continue
        eligible.append(cand)
    if len(eligible) <= 1:
        return decided, {}
    merged, remap = _merge_supplier_candidates(
        eligible,
        profile,
        tag_role_evidence=True,
        image_height=image_height,
    )
    merged_by_id = {item["candidate_id"]: item for item in merged if item.get("candidate_id")}
    absorbed = set(remap.keys())
    out: list[dict] = []
    for cand in decided:
        cid = cand.get("candidate_id")
        if cid in absorbed:
            continue
        if cid in merged_by_id:
            out.append(merged_by_id[cid])
        else:
            out.append(cand)
    return out, remap


def remap_code_owner_candidates(codes: list[dict], candidate_remap: dict[str, str]) -> None:
    if not candidate_remap:
        return
    for code in codes:
        owner = code.get("owner_candidate_id")
        if owner in candidate_remap:
            code["owner_candidate_id"] = candidate_remap[owner]
        conflict = code.get("conflict_candidate_ids") or []
        if conflict:
            code["conflict_candidate_ids"] = [candidate_remap.get(item, item) for item in conflict]


def _supplier_has_exclusive_internal_code(candidate_id: str, codes: list[dict]) -> bool:
    if not candidate_id:
        return False
    for code in codes:
        if code.get("owner_candidate_id") != candidate_id or code.get("owner_status") != "BOUND":
            continue
        if code.get("protocol_status") == "VALID" and code.get("protocol_role") in {"stk", "ppr"}:
            return True
    return False


def _merge_supplier_candidates(
    items: list[dict],
    profile: dict | None,
    *,
    tag_role_evidence: bool,
    image_height: int | None = None,
) -> tuple[list[dict], dict[str, str]]:
    count = len(items)
    parent = list(range(count))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        root_l, root_r = find(left), find(right)
        if root_l != root_r:
            parent[root_r] = root_l

    for i in range(count):
        for j in range(i + 1, count):
            if supplier_fragments_related(
                items[i]["polygon_raw"],
                items[j]["polygon_raw"],
                profile,
                image_height=image_height,
            ):
                union(i, j)

    groups: dict[int, list[int]] = {}
    for index in range(count):
        groups.setdefault(find(index), []).append(index)

    merged: list[dict] = []
    remap: dict[str, str] = {}
    for indices in groups.values():
        group = [items[i] for i in indices]
        if len(group) == 1:
            merged.append(group[0])
            continue
        primary = max(group, key=lambda row: float(row.get("score") or 0))
        primary_id = primary.get("candidate_id")
        row = dict(primary)
        row["polygon_raw"] = union_bounds_quad([item["polygon_raw"] for item in group])
        work_polys = [item["polygon_work"] for item in group if item.get("polygon_work")]
        if work_polys:
            row["polygon_work"] = union_bounds_quad(work_polys)
        row["score"] = max(float(item.get("score") or 0) for item in group)
        absorbed_ids = [
            item.get("candidate_id")
            for item in group
            if item.get("candidate_id") and item.get("candidate_id") != primary_id
        ]
        if absorbed_ids:
            row["supplier_fragment_merged_ids"] = absorbed_ids
        if tag_role_evidence:
            evidence = list(row.get("role_evidence") or [])
            if "SUPPLIER_FRAGMENT_MERGE" not in evidence:
                evidence.append("SUPPLIER_FRAGMENT_MERGE")
            row["role_evidence"] = evidence
        if primary_id:
            for item in group:
                cid = item.get("candidate_id")
                if cid and cid != primary_id:
                    remap[cid] = primary_id
        merged.append(row)
    return merged, remap


def occlusion_sets(labels: list[dict]) -> dict[str, dict]:
    """检测框重叠时，若调用方给出叠放顺序，上层从下层可见区扣除。顺序不明则重叠区标为争议。"""
    result = {item["candidate_id"]: {"occluders": [], "ambiguous": []} for item in labels}
    for i, a in enumerate(labels):
        for b in labels[i + 1 :]:
            if _boxes_overlap(a["polygon_raw"], b["polygon_raw"]):
                order = a.get("stack_order")
                other = b.get("stack_order")
                if order is not None and other is not None and order != other:
                    upper, lower = (a, b) if order > other else (b, a)
                    result[lower["candidate_id"]]["occluders"].append(upper["polygon_raw"])
                else:
                    inter = _overlap_quad(a["polygon_raw"], b["polygon_raw"])
                    if inter is not None:
                        result[a["candidate_id"]]["ambiguous"].append(inter)
                        result[b["candidate_id"]]["ambiguous"].append(inter)
    return result


def _boxes_overlap(a, b) -> bool:
    ax1, ay1, ax2, ay2 = polygon_bounds(a)
    bx1, by1, bx2, by2 = polygon_bounds(b)
    return ax1 < bx2 and bx1 < ax2 and ay1 < by2 and by1 < ay2


def _overlap_quad(a, b) -> list | None:
    ax1, ay1, ax2, ay2 = polygon_bounds(a)
    bx1, by1, bx2, by2 = polygon_bounds(b)
    x1, y1 = max(ax1, bx1), max(ay1, by1)
    x2, y2 = min(ax2, bx2), min(ay2, by2)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return quad_from_box(x1, y1, x2, y2)


def empty_matrix() -> list[float]:
    return identity()
