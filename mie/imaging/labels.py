from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np

from mie.imaging.geometry import (
    apply_point,
    clip_box,
    coverage,
    identity,
    invert_homography,
    point_in_polygon,
    polygon_area,
    polygon_bounds,
    quad_from_box,
    roundtrip_error,
    scale_matrix,
    translate_matrix,
)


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
    """沿候选外沿收边。不可靠时回退保守框，并记录来源。"""
    h, w = raw_bgr.shape[:2]
    window = search_window(polygon, w, h, profile)
    if window is None:
        return {"ok": False, "reason": "WINDOW_EMPTY", "polygon_raw": [list(map(float, p)) for p in polygon]}
    left, top, right, bottom = window
    crop = raw_bgr[top:bottom, left:right]
    fitted, support = _fit_quad(crop)
    source = "CV_CONTOUR"
    reason = None
    if fitted is None or support < 0.35:
        x1, y1, x2, y2 = polygon_bounds(polygon)
        box = clip_box(x1, y1, x2, y2, w, h)
        if box is None:
            return {"ok": False, "reason": "WINDOW_EMPTY", "polygon_raw": [list(map(float, p)) for p in polygon]}
        polygon_raw = quad_from_box(*box)
        source = "SAFE_RECT"
        reason = "CROP_GEOMETRY_FALLBACK"
    else:
        polygon_raw = [[p[0] + left, p[1] + top] for p in fitted]
        if not _quad_sane(polygon_raw, polygon):
            x1, y1, x2, y2 = polygon_bounds(polygon)
            box = clip_box(x1, y1, x2, y2, w, h)
            polygon_raw = quad_from_box(*box) if box else polygon_raw
            source = "SAFE_RECT"
            reason = "CROP_GEOMETRY_FALLBACK"
    return {
        "ok": True,
        "polygon_raw": [[float(p[0]), float(p[1])] for p in polygon_raw],
        "geometry_source": source,
        "edge_support": support,
        "window": [left, top, right, bottom],
        "reason": reason,
    }


def _fit_quad(crop: np.ndarray) -> tuple[list | None, float]:
    if crop.size == 0:
        return None, 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 140)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0.0
    h, w = gray.shape[:2]
    area_img = float(h * w)
    best = None
    best_score = 0.0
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
        # 靠近窗口外侧、面积合理的轮廓优先。
        margin = _border_distance(ordered, w, h)
        score = min(1.0, area / area_img) * 0.7 + max(0.0, 1.0 - margin / 40.0) * 0.3
        if score > best_score:
            best_score = score
            best = ordered
    return best, best_score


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


def _quad_sane(fitted: list, original: Sequence[Sequence[float]]) -> bool:
    if polygon_area(fitted) < 16:
        return False
    fx1, fy1, fx2, fy2 = polygon_bounds(fitted)
    ox1, oy1, ox2, oy2 = polygon_bounds(original)
    # 拟合结果不应远离检测框。
    if fx1 < ox1 - 80 or fy1 < oy1 - 80 or fx2 > ox2 + 80 or fy2 > oy2 + 80:
        return False
    return True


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


def _fill(mask: np.ndarray, polygon: Sequence[Sequence[float]], value: int) -> None:
    if len(polygon) < 3:
        return
    pts = np.array([[int(round(p[0])), int(round(p[1]))] for p in polygon], dtype=np.int32)
    cv2.fillPoly(mask, [pts], int(value))


def mask_regions(mask: np.ndarray) -> list[dict]:
    contours, hierarchy = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    hierarchy = hierarchy[0]
    regions = []
    for idx, contour in enumerate(contours):
        if hierarchy[idx][3] != -1:
            continue
        outer = [[float(p[0][0]), float(p[0][1])] for p in contour]
        if len(outer) < 3:
            continue
        holes = []
        child = hierarchy[idx][2]
        while child != -1:
            hole = [[float(p[0][0]), float(p[0][1])] for p in contours[child]]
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
) -> dict:
    """输出安全三通道 ROI、二值掩码和 raw/roi 互逆矩阵。"""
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
    # 插值前先把非安全像素填成中性背景，避免邻贴文字混入边缘。
    source = _neutralize_full(raw_bgr, visible_mask, neutral)
    safe = cv2.warpPerspective(
        source,
        np.array(matrix_raw_to_roi, dtype=np.float64).reshape(3, 3),
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=neutral,
    )
    mask_u8 = cv2.warpPerspective(
        visible_mask,
        np.array(matrix_raw_to_roi, dtype=np.float64).reshape(3, 3),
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
        return {"crop_status": "UNAVAILABLE", "reason": "CROP_GEOMETRY_FALLBACK", "mapping_error_px": error}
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


def _neutralize_full(raw_bgr: np.ndarray, mask: np.ndarray, neutral: tuple) -> np.ndarray:
    image = raw_bgr.copy()
    image[mask == 0] = neutral
    return image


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
    """按可见覆盖率把物理码绑定到唯一候选。跨框或只落在扩边时保留争议。"""
    hits = []
    cx, cy = (sum(p[0] for p in code_quad) / 4.0, sum(p[1] for p in code_quad) / 4.0)
    for cand in candidates:
        poly = cand["polygon_raw"]
        cover = coverage(code_quad, poly)
        center_in = point_in_polygon(cx, cy, poly)
        if cover >= cover_min and center_in:
            hits.append((cover, cand))
    if len(hits) == 1:
        return {"owner_status": "BOUND", "owner_candidate_id": hits[0][1]["candidate_id"], "coverage": hits[0][0]}
    if len(hits) > 1:
        return {"owner_status": "CONFLICT", "owner_candidate_id": None, "coverage": max(h[0] for h in hits)}
    return {"owner_status": "UNBOUND", "owner_candidate_id": None, "coverage": 0.0}


def protocol_of(payload: str, protocols: dict) -> tuple[str | None, str]:
    text = payload or ""
    for role, rule in protocols.items():
        prefix = rule.get("prefix", "")
        if prefix and text.startswith(prefix):
            length = len(text)
            if rule.get("min_length", 1) <= length <= rule.get("max_length", 256):
                return role, "VALID"
            return role, "INVALID"
    if text.startswith("STK") or text.startswith("PPR"):
        return None, "INVALID"
    return None, "UNCONFIGURED"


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
