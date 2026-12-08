from __future__ import annotations

import math
from typing import Iterable, Sequence


Point = Sequence[float]
Matrix = Sequence[float]


def scale_matrix(sx: float, sy: float, tx: float = 0.0, ty: float = 0.0) -> list[float]:
    return [sx, 0.0, tx, 0.0, sy, ty, 0.0, 0.0, 1.0]


def identity() -> list[float]:
    return scale_matrix(1.0, 1.0)


def multiply(a: Matrix, b: Matrix) -> list[float]:
    out = [0.0] * 9
    for r in range(3):
        for c in range(3):
            out[r * 3 + c] = sum(a[r * 3 + k] * b[k * 3 + c] for k in range(3))
    return out


def apply_point(matrix: Matrix, x: float, y: float) -> tuple[float, float]:
    z = matrix[6] * x + matrix[7] * y + matrix[8]
    if not math.isfinite(z) or abs(z) < 1e-12:
        raise ValueError("degenerate homography")
    rx = (matrix[0] * x + matrix[1] * y + matrix[2]) / z
    ry = (matrix[3] * x + matrix[4] * y + matrix[5]) / z
    if not math.isfinite(rx) or not math.isfinite(ry):
        raise ValueError("non-finite mapped point")
    return rx, ry


def apply_polygon(matrix: Matrix, polygon: Sequence[Point]) -> list[list[float]]:
    return [[*apply_point(matrix, p[0], p[1])] for p in polygon]


def invert_affine(matrix: Matrix) -> list[float]:
    """求 3×3 仿射（底行为 0 0 1）的逆。透视矩阵用伴随。"""
    a, b, c, d, e, f, g, h, i = matrix
    if abs(g) < 1e-12 and abs(h) < 1e-12 and abs(i - 1) < 1e-9:
        det = a * e - b * d
        if abs(det) < 1e-12:
            raise ValueError("degenerate affine")
        inv = [
            e / det, -b / det, (b * f - c * e) / det,
            -d / det, a / det, (c * d - a * f) / det,
            0.0, 0.0, 1.0,
        ]
        return inv
    return invert_homography(matrix)


def invert_homography(matrix: Matrix) -> list[float]:
    a = list(matrix)
    det = (
        a[0] * (a[4] * a[8] - a[5] * a[7])
        - a[1] * (a[3] * a[8] - a[5] * a[6])
        + a[2] * (a[3] * a[7] - a[4] * a[6])
    )
    if abs(det) < 1e-12:
        raise ValueError("degenerate homography")
    inv = [
        (a[4] * a[8] - a[5] * a[7]) / det,
        (a[2] * a[7] - a[1] * a[8]) / det,
        (a[1] * a[5] - a[2] * a[4]) / det,
        (a[5] * a[6] - a[3] * a[8]) / det,
        (a[0] * a[8] - a[2] * a[6]) / det,
        (a[2] * a[3] - a[0] * a[5]) / det,
        (a[3] * a[7] - a[4] * a[6]) / det,
        (a[1] * a[6] - a[0] * a[7]) / det,
        (a[0] * a[4] - a[1] * a[3]) / det,
    ]
    return inv


def letterbox_params(src_w: int, src_h: int, dst: int) -> tuple[float, float, float]:
    """返回 (scale, pad_x, pad_y)。模型坐标减去 pad 再除以 scale 得到源图坐标。"""
    scale = min(dst / src_w, dst / src_h)
    new_w = src_w * scale
    new_h = src_h * scale
    pad_x = (dst - new_w) / 2.0
    pad_y = (dst - new_h) / 2.0
    return scale, pad_x, pad_y


def model_point_to_raw(
    x: float,
    y: float,
    *,
    work_w: int,
    work_h: int,
    raw_w: int,
    raw_h: int,
    model_size: int,
) -> tuple[float, float]:
    scale, pad_x, pad_y = letterbox_params(work_w, work_h, model_size)
    wx = (x - pad_x) / scale
    wy = (y - pad_y) / scale
    work_to_raw = work_matrix(work_w, work_h, raw_w, raw_h)
    return apply_point(work_to_raw, wx, wy)


def work_matrix(work_w: int, work_h: int, raw_w: int, raw_h: int) -> list[float]:
    sx = raw_w / work_w if work_w else 1.0
    sy = raw_h / work_h if work_h else 1.0
    return scale_matrix(sx, sy)


def work_size_for(raw_w: int, raw_h: int, long_side: int) -> tuple[int, int, list[float]]:
    scale = long_side / max(raw_w, raw_h)
    work_w = max(1, int(round(raw_w * scale)))
    work_h = max(1, int(round(raw_h * scale)))
    return work_w, work_h, work_matrix(work_w, work_h, raw_w, raw_h)


def exif_matrix(orientation: int, width: int, height: int) -> tuple[list[float], int, int]:
    """编码像素到 EXIF 校正后原图的仿射。返回矩阵与校正后宽高。"""
    if orientation == 2:
        return [-1.0, 0.0, width - 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], width, height
    if orientation == 3:
        return [-1.0, 0.0, width - 1.0, 0.0, -1.0, height - 1.0, 0.0, 0.0, 1.0], width, height
    if orientation == 4:
        return [1.0, 0.0, 0.0, 0.0, -1.0, height - 1.0, 0.0, 0.0, 1.0], width, height
    if orientation == 5:
        return [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0], height, width
    if orientation == 6:
        return [0.0, -1.0, height - 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0], height, width
    if orientation == 7:
        return [0.0, -1.0, height - 1.0, -1.0, 0.0, width - 1.0, 0.0, 0.0, 1.0], height, width
    if orientation == 8:
        return [0.0, 1.0, 0.0, -1.0, 0.0, width - 1.0, 0.0, 0.0, 1.0], height, width
    return identity(), width, height


def polygon_bounds(polygon: Sequence[Point]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    return min(xs), min(ys), max(xs), max(ys)


def clip_box(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> tuple[int, int, int, int] | None:
    left = max(0, math.floor(min(x1, x2)))
    top = max(0, math.floor(min(y1, y2)))
    right = min(w, math.ceil(max(x1, x2)))
    bottom = min(h, math.ceil(max(y1, y2)))
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def quad_from_box(x1: float, y1: float, x2: float, y2: float) -> list[list[float]]:
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def reading_quad(polygon: Sequence[Point]) -> list[list[float]] | None:
    """把文字框排成左上、右上、右下、左下。退化或少于四个点时不编造区域。"""
    if not polygon or len(polygon) < 4:
        return None
    try:
        points = [(float(point[0]), float(point[1])) for point in polygon]
    except (TypeError, ValueError, IndexError):
        return None
    if len(points) == 4:
        corners = points
    else:
        corners = [
            min(points, key=lambda item: item[0] + item[1]),
            max(points, key=lambda item: item[0] - item[1]),
            max(points, key=lambda item: item[0] + item[1]),
            min(points, key=lambda item: item[0] - item[1]),
        ]
    ordered = _order_quad(corners)
    if ordered is None or polygon_area(ordered) < 1:
        return None
    return [[round(point[0], 2), round(point[1], 2)] for point in ordered]


def _order_quad(points: Sequence[Point]) -> list[tuple[float, float]] | None:
    top_left = min(points, key=lambda item: (item[0] + item[1], item[0]))
    bottom_right = max(points, key=lambda item: (item[0] + item[1], item[0]))
    top_right = max(points, key=lambda item: (item[0] - item[1], item[0]))
    bottom_left = min(points, key=lambda item: (item[0] - item[1], item[0]))
    ordered = [top_left, top_right, bottom_right, bottom_left]
    unique = {(round(point[0], 3), round(point[1], 3)) for point in ordered}
    if len(unique) < 4:
        return None
    return ordered


def polygon_area(polygon: Sequence[Point]) -> float:
    if len(polygon) < 3:
        return 0.0
    acc = 0.0
    for i, p in enumerate(polygon):
        q = polygon[(i + 1) % len(polygon)]
        acc += p[0] * q[1] - q[0] * p[1]
    return abs(acc) * 0.5


def point_in_polygon(x: float, y: float, polygon: Sequence[Point]) -> bool:
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xinter = (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1
            if x < xinter:
                inside = not inside
    return inside


def centroid(polygon: Sequence[Point]) -> tuple[float, float]:
    return sum(p[0] for p in polygon) / len(polygon), sum(p[1] for p in polygon) / len(polygon)


def _segments_intersect(a1: Point, a2: Point, b1: Point, b2: Point) -> bool:
    def orient(p, q, r) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    def on_seg(p, q, r) -> bool:
        return (
            min(p[0], r[0]) - 1e-6 <= q[0] <= max(p[0], r[0]) + 1e-6
            and min(p[1], r[1]) - 1e-6 <= q[1] <= max(p[1], r[1]) + 1e-6
        )

    o1, o2 = orient(a1, a2, b1), orient(a1, a2, b2)
    o3, o4 = orient(b1, b2, a1), orient(b1, b2, a2)
    if o1 * o2 < 0 and o3 * o4 < 0:
        return True
    if abs(o1) < 1e-9 and on_seg(a1, b1, a2):
        return True
    if abs(o2) < 1e-9 and on_seg(a1, b2, a2):
        return True
    if abs(o3) < 1e-9 and on_seg(b1, a1, b2):
        return True
    if abs(o4) < 1e-9 and on_seg(b1, a2, b2):
        return True
    return False


def self_intersects(polygon: Sequence[Point]) -> bool:
    n = len(polygon)
    if n < 4:
        return False
    for i in range(n):
        a1, a2 = polygon[i], polygon[(i + 1) % n]
        for j in range(i + 1, n):
            if abs(i - j) <= 1 or (i == 0 and j == n - 1):
                continue
            b1, b2 = polygon[j], polygon[(j + 1) % n]
            if _segments_intersect(a1, a2, b1, b2):
                return True
    return False


def polygon_inside_image(polygon: Sequence[Point], width: int, height: int, tol: float = 1.0) -> bool:
    return all(-tol <= p[0] <= width + tol and -tol <= p[1] <= height + tol for p in polygon)


def iou_quad(a: Sequence[Point], b: Sequence[Point]) -> float:
    """轴对齐外接框 IoU，用作码合并预筛。"""
    ax1, ay1, ax2, ay2 = polygon_bounds(a)
    bx1, by1, bx2, by2 = polygon_bounds(b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def coverage(inner: Sequence[Point], outer: Sequence[Point]) -> float:
    area = polygon_area(inner)
    if area <= 1e-6:
        return 0.0
    cx, cy = centroid(inner)
    if not point_in_polygon(cx, cy, outer):
        # 中心不在外轮廓内时，用角点落入比例近似覆盖率。
        hits = sum(1 for p in inner if point_in_polygon(p[0], p[1], outer))
        return hits / len(inner)
    # 角点全部落入视为高覆盖；否则按落入角点比例。
    hits = sum(1 for p in inner if point_in_polygon(p[0], p[1], outer))
    return hits / len(inner)


def order_polygons(items: Iterable[dict], key_poly: str = "polygon_raw") -> list[dict]:
    def sort_key(item: dict) -> tuple:
        poly = item.get(key_poly) or [[0, 0]]
        x1, y1, _, _ = polygon_bounds(poly)
        return (y1, x1, item.get("candidate_id") or item.get("label_id") or "")

    return sorted(items, key=sort_key)


def translate_matrix(tx: float, ty: float) -> list[float]:
    return scale_matrix(1.0, 1.0, tx, ty)


def roundtrip_error(matrix: Matrix, points: Sequence[Point]) -> float:
    inv = invert_homography(matrix)
    worst = 0.0
    for p in points:
        q = apply_point(matrix, p[0], p[1])
        back = apply_point(inv, q[0], q[1])
        worst = max(worst, math.hypot(back[0] - p[0], back[1] - p[1]))
    return worst


def supplier_fragment_merge_enabled(profile: dict | None) -> bool:
    if not profile:
        return True
    value = profile.get("supplier_fragment_merge_enabled", True)
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "no", "off"}
    return bool(value)


def supplier_fragments_related(
    poly_a: Sequence[Point],
    poly_b: Sequence[Point],
    profile: dict | None,
    *,
    image_height: int | None = None,
) -> bool:
    """判断两个 supplier 框是否应视为同一张物理标签的碎片。"""
    if not supplier_fragment_merge_enabled(profile):
        return False
    profile = profile or {}
    if iou_quad(poly_a, poly_b) >= float(profile.get("supplier_fragment_iou_min", 0.15)):
        return True
    contain_min = float(profile.get("supplier_fragment_contain_min", 0.85))
    ax1, ay1, ax2, ay2 = polygon_bounds(poly_a)
    bx1, by1, bx2, by2 = polygon_bounds(poly_b)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    if area_a > 0 and area_b > 0:
        if area_a <= area_b and coverage(poly_a, poly_b) >= contain_min:
            return True
        if area_b < area_a and coverage(poly_b, poly_a) >= contain_min:
            return True
    overlap_min = float(profile.get("supplier_fragment_overlap_min", 0.6))
    gap_px = float(profile.get("supplier_fragment_gap_px", 48))
    gap_ratio = float(profile.get("supplier_fragment_gap_height_ratio", 0.08))
    w_a, h_a = ax2 - ax1, ay2 - ay1
    w_b, h_b = bx2 - bx1, by2 - by1
    h_ov = max(0.0, min(ay2, by2) - max(ay1, by1))
    w_ov = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    w_overlap_ratio = w_ov / min(w_a, w_b) if min(w_a, w_b) > 0 else 0.0
    h_overlap_ratio = h_ov / min(h_a, h_b) if min(h_a, h_b) > 0 else 0.0
    avg_h = (h_a + h_b) / 2.0
    max_gap = max(gap_px, gap_ratio * avg_h)
    if w_overlap_ratio >= overlap_min:
        if ay2 <= by1:
            gap = by1 - ay2
        elif by2 <= ay1:
            gap = ay1 - by2
        else:
            gap = 0.0
        tall = max(h_a, h_b)
        short = min(h_a, h_b)
        height_ratio = (short / tall) if tall > 0 else 1.0
        if height_ratio <= float(profile.get("supplier_fragment_companion_height_ratio_max", 0.25)):
            sep_limit = float(profile.get("supplier_fragment_companion_gap_px", 400))
            img_h = image_height or int(profile.get("_image_height") or 0)
            if img_h > 0:
                sep_limit = max(
                    sep_limit,
                    float(profile.get("supplier_fragment_companion_gap_ratio", 0.35)) * img_h,
                )
            return gap <= sep_limit
        return gap <= max_gap
    if h_overlap_ratio >= overlap_min:
        if ax2 <= bx1:
            gap = bx1 - ax2
        elif bx2 <= ax1:
            gap = ax1 - bx2
        else:
            gap = 0.0
        return gap <= max_gap
    # 宽扁误检条（如 1247×135）与下方主标：水平重叠够、高度悬殊、垂向距离仍在同图容差内
    companion_overlap = float(profile.get("supplier_fragment_companion_overlap_min", 0.35))
    companion_height_max = float(profile.get("supplier_fragment_companion_height_ratio_max", 0.25))
    if w_overlap_ratio >= companion_overlap:
        tall = max(h_a, h_b)
        short = min(h_a, h_b)
        if tall > 0 and (short / tall) <= companion_height_max:
            if ay2 <= by1:
                sep = by1 - ay2
            elif by2 <= ay1:
                sep = ay1 - by2
            else:
                sep = 0.0
            sep_limit = float(profile.get("supplier_fragment_companion_gap_px", 400))
            img_h = image_height or int(profile.get("_image_height") or 0)
            if img_h > 0:
                sep_limit = max(
                    sep_limit,
                    float(profile.get("supplier_fragment_companion_gap_ratio", 0.35)) * img_h,
                )
            if sep <= sep_limit:
                return True
    return False


def union_bounds_quad(polygons: Sequence[Sequence[Point]]) -> list[list[float]]:
    xs: list[float] = []
    ys: list[float] = []
    for poly in polygons:
        x1, y1, x2, y2 = polygon_bounds(poly)
        xs.extend((x1, x2))
        ys.extend((y1, y2))
    if not xs:
        return quad_from_box(0, 0, 0, 0)
    return quad_from_box(min(xs), min(ys), max(xs), max(ys))
