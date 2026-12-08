"""供应商 ROI 内的一次性几何视图：同行、续行、宽列同行取值与表头拼接。"""

from __future__ import annotations

from typing import Callable


def _poly_bounds(block: dict) -> tuple[float, float, float, float] | None:
    poly = block.get("polygon_roi") or block.get("polygon_raw")
    if not poly or len(poly) < 1:
        return None
    try:
        xs = [float(p[0]) for p in poly]
        ys = [float(p[1]) for p in poly]
    except (TypeError, ValueError, IndexError):
        return None
    return min(xs), min(ys), max(xs), max(ys)


def _prepare_blocks(blocks: list[dict]) -> list[dict]:
    out = []
    for block in blocks or []:
        if not (block.get("text") or "").strip():
            continue
        bounds = _poly_bounds(block)
        if bounds is None:
            continue
        x1, y1, x2, y2 = bounds
        out.append({
            **block,
            "_x1": x1,
            "_y1": y1,
            "_x2": x2,
            "_y2": y2,
            "_h": max(1.0, y2 - y1),
            "_cx": (x1 + x2) / 2,
            "_cy": (y1 + y2) / 2,
        })
    out.sort(key=lambda item: (item["_y1"], item["_x1"], item.get("block_id", "")))
    return out


def _same_line(block: dict, others: list[dict]) -> bool:
    y1 = min(item["_y1"] for item in others)
    y2 = max(item["_y2"] for item in others)
    line_h = max(y2 - y1, 1.0)
    overlap = min(block["_y2"], y2) - max(block["_y1"], y1)
    if overlap <= 0:
        return False
    overlap_ratio = overlap / max(block["_h"], line_h, 1.0)
    cy_block = (block["_y1"] + block["_y2"]) / 2
    cy_line = (y1 + y2) / 2
    center_gap = abs(cy_block - cy_line)
    heights = sorted(item["_h"] for item in others)
    median = heights[len(heights) // 2]
    tall_mismatch = block["_h"] > median * 2.8 or median > block["_h"] * 2.8
    if overlap_ratio >= 0.35 and center_gap <= max(median, block["_h"], 8.0) * 0.65:
        return not tall_mismatch or overlap_ratio >= 0.5
    if overlap_ratio < 0.45:
        return False
    return not tall_mismatch


def _group_rows(prepared: list[dict]) -> list[list[dict]]:
    rows: list[list[dict]] = []
    for block in prepared:
        placed = False
        for row in rows:
            if _same_line(block, row):
                row.append(block)
                placed = True
                break
        if not placed:
            rows.append([block])
    for row in rows:
        row.sort(key=lambda item: item["_x1"])
    return rows


class LabelSpatialLayout:
    """同一标签 ROI 内的几何分行，供规则 OCR 与角色绑定复用。"""

    def __init__(self, blocks: list[dict], *, label_bounds: tuple | None = None):
        self.prepared = _prepare_blocks(blocks)
        self.rows = _group_rows(self.prepared)
        self._row_for_id: dict[str, int] = {}
        for index, row in enumerate(self.rows):
            for block in row:
                bid = block.get("block_id")
                if bid:
                    self._row_for_id[bid] = index
        heights = [block["_h"] for block in self.prepared]
        self._median_h = sorted(heights)[len(heights) // 2] if heights else 12.0
        x1, y1, x2, y2 = label_bounds or (0, 0, 1, 1)
        self._label_h = max(1.0, y2 - y1)

    @classmethod
    def from_blocks(cls, blocks: list[dict], *, label_bounds: tuple | None = None) -> LabelSpatialLayout:
        return cls(blocks, label_bounds=label_bounds)

    def as_display_lines(self) -> list[dict]:
        return [{"blocks": list(row)} for row in self.rows]

    def row_index(self, block_id: str) -> int | None:
        return self._row_for_id.get(block_id)

    def blocks_in_row(self, row_index: int) -> list[dict]:
        if row_index < 0 or row_index >= len(self.rows):
            return []
        return list(self.rows[row_index])

    def blocks_in_same_row(self, seed_blocks: list[dict]) -> list[dict]:
        indices = {self._row_for_id.get(block.get("block_id") or "") for block in seed_blocks}
        indices.discard(None)
        if not indices:
            return list(seed_blocks)
        if len(indices) > 1:
            return list(seed_blocks)
        return self.blocks_in_row(next(iter(indices)))

    def near_line(self, current: list[dict], nxt: list[dict]) -> bool:
        if not current or not nxt:
            return False
        bottom = max(item["_y2"] for item in current)
        top = min(item["_y1"] for item in nxt)
        height = max(item["_h"] for item in current)
        return 0 <= top - bottom <= height * 1.3

    def associated(self, current: list[dict], nxt: list[dict]) -> bool:
        if not self.near_line(current, nxt):
            return False
        left = min(item["_x1"] for item in current)
        right = max(item["_x2"] for item in current)
        nxt_left = min(item["_x1"] for item in nxt)
        width = max(right - left, 1.0)
        if nxt_left < left - width * 0.5:
            return False
        return nxt_left <= right + width

    def can_stitch_header(self, upper: list[dict], lower: list[dict], *, has_anchor) -> bool:
        if not self.associated(upper, lower):
            return False
        upper_ids = {block.get("block_id") for block in upper}
        lower_ids = {block.get("block_id") for block in lower}
        if upper_ids & lower_ids:
            return False
        upper_text = "".join(block.get("text") or "" for block in upper)
        lower_text = "".join(block.get("text") or "" for block in lower)
        if any(ch.isdigit() for ch in upper_text):
            return False
        if ":" in lower_text or "：" in lower_text:
            return False
        if has_anchor(lower_text):
            return True
        compact = (upper_text + lower_text).strip()
        return bool(compact) and not any(ch.isdigit() for ch in compact) and len(compact) <= 24

    def value_after_anchor_in_row(
        self,
        anchor_blocks: list[dict],
        *,
        join_line: Callable,
        value_after: Callable,
        find_anchors: Callable | None = None,
    ) -> tuple[str, int, list[dict], list] | None:
        if not anchor_blocks:
            return None
        row = self.blocks_in_same_row(anchor_blocks)
        anchor_right = max(block["_x2"] for block in anchor_blocks)
        gap_tol = max(self._median_h * 0.45, 4.0)
        tail = [block for block in row if block["_x1"] >= anchor_right - gap_tol]
        if len(tail) <= len(anchor_blocks):
            wider = [block for block in row if block["_x1"] >= min(b["_x1"] for b in anchor_blocks)]
            if len(wider) > len(tail):
                tail = wider
        tail.sort(key=lambda item: item["_x1"])
        text, char_map = join_line(tail)
        anchor_text, _ = join_line(anchor_blocks)
        cursor = text.find(anchor_text)
        if cursor < 0:
            cursor = 0
            for block in anchor_blocks:
                part = block.get("text") or ""
                idx = text.find(part, cursor)
                if idx >= 0:
                    cursor = idx + len(part)
        value_end = len(text)
        if find_anchors is not None:
            for hit in find_anchors(text):
                if hit["start"] > cursor:
                    value_end = min(value_end, hit["start"])
        raw, value_start = value_after(text, cursor, value_end)
        if not raw:
            return None
        return raw, value_start, tail, char_map


def merge_header_lines(
    upper_text: str,
    upper_map: list,
    lower_text: str,
    lower_map: list,
    *,
    same_cell: bool = True,
) -> tuple[str, list]:
    if same_cell:
        return f"{upper_text}{lower_text}", list(upper_map) + list(lower_map)
    text = f"{upper_text}\n{lower_text}"
    char_map = list(upper_map) + [None] + list(lower_map)
    return text, char_map


def value_needs_continuation(key: str, raw: str, *, norm_date) -> bool:
    if key not in {"production_date", "expiry_date", "batch_no"}:
        return False
    text = (raw or "").strip()
    if not text:
        return False
    if key in {"production_date", "expiry_date"}:
        if norm_date(text):
            return False
        return bool(text) and any(ch.isdigit() for ch in text)
    return text.endswith(("-", "/", ".", " ")) or (" " in text and norm_date(text) is None)


def collect_value_continuation(
    layout: LabelSpatialLayout,
    key: str,
    raw: str,
    source_blocks: list[dict],
    line_index: int,
    *,
    join_line: Callable,
    norm_date,
    can_continue: Callable,
    find_anchors: Callable,
) -> tuple[str, list[dict], list] | None:
    if line_index + 1 >= len(layout.rows):
        return None
    if not value_needs_continuation(key, raw, norm_date=norm_date):
        return None
    next_row = layout.rows[line_index + 1]
    current_row = layout.rows[line_index]
    if not layout.associated(current_row, next_row):
        return None
    next_text, next_map = join_line(next_row)
    if not can_continue(next_text) or find_anchors(next_text):
        return None
    fragment = next_text.strip(" ：:;，,")
    if not fragment:
        return None
    if key in {"production_date", "expiry_date"}:
        merged = f"{raw.strip()}{fragment}"
        if norm_date(merged) is None and norm_date(f"{raw.strip()}-{fragment}") is None:
            merged_sep = f"{raw.strip()}-{fragment}" if not raw.rstrip().endswith("-") else f"{raw.strip()}{fragment}"
            merged = merged_sep
        if norm_date(merged) is None:
            return None
        return merged, list(source_blocks) + list(next_row), next_map
    merged = f"{raw.rstrip()}{fragment}"
    return merged, list(source_blocks) + list(next_row), next_map