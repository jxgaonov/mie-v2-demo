"""供应商 ROI 内的一次性几何视图：同行、续行、宽列同行取值与表头拼接。"""

from __future__ import annotations

import re
import unicodedata
from typing import Callable

# 值区内印刷小标题（非具体品名），跨行拼接或同行 tail 时应剔除。
_MATERIAL_NAME_CAPTION_HEADS = ("食品原料", "原料", "半成品", "成品", "食品添加剂")
_MATERIAL_NAME_CAPTION_EN = re.compile(
    r"^(?:food\s*material|raw\s*material|product\s*name)\b",
    re.I,
)
_QUANTITY_LEFT_LABEL_RE = re.compile(
    r"数量|净含量|净重|毛重|每包|每袋|规格",
    re.I,
)
# 二维码/纸板边缘幻读的内部料号样式（非标签品名）。
_INTERNAL_MATERIAL_CODE_RE = re.compile(
    r"^[A-Z]{1,6}(?:[-–—][A-Z0-9]{1,6}){1,4}$",
)
_CJK_NAME_RE = re.compile(r"[\u3400-\u9fff]")

# 仅允许验证过的表头断行成对拼接，避免宽表整行误并。
SPLIT_HEADER_FRAGMENTS = (
    ("保质期", "到期日"),
    ("保质期和", "贮存条件"),
    ("保质期及", "贮存条件"),
    ("食品生产", "许可证号"),
    ("产品执行", "标准号"),
)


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
        self._label_x1 = float(x1)
        self._label_x2 = float(x2)
        self._label_w = max(1.0, float(x2) - float(x1))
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

    def column_follows(self, anchor_row: list[dict], next_row: list[dict], label_right: float) -> bool:
        """宽表：下一行仅在纵向紧邻且右列有内容时，视作锚词行的续行值区。"""
        bottom = max(item["_y2"] for item in anchor_row)
        top = min(item["_y1"] for item in next_row)
        height = max(
            max(item["_h"] for item in anchor_row),
            max(item["_h"] for item in next_row),
            self._median_h,
            12.0,
        )
        gap = top - bottom
        if gap > height * 2.5 or gap < -height * 1.5:
            return False
        _, right = split_row_columns(next_row, label_right, self._median_h)
        return bool(right)

    def value_cell_row_above_reason(
        self,
        upper_row: list[dict],
        anchor_row: list[dict],
        label_right: float,
        value_blocks: list[dict],
    ) -> str | None:
        """None 表示可视为同值格上一行；否则为拒绝拼接的原因码。"""
        if not upper_row or not anchor_row or not value_blocks:
            return "REJECT_NO_ROW"
        bottom = max(item["_y2"] for item in upper_row)
        top = min(item["_y1"] for item in anchor_row)
        gap = top - bottom
        tight = max(self._median_h * 1.55, 12.0)
        if gap > tight:
            return "REJECT_GAP_TOO_LARGE"
        if gap < -self._median_h * 0.5:
            return "REJECT_ROW_OVERLAP"
        value_left = min(item.get("_x1", 0.0) for item in value_blocks)
        upper_picks = _value_column_row_blocks(upper_row, label_right, self._median_h, value_left)
        if not upper_picks:
            return "REJECT_NO_UPPER_VALUE"
        overlap = _blocks_x_overlap_ratio(upper_picks, value_blocks)
        if overlap < 0.22:
            return "REJECT_X_MISALIGN"
        return None

    def same_value_cell_row_above(
        self,
        upper_row: list[dict],
        anchor_row: list[dict],
        label_right: float,
        value_blocks: list[dict],
    ) -> bool:
        """同一右列值格内、上一印刷行（紧间距 + 值区横向对齐），不是「上一业务行随便拼」。"""
        return self.value_cell_row_above_reason(upper_row, anchor_row, label_right, value_blocks) is None

    def can_stitch_header(self, upper: list[dict], lower: list[dict], *, has_anchor) -> bool:
        if not self.associated(upper, lower):
            return False
        upper_ids = {block.get("block_id") for block in upper}
        lower_ids = {block.get("block_id") for block in lower}
        if upper_ids & lower_ids:
            return False
        upper_text = _blocks_plain(upper)
        lower_text = _blocks_plain(lower)
        if any(ch.isdigit() for ch in upper_text + lower_text):
            return False
        if ":" in lower_text or "：" in lower_text:
            return False
        for left, right in SPLIT_HEADER_FRAGMENTS:
            if left in upper_text and right in lower_text:
                return True
        return False

    def value_after_anchor_in_row(
        self,
        anchor_blocks: list[dict],
        *,
        join_line: Callable,
        value_after: Callable,
        find_anchors: Callable | None = None,
        anchor_char_end: int | None = None,
    ) -> tuple[str, int, list[dict], list] | None:
        if not anchor_blocks:
            return None
        row = self.blocks_in_same_row(anchor_blocks)
        anchor_right = max(block["_x2"] for block in anchor_blocks)
        gap_tol = max(self._median_h * 0.45, 4.0)
        label_right = row_label_edge(anchor_blocks, self._median_h)
        left_col, right_col = split_row_columns(row, label_right, self._median_h)
        anchor_in_label_band = max(block["_x2"] for block in anchor_blocks) <= label_right + gap_tol
        if right_col and anchor_in_label_band:
            try:
                from mie.recognition import norm_batch, norm_date
            except ImportError:
                norm_date = norm_batch = None
            dated = []
            if norm_date:
                dated = [
                    block
                    for block in right_col
                    if norm_date((block.get("text") or "").strip())
                ]
            if dated:
                tail = sorted(dated, key=lambda item: item["_x1"])
            elif norm_batch:
                batched = [
                    block
                    for block in right_col
                    if norm_batch((block.get("text") or "").strip())
                ]
                tail = sorted(batched or right_col, key=lambda item: item["_x1"])
            else:
                tail = sorted(right_col, key=lambda item: item["_x1"])
        else:
            tail = [block for block in row if block["_x1"] >= anchor_right - gap_tol]
            if len(tail) <= len(anchor_blocks):
                wider = [block for block in row if block["_x1"] >= min(b["_x1"] for b in anchor_blocks)]
                if len(wider) > len(tail):
                    tail = wider
            tail.sort(key=lambda item: item["_x1"])
        text, char_map = join_line(tail)
        anchor_text, _ = join_line(anchor_blocks)
        if anchor_char_end is not None and 0 <= anchor_char_end <= len(text):
            cursor = anchor_char_end
        else:
            cursor = text.find(anchor_text)
            if cursor < 0:
                cursor = 0
                for block in anchor_blocks:
                    part = block.get("text") or ""
                    idx = text.find(part, cursor)
                    if idx >= 0:
                        cursor = idx + len(part)
            else:
                cursor += len(anchor_text)
        value_end = len(text)
        if find_anchors is not None:
            for hit in find_anchors(text):
                if hit["start"] > cursor:
                    value_end = min(value_end, hit["start"])
        raw, value_start = value_after(text, cursor, value_end)
        if not raw:
            return None
        if find_anchors is not None:
            tail = clip_blocks_before_foreign_field(tail, find_anchors)
            trimmed, _ = join_line(tail)
            end = value_start + len(raw)
            if end > len(trimmed):
                end = len(trimmed)
            pick = []
            offset = 0
            for block in tail:
                part = block.get("text") or ""
                start = offset
                offset += len(part)
                if start >= end:
                    break
                if offset > value_start:
                    pick.append(block)
            if pick:
                tail = pick
        return raw, value_start, tail, char_map


def _blocks_plain(blocks: list[dict]) -> str:
    return "".join(block.get("text") or "" for block in blocks or [])


def pairing_note(trace: list[dict] | None, code: str, *, detail: str = "", **extra) -> None:
    if trace is None:
        return
    row = {"code": code, "detail": detail or code}
    row.update({key: value for key, value in extra.items() if value is not None})
    trace.append(row)


def summarize_layout_pairing_reason(trace: list[dict] | None) -> str | None:
    if not trace:
        return None
    if any(item.get("code") == "STITCH_UNCERTAIN" for item in trace):
        return "STITCH_UNCERTAIN"
    for code in (
        "VALUE_CELL_ABOVE",
        "VALUE_CELL_BELOW",
        "VALUE_SUBLINE_STACK",
        "CLIP_FOREIGN_FIELD",
        "REFINE_STRIP_PREFIX",
        "REFINE_DROP_BLOCKS",
        "SAME_LAYOUT_ROW",
        "ANCHOR_NEXT_LINE",
        "NO_STITCH",
    ):
        if any(item.get("code") == code for item in trace):
            return code
    for item in reversed(trace):
        code = item.get("code")
        if code and not str(code).startswith("STITCH_"):
            return str(code)
    return str(trace[-1].get("code") or "UNKNOWN")


def attach_layout_pairing(candidate: dict | None, trace: list[dict] | None) -> dict | None:
    if not candidate or not trace:
        return candidate
    candidate["layout_pairing_trace"] = list(trace)
    candidate["layout_pairing_reason"] = summarize_layout_pairing_reason(trace)
    return candidate


def material_stitch_cross_row_ambiguous(
    trace: list[dict] | None,
    *,
    basis: str,
    anchor_row_index: int | None,
    value_row_index: int | None,
) -> bool:
    """跨几何行取值/纵向拼接是否在「同行关系」上拿不准，应走局部 OCR 后再决定是否拼接。"""
    if basis == "ANCHOR_NEXT_LINE":
        return True
    if not trace:
        return False
    if value_row_index is None:
        return False
    saw_row_overlap = False
    upper_row_for_prefix: int | None = None
    for step in trace:
        code = step.get("code")
        if code == "REJECT_ROW_OVERLAP":
            saw_row_overlap = True
        if code == "VALUE_CELL_ABOVE":
            upper_row_for_prefix = step.get("upper_row")
            if saw_row_overlap:
                return True
            if upper_row_for_prefix is not None and upper_row_for_prefix < value_row_index - 1:
                return True
    if "VALUE_CELL_ABOVE" in {step.get("code") for step in trace}:
        if anchor_row_index is not None and value_row_index != anchor_row_index:
            if upper_row_for_prefix is not None and upper_row_for_prefix < anchor_row_index:
                return True
    return False


def material_stitch_reread_block_ids(
    layout: LabelSpatialLayout,
    anchor_blocks: list[dict],
    value_blocks: list[dict],
    *,
    anchor_row_index: int | None,
    value_row_index: int | None,
    find_anchors: Callable,
) -> list[str]:
    """品名值格局部 OCR：仅右列值块（不含左列字段锚词），避免裁切进「产品名称」。"""
    if anchor_row_index is None and value_row_index is None:
        return [block.get("block_id") for block in value_blocks if block.get("block_id")]
    label_right = max(block.get("_x2", 0.0) for block in anchor_blocks)
    value_left = min((block.get("_x1", 0.0) for block in value_blocks), default=label_right + layout._median_h)
    row_indices = [index for index in (anchor_row_index, value_row_index) if index is not None]
    lo = max(0, min(row_indices) - 1)
    hi = max(row_indices)
    ids: list[str] = []
    seen: set[str] = set()
    for block in value_blocks:
        bid = block.get("block_id")
        if bid and bid not in seen:
            seen.add(bid)
            ids.append(bid)
    for row_index in range(lo, hi + 1):
        if row_index < 0 or row_index >= len(layout.rows):
            continue
        picks = _material_name_value_blocks_in_row(
            layout.rows[row_index],
            label_right,
            layout._median_h,
            find_anchors,
            foreign_x=None,
            label_x2=layout._label_x2,
            label_w=layout._label_w,
        )
        for block in picks:
            bid = block.get("block_id")
            if bid and bid not in seen:
                seen.add(bid)
                ids.append(bid)
    return ids


def _strip_embedded_material_anchors(raw: str, find_anchors: Callable) -> str:
    text = (raw or "").strip()
    if not text:
        return text
    try:
        from mie.recognition import active_rules, _role_names
    except ImportError:
        active_rules = None
        _role_names = None
    if active_rules and _role_names:
        role = next((item for item in active_rules()["roles"] if item.get("key") == "material_name"), None)
        if role:
            for alias in sorted(_role_names(role), key=len, reverse=True):
                if alias and len(alias) >= 2 and alias in text and alias != text:
                    text = text.replace(alias, " ")
    hits = sorted(
        [hit for hit in find_anchors(text) or [] if hit.get("key") == "material_name"],
        key=lambda item: item["start"],
        reverse=True,
    )
    for hit in hits:
        text = f"{text[: hit['start']]} {text[hit['end'] :]}".strip()
    return re.sub(r"\s+", " ", text).strip(" ：:;，,")


def material_name_from_region_reread(text: str, *, find_anchors: Callable) -> str | None:
    """局部 OCR 整格读数后的品名规范化；去掉误入的字段锚词并过滤邻列尾巴。"""
    raw = _strip_embedded_material_anchors(text, find_anchors)
    if not raw:
        return None
    polished = polish_material_name_raw(raw, find_anchors)
    if not polished:
        return None
    if find_anchors(polished):
        polished = _strip_embedded_material_anchors(polished, find_anchors)
        polished = polish_material_name_raw(polished, find_anchors)
    if not polished or find_anchors(polished):
        return None
    return polished


def _blocks_x_overlap_ratio(left: list[dict], right: list[dict]) -> float:
    if not left or not right:
        return 0.0
    lx1 = min(item.get("_x1", 0.0) for item in left)
    lx2 = max(item.get("_x2", 0.0) for item in left)
    rx1 = min(item.get("_x1", 0.0) for item in right)
    rx2 = max(item.get("_x2", 0.0) for item in right)
    inter = max(0.0, min(lx2, rx2) - max(lx1, rx1))
    span = max(1.0, min(lx2 - lx1, rx2 - rx1))
    return inter / span


def row_label_edge(blocks: list[dict], median_h: float) -> float:
    """估计标签列右缘，用于宽表按列切分值区。"""
    if not blocks:
        return 0.0
    prepared = sorted(blocks, key=lambda item: item.get("_x1", 0))
    if len(prepared) == 1:
        return prepared[0].get("_x2", 0.0)
    positions = [item.get("_cx", (item.get("_x1", 0) + item.get("_x2", 0)) / 2) for item in prepared]
    span = max(positions) - min(positions)
    if span < max(median_h * 0.8, 10):
        return max(item.get("_x2", 0.0) for item in prepared)
    split = min(positions) + span * 0.42
    left = [item for item in prepared if item.get("_cx", 0) <= split]
    return max(item.get("_x2", 0.0) for item in left) if left else split


def split_row_columns(row: list[dict], label_right: float, median_h: float) -> tuple[list[dict], list[dict]]:
    margin = max(median_h * 0.35, 10.0)
    cutoff = label_right + margin
    left = [block for block in row if block.get("_x1", 0) < cutoff]
    right = [block for block in row if block.get("_x1", 0) >= cutoff - margin * 0.65]
    right.sort(key=lambda item: item.get("_x1", 0))
    return left, right


def _column_value_ok(key: str, text: str, *, norm_date, norm_batch, classify_weight, norm_name) -> bool:
    raw = (text or "").strip()
    if not raw:
        return False
    if key in {"production_date", "expiry_date"}:
        return norm_date(raw) is not None
    if key == "batch_no":
        return norm_batch(raw) is not None
    if key == "net_weight":
        return classify_weight(raw)[0] is not None
    if key == "supplier":
        return bool(norm_name(raw))
    if key == "shelf_life":
        from mie.recognition import parse_shelf_life

        return parse_shelf_life(raw).get("status") == "ok"
    if key == "material_name":
        if any(ch in raw for ch in ":："):
            return False
        return len(raw) >= 1
    return False


def pick_column_value(
    layout: LabelSpatialLayout,
    key: str,
    anchor_blocks: list[dict],
    row_index: int,
    *,
    join_line: Callable,
    norm_date,
    norm_batch,
    classify_weight,
    norm_name,
    find_anchors: Callable,
    max_rows: int = 3,
) -> tuple[str, list[dict]] | None:
    """锚词行无同行值时，在右列及紧邻续行按字段语义拼接值。"""
    if key not in {
        "production_date",
        "expiry_date",
        "batch_no",
        "net_weight",
        "supplier",
        "shelf_life",
        "material_name",
    }:
        return None
    if row_index >= len(layout.rows):
        return None
    label_right = max(block.get("_x2", 0.0) for block in anchor_blocks)
    seed_row = layout.rows[row_index]
    merged_blocks: list[dict] = []
    merged_text = ""
    if key in {"production_date", "expiry_date"}:
        scan_offsets = range(-1, max_rows)
    else:
        scan_offsets = range(max_rows)
    for offset in scan_offsets:
        target_index = row_index + offset
        if target_index < 0 or target_index >= len(layout.rows):
            continue
        row = layout.rows[target_index]
        if offset == 0:
            linked = True
        elif offset < 0:
            linked = target_index == row_index - 1 or layout.associated(row, seed_row)
        else:
            linked = layout.column_follows(seed_row, row, label_right)
        if offset != 0 and not linked:
            continue
        left, right = split_row_columns(row, label_right, layout._median_h)
        if offset > 0 and left:
            left_text = _blocks_plain(left)
            stop = False
            for hit in find_anchors(left_text) or []:
                if hit.get("kind") in {"field", "exclude"} and hit.get("key") != key:
                    stop = True
                    break
                if hit.get("key") in {"address", "phone", "ingredients", "license", "standard"}:
                    stop = True
                    break
            if stop:
                break
        if not right:
            continue
        fragment = _blocks_plain(right).strip(" ：:;，,")
        if not fragment:
            continue
        if find_anchors(fragment):
            continue
        if key == "material_name":
            if _column_value_ok(
                key,
                fragment,
                norm_date=norm_date,
                norm_batch=norm_batch,
                classify_weight=classify_weight,
                norm_name=norm_name,
            ):
                return fragment, list(right)
            continue
        if key in {"production_date", "expiry_date", "batch_no", "net_weight"}:
            if key in {"production_date", "expiry_date"}:
                for block in right:
                    piece = (block.get("text") or "").strip(" ：:;，,")
                    if not piece:
                        continue
                    if _column_value_ok(
                        key,
                        piece,
                        norm_date=norm_date,
                        norm_batch=norm_batch,
                        classify_weight=classify_weight,
                        norm_name=norm_name,
                    ):
                        return piece, [block]
            if _column_value_ok(
                key,
                fragment,
                norm_date=norm_date,
                norm_batch=norm_batch,
                classify_weight=classify_weight,
                norm_name=norm_name,
            ):
                return fragment, list(right)
            continue
        candidate = f"{merged_text} {fragment}".strip() if merged_text else fragment
        if _column_value_ok(
            key,
            candidate,
            norm_date=norm_date,
            norm_batch=norm_batch,
            classify_weight=classify_weight,
            norm_name=norm_name,
        ):
            merged_text = candidate
            for block in right:
                if block not in merged_blocks:
                    merged_blocks.append(block)
        elif not merged_text and _column_value_ok(
            key,
            fragment,
            norm_date=norm_date,
            norm_batch=norm_batch,
            classify_weight=classify_weight,
            norm_name=norm_name,
        ):
            merged_text = fragment
            merged_blocks = list(right)
    if not merged_text:
        return None
    return merged_text, merged_blocks


def _value_column_row_blocks(
    row: list[dict],
    label_right: float,
    median_h: float,
    value_left: float,
) -> list[dict]:
    tol = max(median_h * 1.1, 12.0)
    picks = [
        block
        for block in row
        if block.get("_x1", 0) >= max(label_right - median_h * 0.35, value_left - tol)
    ]
    if picks:
        picks.sort(key=lambda item: item.get("_x1", 0))
        return picks
    _left, right = split_row_columns(row, label_right, median_h)
    return list(right)


def _nfkc(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").strip()


def clip_blocks_before_foreign_field(
    blocks: list[dict],
    find_anchors: Callable,
    *,
    own_key: str = "material_name",
    pairing: list[dict] | None = None,
) -> list[dict]:
    """宽表同行多列时，品名值区遇到下一字段锚词块即截断，不吞邻列。"""
    kept: list[dict] = []
    ordered = sorted(blocks or [], key=lambda item: item.get("_x1", 0.0))
    for block in ordered:
        text = (block.get("text") or "").strip()
        if not text:
            continue
        foreign = False
        for hit in find_anchors(text) or []:
            if hit.get("kind") == "field" and hit.get("key") not in {own_key}:
                foreign = True
                break
        if foreign:
            pairing_note(
                pairing,
                "CLIP_FOREIGN_FIELD",
                detail="遇邻列字段锚词，截断品名值区",
                at=text[:40],
            )
            break
        kept.append(block)
    return kept


def label_bounds_from_blocks(blocks: list[dict]) -> tuple[float, float, float, float]:
    xs: list[float] = []
    ys: list[float] = []
    for block in blocks or []:
        bounds = _poly_bounds(block)
        if bounds is None:
            continue
        x1, y1, x2, y2 = bounds
        xs.extend((x1, x2))
        ys.extend((y1, y2))
    if not xs:
        return (0.0, 0.0, 1.0, 1.0)
    return (min(xs), min(ys), max(xs), max(ys))


def _looks_like_internal_material_code(text: str) -> bool:
    folded = unicodedata.normalize("NFKC", (text or "").strip()).upper()
    folded = folded.replace("–", "-").replace("—", "-")
    return bool(_INTERNAL_MATERIAL_CODE_RE.fullmatch(folded))


def material_name_phantom_block(
    block: dict,
    *,
    label_right: float,
    median_h: float,
    label_x2: float,
    label_w: float,
) -> bool:
    """ROI 右缘竖条幻读块，不应进入品名值列拼接。"""
    x1 = float(block.get("_x1", 0))
    x2 = float(block.get("_x2", 0))
    y1 = float(block.get("_y1", 0))
    y2 = float(block.get("_y2", 0))
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    text = (block.get("text") or "").strip()
    if not text:
        return False
    gap = x1 - label_right
    far_from_anchor = gap > max(median_h * 2.8, label_w * 0.28)
    vertical_strip = w <= median_h * 0.7 and h >= w * 2.0
    roi_right_edge = label_w > 1 and x1 >= label_x2 - max(median_h * 1.5, label_w * 0.05)
    code_like = _looks_like_internal_material_code(text)
    try:
        low_conf = float(block.get("confidence") or 0) < 0.9
    except (TypeError, ValueError):
        low_conf = True
    if not code_like:
        return False
    if vertical_strip and (far_from_anchor or roi_right_edge):
        return True
    if far_from_anchor and roi_right_edge and low_conf:
        return True
    return False


def material_name_fragment_is_foreign_field(fragment: str, find_anchors: Callable) -> bool:
    """宽表邻列字段（产品编号等），不能当作品名子行。"""
    text = (fragment or "").strip()
    if not text:
        return False
    for hit in find_anchors(text) or []:
        kind = hit.get("kind")
        key = hit.get("key")
        if kind in {"field", "exclude", "boundary"} and key != "material_name":
            return True
    return False


def strip_foreign_field_tail_from_material_name(raw: str, find_anchors: Callable) -> str:
    """去掉宽表品名后与邻列字段混排的尾巴（如「桑椹（干） 产品编号：…」）。"""
    text = (raw or "").strip()
    if not text:
        return text
    for hit in sorted(find_anchors(text) or [], key=lambda item: item["start"]):
        kind = hit.get("kind")
        key = hit.get("key")
        if kind not in {"field", "exclude", "boundary"} or key == "material_name":
            continue
        if hit["start"] <= 0:
            continue
        head = text[: hit["start"]].strip()
        if head and (_CJK_NAME_RE.search(head) or not _looks_like_internal_material_code(head)):
            return head
    parts = [part for part in re.split(r"\s+", text) if part]
    if len(parts) > 1:
        kept: list[str] = []
        for part in parts:
            if material_name_fragment_is_foreign_field(part, find_anchors):
                break
            kept.append(part)
        if kept and _CJK_NAME_RE.search("".join(kept)):
            return " ".join(kept)
    return text


def clean_phantom_codes_from_material_name(raw: str) -> str:
    """去掉与中文品名混排的幻读内部料号。"""
    text = (raw or "").strip()
    if not text or not _CJK_NAME_RE.search(text):
        return text
    parts = [part for part in re.split(r"\s+", text) if part]
    if not parts:
        return text
    kept = [part for part in parts if not _looks_like_internal_material_code(part)]
    if kept and _CJK_NAME_RE.search("".join(kept)):
        return " ".join(kept)
    return text


def material_name_subline_stack_should_apply(merged: str, stacked: str) -> bool:
    """是否用子行拼接结果覆盖锚点后的首段取值。"""
    merged = (merged or "").strip()
    stacked = (stacked or "").strip()
    if not stacked or merged == stacked:
        return False
    if stacked in merged and _CJK_NAME_RE.search(merged):
        return False
    if _CJK_NAME_RE.search(merged) and _looks_like_internal_material_code(stacked):
        return False
    return True


def polish_material_name_raw(raw: str, find_anchors: Callable) -> str:
    text = strip_foreign_field_tail_from_material_name(raw, find_anchors)
    return clean_phantom_codes_from_material_name(text)


def drop_phantom_material_name_blocks(
    source_blocks: list[dict],
    anchor_blocks: list[dict],
    layout: LabelSpatialLayout,
) -> list[dict]:
    if not source_blocks:
        return source_blocks
    prepared_by_id = {block["block_id"]: block for block in layout.prepared if block.get("block_id")}
    label_right = layout._label_x1
    for block in anchor_blocks or []:
        prep = prepared_by_id.get(block.get("block_id") or "")
        if prep:
            label_right = max(label_right, float(prep.get("_x2", 0)))
    kept: list[dict] = []
    for block in source_blocks:
        prep = prepared_by_id.get(block.get("block_id") or "") or block
        if material_name_phantom_block(
            prep,
            label_right=label_right,
            median_h=layout._median_h,
            label_x2=layout._label_x2,
            label_w=layout._label_w,
        ):
            continue
        kept.append(block)
    return kept or list(source_blocks)


def material_name_uie_value_is_phantom(
    value: str,
    involved_blocks: list[dict],
    *,
    label_bounds: tuple[float, float, float, float],
    all_blocks: list[dict] | None = None,
) -> bool:
    prepared = _prepare_blocks(involved_blocks or [])
    if not prepared:
        return False
    if not _looks_like_internal_material_code(value):
        return False
    heights = [block["_h"] for block in _prepare_blocks(all_blocks or involved_blocks)]
    median_h = sorted(heights)[len(heights) // 2] if heights else 12.0
    label_x1, _, label_x2, _ = label_bounds
    label_w = max(1.0, label_x2 - label_x1)
    return all(
        material_name_phantom_block(
            block,
            label_right=label_x1,
            median_h=median_h,
            label_x2=label_x2,
            label_w=label_w,
        )
        for block in prepared
    )


def material_name_below_suffix_allowed(
    fragment: str,
    left_blocks: list[dict],
    *,
    find_anchors: Callable,
) -> str | None:
    """None 表示可拼入品名续行；否则为拒绝码。下一行左列有独立字段标签时默认不拼。"""
    folded = _nfkc(fragment)
    if not folded:
        return "REJECT_SUFFIX"
    try:
        from mie.recognition import _classify_weight

        if _classify_weight(folded)[0]:
            return "REJECT_SUFFIX_WEIGHT"
    except ImportError:
        pass
    left_text = _blocks_plain(left_blocks).strip()
    compact_left = re.sub(r"\s+", "", left_text)
    if compact_left and _QUANTITY_LEFT_LABEL_RE.search(compact_left):
        return "REJECT_LEFT_QUANTITY_LABEL"
    if left_text:
        for hit in find_anchors(left_text) or []:
            if hit.get("kind") not in {"field", "boundary", "exclude"}:
                continue
            key = hit.get("key")
            if key == "material_name":
                continue
            if key == "ingredients" and re.fullmatch(r"[（(][^）)]+[）)]\s*[:：]?", folded):
                return None
            return "REJECT_LEFT_FIELD_ROW"
        if re.match(r"^[\u4e00-\u9fffA-Za-z]{1,10}[:：]", compact_left):
            if re.fullmatch(r"[（(][^）)]+[）)]\s*[:：]?", folded):
                return None
            return "REJECT_LEFT_LABEL_ROW"
    return None


def material_name_value_caption(text: str, find_anchors: Callable) -> bool:
    """值区内说明性小标题/重复字段名，不是品名本体。"""
    folded = _nfkc(text)
    if not folded:
        return True
    compact = re.sub(r"\s+", "", folded)
    if any(compact.startswith(head) for head in _MATERIAL_NAME_CAPTION_HEADS):
        return True
    if _MATERIAL_NAME_CAPTION_EN.match(folded):
        return True
    for hit in find_anchors(folded) or []:
        if hit.get("kind") == "field" and hit.get("key") == "material_name":
            tail = folded[hit["end"] :].strip(" ：:;，,")
            if tail and (_CJK_NAME_RE.search(tail) or (len(tail) >= 2 and not _looks_like_internal_material_code(tail))):
                return False
            return True
    if re.fullmatch(r"[（(][^）)]+[）)]\s*[:：]?", folded):
        inner = re.sub(r"^[（(]|[）)]\s*[:：]?$", "", folded).strip()
        if any(head in inner for head in _MATERIAL_NAME_CAPTION_HEADS):
            return True
        if _MATERIAL_NAME_CAPTION_EN.match(inner):
            return True
        # 括号内短补充（如「解散茶/散茶」）是品名续行，不是值区小标题
        return False
    return False


def _strip_material_name_label_prefix(raw: str, find_anchors: Callable) -> str:
    text = raw.strip()
    for sep in ("：", ":"):
        if sep not in text:
            continue
        index = text.rfind(sep)
        head, tail = text[:index].strip(), text[index + 1 :].strip()
        if not tail or material_name_value_caption(tail, find_anchors):
            continue
        if material_name_value_caption(head, find_anchors) or find_anchors(head):
            return tail
    return text


def refine_material_name_value(
    raw: str,
    source_blocks: list[dict],
    *,
    join_line: Callable,
    find_anchors: Callable,
    pairing: list[dict] | None = None,
) -> tuple[str, list[dict]] | None:
    """去掉品名值里误并入的字段小标题块或冒号前缀。"""
    if not raw:
        return None
    dropped = [
        block.get("text") or ""
        for block in source_blocks or []
        if material_name_value_caption(block.get("text") or "", find_anchors)
    ]
    clipped = clip_blocks_before_foreign_field(source_blocks, find_anchors, pairing=pairing)
    kept = [
        block
        for block in clipped
        if not material_name_value_caption(block.get("text") or "", find_anchors)
    ]
    if kept and len(kept) != len(source_blocks or []):
        joined, _char_map = join_line(kept)
        cleaned = _strip_material_name_label_prefix(joined.strip() or raw, find_anchors)
        if cleaned and cleaned != raw.strip():
            pairing_note(pairing, "REFINE_DROP_BLOCKS", detail="剔除值区小标题块", removed=" ".join(dropped)[:120])
            return cleaned, kept
    cleaned = polish_material_name_raw(_strip_material_name_label_prefix(raw, find_anchors), find_anchors)
    if cleaned != raw.strip():
        pairing_note(pairing, "REFINE_STRIP_PREFIX", detail="去掉冒号前字段说明", before=raw[:120], after=cleaned[:120])
        return cleaned, kept or list(source_blocks or [])
    stripped_codes = polish_material_name_raw(raw, find_anchors)
    if stripped_codes != raw.strip():
        pairing_note(pairing, "REFINE_DROP_PHANTOM_CODE", detail="去掉邻列/幻读片段", before=raw[:120], after=stripped_codes[:120])
        return stripped_codes, kept or list(source_blocks or [])
    return None


def _cluster_row_sub_lines(blocks: list[dict], median_h: float) -> list[list[dict]]:
    """同一几何行内按纵坐标再分子行（宽表值区换行）。"""
    if not blocks:
        return []
    ordered = sorted(blocks, key=lambda item: (item.get("_cy", item.get("_y1", 0)), item.get("_x1", 0)))
    lines: list[list[dict]] = []
    threshold = max(median_h * 0.55, 8.0)
    for block in ordered:
        placed = False
        for line in lines:
            cy = sum(item.get("_cy", item.get("_y1", 0)) for item in line) / len(line)
            if abs(block.get("_cy", block.get("_y1", 0)) - cy) <= threshold:
                line.append(block)
                placed = True
                break
        if not placed:
            lines.append([block])
    for line in lines:
        line.sort(key=lambda item: item.get("_x1", 0))
    return sorted(lines, key=lambda line: min(item.get("_y1", 0) for item in line))


def _foreign_field_column_x(
    row: list[dict],
    find_anchors: Callable,
    label_right: float,
    *,
    own_key: str = "material_name",
) -> float | None:
    margin = 12.0
    for block in sorted(row, key=lambda item: item.get("_x1", 0)):
        if block.get("_x1", 0) < label_right + margin:
            continue
        text = (block.get("text") or "").strip()
        for hit in find_anchors(text) or []:
            if hit.get("kind") == "field" and hit.get("key") not in {own_key}:
                return float(block.get("_x1", 0))
    return None


def _material_name_value_blocks_in_row(
    row: list[dict],
    label_right: float,
    median_h: float,
    find_anchors: Callable,
    *,
    foreign_x: float | None,
    label_x2: float = 0.0,
    label_w: float = 1.0,
) -> list[dict]:
    margin = max(median_h * 0.35, 10.0)
    cutoff = foreign_x if foreign_x is not None else float("inf")
    picks: list[dict] = []
    for block in row:
        x1 = block.get("_x1", 0)
        if x1 < label_right - margin * 0.65:
            continue
        if foreign_x is not None and x1 >= cutoff - margin * 0.5:
            continue
        text = (block.get("text") or "").strip()
        if not text or material_name_value_caption(text, find_anchors):
            continue
        foreign = False
        for hit in find_anchors(text) or []:
            if hit.get("kind") == "field" and hit.get("key") not in {"material_name"}:
                foreign = True
                break
        if foreign:
            continue
        if material_name_phantom_block(
            block,
            label_right=label_right,
            median_h=median_h,
            label_x2=label_x2,
            label_w=label_w,
        ):
            continue
        picks.append(block)
    return picks


def _row_left_field_stop(left_blocks: list[dict], find_anchors: Callable, *, skip_key: str | None) -> bool:
    if not left_blocks:
        return False
    for hit in find_anchors(_blocks_plain(left_blocks)) or []:
        if hit.get("kind") not in {"field", "exclude", "boundary"}:
            continue
        if skip_key and hit.get("key") == skip_key:
            continue
        return True
    return False


def stitch_material_name_value_column(
    layout: LabelSpatialLayout,
    raw: str,
    source_blocks: list[dict],
    anchor_blocks: list[dict],
    row_index: int,
    *,
    join_line: Callable,
    find_anchors: Callable,
    pairing: list[dict] | None = None,
) -> tuple[str, list[dict]] | None:
    """品名右列：按列截断邻字段；同行内按纵坐标分子行拼接；可向上一几何行续接。"""
    if not raw or row_index < 0:
        return None
    pairing_note(pairing, "STITCH_ATTEMPT", anchor_row=row_index, value_preview=(raw or "")[:80])
    label_right = max(block.get("_x2", 0.0) for block in anchor_blocks)
    value_left = min((block.get("_x1", 0.0) for block in source_blocks), default=label_right + layout._median_h)
    merged = raw.strip()
    blocks = list(source_blocks)
    prefix_parts: list[tuple[str, list[dict]]] = []
    prefix_upper_row: int | None = None

    anchor_row = layout.rows[row_index]
    foreign_x = _foreign_field_column_x(anchor_row, find_anchors, label_right)
    stack_blocks = _material_name_value_blocks_in_row(
        anchor_row,
        label_right,
        layout._median_h,
        find_anchors,
        foreign_x=foreign_x,
        label_x2=layout._label_x2,
        label_w=layout._label_w,
    )
    sublines = _cluster_row_sub_lines(stack_blocks, layout._median_h)
    row_fragments: list[str] = []
    row_blocks: list[dict] = []
    for line in sublines:
        fragment = _blocks_plain(line).strip(" ：:;，,")
        if not fragment:
            continue
        if (
            material_name_fragment_is_foreign_field(fragment, find_anchors)
            or find_anchors(fragment)
            or material_name_value_caption(fragment, find_anchors)
        ):
            pairing_note(pairing, "REJECT_SUBLINE", fragment=fragment[:80])
            continue
        row_fragments.append(fragment)
        for block in line:
            if block not in row_blocks:
                row_blocks.append(block)
    if row_fragments:
        stacked = " ".join(row_fragments).strip()
        if stacked and stacked != merged:
            if not material_name_subline_stack_should_apply(merged, stacked):
                cleaned = polish_material_name_raw(merged, find_anchors)
                pairing_note(
                    pairing,
                    "REJECT_PHANTOM_SUBLINE",
                    detail="保留锚点品名，去掉邻列/幻读片段",
                    parts=stacked[:120],
                    preview=(cleaned or merged)[:80],
                )
                if cleaned:
                    merged = cleaned
            else:
                pairing_note(
                    pairing,
                    "VALUE_SUBLINE_STACK",
                    detail="同几何行内按纵坐标子行拼接",
                    parts=" | ".join(row_fragments)[:120],
                )
                merged = stacked
                blocks = row_blocks

    if row_index >= 1:
        lower = layout.rows[row_index]
        _prefix_skip = {"REJECT_ROW_OVERLAP", "REJECT_NO_UPPER_VALUE"}
        for upper_index in range(row_index - 1, -1, -1):
            upper = layout.rows[upper_index]
            reject = layout.value_cell_row_above_reason(upper, lower, label_right, source_blocks)
            if reject:
                pairing_note(pairing, reject, detail="上一行未通过同值格判定", upper_row=upper_index)
                if reject in _prefix_skip:
                    continue
                break
            left, _ = split_row_columns(upper, label_right, layout._median_h)
            if _row_left_field_stop(left, find_anchors, skip_key="material_name"):
                pairing_note(pairing, "REJECT_LEFT_ANCHOR", detail="上一行左列出现字段/边界锚词", upper_row=upper_index)
                continue
            picks = _value_column_row_blocks(upper, label_right, layout._median_h, value_left)
            fragment = _blocks_plain(picks).strip(" ：:;，,")
            if not fragment:
                pairing_note(pairing, "REJECT_NO_UPPER_VALUE", upper_row=upper_index)
                continue
            if find_anchors(fragment) or "配料" in fragment:
                pairing_note(pairing, "REJECT_FRAGMENT_ANCHOR", fragment=fragment[:80])
                break
            if material_name_value_caption(fragment, find_anchors):
                pairing_note(pairing, "REJECT_CAPTION", fragment=fragment[:80])
                break
            prefix_parts.append((fragment, picks))
            prefix_upper_row = upper_index
            break

    if prefix_parts:
        merged = f"{prefix_parts[0][0]} {merged}".strip()
        pairing_note(
            pairing,
            "VALUE_CELL_ABOVE",
            detail="同值格上一行右列前置拼接",
            upper_row=prefix_upper_row,
            fragment=prefix_parts[0][0][:80],
        )
        for block in reversed(prefix_parts[0][1]):
            if block not in blocks:
                blocks.insert(0, block)

    prev_below_index = row_index
    for offset in range(1, 4):
        next_index = row_index + offset
        if next_index >= len(layout.rows):
            break
        prev_row = layout.rows[prev_below_index]
        row = layout.rows[next_index]
        if not layout.column_follows(prev_row, row, label_right):
            pairing_note(pairing, "REJECT_GAP_BELOW", detail="下一行未在值列续行范围内", lower_row=next_index)
            break
        left, _ = split_row_columns(row, label_right, layout._median_h)
        left_stop = _row_left_field_stop(left, find_anchors, skip_key="material_name")
        picks = _material_name_value_blocks_in_row(
            row,
            label_right,
            layout._median_h,
            find_anchors,
            foreign_x=_foreign_field_column_x(row, find_anchors, label_right),
            label_x2=layout._label_x2,
            label_w=layout._label_w,
        )
        if not picks:
            if left_stop:
                break
            prev_below_index = next_index
            continue
        fragment = _blocks_plain(picks).strip(" ：:;，,")
        if not fragment:
            if left_stop:
                break
            prev_below_index = next_index
            continue
        if (
            material_name_fragment_is_foreign_field(fragment, find_anchors)
            or material_name_value_caption(fragment, find_anchors)
        ):
            pairing_note(pairing, "REJECT_SUFFIX", fragment=fragment[:80], lower_row=next_index)
            break
        if find_anchors(fragment) and "配料" in fragment:
            pairing_note(pairing, "REJECT_FRAGMENT_ANCHOR", fragment=fragment[:80], lower_row=next_index)
            break
        below_reject = material_name_below_suffix_allowed(fragment, left, find_anchors=find_anchors)
        if below_reject:
            pairing_note(
                pairing,
                below_reject,
                detail="下一行左列有独立字段，或片段为重量/规格",
                lower_row=next_index,
                fragment=fragment[:80],
            )
            break
        if ("、" in fragment or "，" in fragment) and not fragment.startswith(("(", "（")):
            pairing_note(pairing, "REJECT_SUFFIX_INGREDIENTS", fragment=fragment[:80], lower_row=next_index)
            break
        if fragment.startswith("(") or (fragment.endswith(")") and "(" in fragment):
            merged = f"{merged}{fragment}"
        else:
            merged = f"{merged} {fragment}".strip()
        pairing_note(
            pairing,
            "VALUE_CELL_BELOW",
            detail="同值列下一行右列后续拼接",
            lower_row=next_index,
            fragment=fragment[:80],
        )
        for block in picks:
            if block not in blocks:
                blocks.append(block)
        prev_below_index = next_index
        if left_stop:
            break

    polished = polish_material_name_raw(merged, find_anchors)
    if polished != merged:
        pairing_note(pairing, "REFINE_DROP_NEIGHBOR_FIELD", detail="去掉邻列字段混排", after=polished[:80])
        merged = polished
    if merged == raw.strip() and blocks == source_blocks:
        pairing_note(pairing, "NO_STITCH", detail="未发生纵向拼接")
        return None
    return merged, blocks


def collect_value_column_continuation(
    layout: LabelSpatialLayout,
    key: str,
    raw: str,
    source_blocks: list[dict],
    anchor_blocks: list[dict],
    row_index: int,
    *,
    join_line: Callable,
    norm_date,
    norm_batch,
    classify_weight,
    norm_name,
    find_anchors: Callable,
    max_rows: int = 4,
    pairing: list[dict] | None = None,
) -> tuple[str, list[dict]] | None:
    """右侧值格多行时续接片段；左列出现新字段锚词则停止。"""
    if not raw or row_index + 1 >= len(layout.rows):
        return None
    if key not in {"material_name", "supplier", "batch_no", "production_date", "expiry_date", "net_weight", "shelf_life"}:
        return None
    if key == "material_name":
        return stitch_material_name_value_column(
            layout,
            raw,
            source_blocks,
            anchor_blocks,
            row_index,
            join_line=join_line,
            find_anchors=find_anchors,
            pairing=pairing,
        )
    if key in {"production_date", "expiry_date"} and norm_date(raw):
        if not raw.rstrip().endswith(("-", "/", ".", "年", "月")):
            return None
    label_right = max(block.get("_x2", 0.0) for block in anchor_blocks)
    value_left = min(block.get("_x1", 0.0) for block in source_blocks) if source_blocks else label_right
    merged = raw.strip()
    blocks = list(source_blocks)
    for offset in range(1, max_rows):
        next_index = row_index + offset
        if next_index >= len(layout.rows):
            break
        prev_row = layout.rows[next_index - 1]
        row = layout.rows[next_index]
        if not layout.associated(prev_row, row):
            break
        left, right = split_row_columns(row, label_right, layout._median_h)
        if left:
            stop = False
            for hit in find_anchors(_blocks_plain(left)) or []:
                if hit.get("kind") in {"field", "exclude", "boundary"}:
                    stop = True
                    break
            if stop:
                break
        picked = [block for block in right if block.get("_x1", 0) >= value_left - layout._median_h * 0.75]
        if not picked:
            continue
        fragment = _blocks_plain(picked).strip(" ：:;，,")
        if not fragment or find_anchors(fragment):
            continue
        candidate = f"{merged} {fragment}".strip() if key in {"material_name", "supplier"} else f"{merged}{fragment}"
        if not _column_value_ok(
            key,
            candidate,
            norm_date=norm_date,
            norm_batch=norm_batch,
            classify_weight=classify_weight,
            norm_name=norm_name,
        ):
            continue
        merged = candidate
        for block in picked:
            if block not in blocks:
                blocks.append(block)
    if merged == raw.strip() and len(blocks) <= len(source_blocks):
        return None
    return merged, blocks


def merge_split_header_row(
    layout: LabelSpatialLayout,
    line_blocks: list[dict],
    next_blocks: list[dict],
    *,
    join_line: Callable,
) -> tuple[str, list, list[dict], list[dict]] | None:
    """仅合并左右分行的表头碎片，不吞掉右列值块。"""
    label_edge = row_label_edge(line_blocks, layout._median_h)
    upper_left, _ = split_row_columns(line_blocks, label_edge, layout._median_h)
    lower_left, _ = split_row_columns(next_blocks, label_edge, layout._median_h)
    if upper_left and lower_left and layout.can_stitch_header(
        upper_left, lower_left, has_anchor=lambda _text: False
    ):
        line_blocks = upper_left
        next_blocks = lower_left
    elif not layout.can_stitch_header(line_blocks, next_blocks, has_anchor=lambda _text: False):
        return None
    upper_text, upper_map = join_line(line_blocks)
    lower_text, lower_map = join_line(next_blocks)
    text, char_map = merge_header_lines(upper_text, upper_map, lower_text, lower_map)
    return text, char_map, list(line_blocks), list(next_blocks)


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
    if key == "net_weight":
        text = (raw or "").strip()
        if not text:
            return True
        if any(ch.isdigit() for ch in text):
            return True
        lowered = text.casefold()
        return any(token in lowered for token in ("kg", "g", "千克", "公斤", "克"))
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
    if key == "net_weight":
        merged = f"{raw.strip()} {fragment}".strip()
        try:
            from mie.recognition import _classify_weight
        except ImportError:
            return None
        if not _classify_weight(merged)[0]:
            return None
        return merged, list(source_blocks) + list(next_row), next_map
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