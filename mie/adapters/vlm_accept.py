"""字段补读回包验收。新版逐字段核对值、引文、四点和角色；旧版保持原判断。"""

from __future__ import annotations

import math
import re

from mie.adapters.vlm_prompt import acceptance_of
from mie.domain.common import warning
from mie.imaging.geometry import apply_polygon, point_in_polygon, polygon_area, polygon_bounds, self_intersects
from mie.recognition import fold_width, norm_batch, norm_date, norm_name, norm_weight, phrase_rows, rules_scope

_TOKEN_CHAR = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._/-")


def _anchors():
    return sorted(
        ((fold_width(phrase), key, kind) for phrase, key, kind in phrase_rows()),
        key=lambda item: len(item[0]),
        reverse=True,
    )


def accept_vlm_fields(fields: list, spec: dict) -> tuple[list[dict], list[dict]]:
    with rules_scope((spec or {}).get("field_semantics")):
        if acceptance_of(spec) == "strict":
            return _accept_strict(fields, spec)
        return _accept_legacy(fields, spec)


def local_role(key: str, text: str, value: str, *, layout_value: str | None = None) -> str | None:
    """用图上或复读文字里的前缀确认角色。模型自报的枚举不算数。"""
    folded = fold_width(text)
    spans = _value_spans(key, folded, value)
    for start, _end in spans:
        role = _role_at(key, folded, start)
        if role:
            return role
    if key == "material_name" and layout_value and fold_width(layout_value) == fold_width(value):
        if spans and all(_nearest_anchor(folded, start) == (None, None) for start, _end in spans):
            return "LAYOUT_CONTEXT"
    return None


def _accept_strict(fields: list, spec: dict) -> tuple[list[dict], list[dict]]:
    allowed = set(spec.get("requested_fields") or [])
    width = float(spec.get("image_width") or 0)
    height = float(spec.get("image_height") or 0)
    grouped: dict[str, list] = {}
    order: list[str] = []
    notes = []
    for field in fields:
        if not isinstance(field, dict):
            notes.append(warning("VLM_FIELD_REJECTED", "字段补读条目不是对象"))
            continue
        key = field.get("key")
        if not isinstance(key, str):
            notes.append(warning("VLM_FIELD_REJECTED", "字段补读缺少字段名"))
            continue
        if key not in grouped:
            order.append(key)
            grouped[key] = []
        grouped[key].append(field)
    accepted = []
    for key in order:
        items = grouped[key]
        if key not in allowed:
            notes.append(warning("VLM_FIELD_REJECTED", f"字段 {key} 不在本次请求"))
            continue
        if len(items) > 1:
            notes.append(warning("VLM_FIELD_AMBIGUOUS", f"字段 {key} 返回了多项，整组放弃"))
            continue
        item, note = _judge_one(items[0], spec, key, width, height)
        if note:
            notes.append(note)
        if item:
            accepted.append(item)
    return accepted, notes


def _judge_one(field: dict, spec: dict, key: str, width: float, height: float):
    value = field.get("value_raw")
    quote = field.get("evidence_quote")
    if not isinstance(value, str) or not isinstance(quote, str):
        return None, warning("VLM_FIELD_REJECTED", f"字段 {key} 的值或引文类型不对")
    value = value.strip()
    quote = quote.strip()
    if not value:
        return None, warning("VLM_FIELD_REJECTED", f"字段 {key} 没有值")
    quad = _valid_quad(field.get("polygon_roi"), width, height)
    listed = field.get("block_ids")
    block_ids = [item for item in listed if isinstance(item, str)] if isinstance(listed, list) else []
    if quad is None and not block_ids:
        return None, warning("VLM_FIELD_REJECTED", f"字段 {key} 的位置不是裁剪图内的有效四点")
    if not _format_ok(key, value):
        return None, warning("VLM_FIELD_REJECTED", f"字段 {key} 的值不符合字段格式")
    if not _contains_value(key, quote, value):
        return None, warning("VLM_QUOTE_MISMATCH", f"字段 {key} 的引文对不上字段值")
    support, located = _locate_value(spec.get("ocr_blocks") or [], quad, key, value, block_ids)
    if support == "invalid_ids":
        return None, _role_note("VLM_BLOCK_ID_INVALID", key, value, quote, [], located or [], "给出的 OCR 块编号无效，或对不上完整值")
    if quad is not None:
        visible, position_code = _raw_position(quad, spec)
        if not visible:
            return None, warning(position_code, f"字段 {key} 的位置落在不可见或遮挡区域")
    if support == "elsewhere":
        return None, warning("VLM_QUOTE_REGION", f"字段 {key} 的引文位于其他区域，不能为当前位置作证")
    if support != "value":
        clue_quad = quad or _union_quad(located)
        return None, warning(
            "VLM_UNVERIFIED_CLUE",
            f"字段 {key} 的值不在当前位置的 OCR 中，仅保留区域线索",
            clue={"key": key, "value_raw": value, "evidence_quote": quote, "polygon_roi": clue_quad, "role_basis": ""},
        )
    layout = _layout_value(spec, key, value)
    role, code, binding = _bind_role(spec, key, value, located, layout)
    window = (binding or {}).get("near") or located
    prefix_ids = [
        block.get("block_id")
        for block in window
        if block.get("block_id") and block.get("block_id") not in {item.get("block_id") for item in located}
    ]
    value_ids = [block.get("block_id") for block in located if block.get("block_id")]
    if role is None:
        return None, _role_note(code or "VLM_ROLE_UNCONFIRMED", key, value, quote, prefix_ids, value_ids, _role_message(code))
    for block in window:
        polygon = block.get("polygon_roi")
        if not polygon:
            continue
        visible, position_code = _raw_position(polygon, spec)
        if not visible:
            return None, warning(position_code, f"字段 {key} 的前缀或值不在可见区域", detail=_field_detail(key, value, quote, prefix_ids, value_ids, position_code))
    polygon = quad or _union_quad(located)
    return {
        "key": key,
        "value_raw": value,
        "evidence_quote": quote,
        "polygon_roi": polygon,
        "role_basis": role,
        "polygon_precision": "model_quad" if quad is not None else "ocr_block",
        "block_id": value_ids[0] if value_ids else (window[0].get("block_id") if window else None),
        "block_ids": [block.get("block_id") for block in window if block.get("block_id")],
        "prefix_block_ids": prefix_ids,
        "value_block_ids": value_ids,
    }, None


def _pending(key, value, quote, quad, blocks) -> dict:
    return {
        "key": key,
        "value_raw": value,
        "evidence_quote": quote,
        "polygon_roi": quad,
        "block_ids": [block.get("block_id") for block in blocks if block.get("block_id")],
    }


def _field_detail(key, value, quote, prefix_ids, value_ids, code) -> dict:
    return {
        "key": key,
        "value_raw": value,
        "evidence_quote": quote,
        "prefix_block_ids": prefix_ids,
        "value_block_ids": value_ids,
        "code": code,
        "enter_verify": False,
    }


def _role_message(code: str | None) -> str:
    if code == "VLM_PREFIX_UNRECOGNIZED":
        return "没有识别到该字段的前缀"
    if code == "VLM_LINE_BIND_FAILED":
        return "前缀和值不在同一行，或间距超出行高"
    if code == "VLM_ROLE_MISMATCH":
        return "同行前缀属于其他字段"
    if code == "VLM_BLOCK_ID_INVALID":
        return "给出的 OCR 块编号无效，或对不上完整值"
    return "引文能对上，但角色无法确认"


def _role_note(code, key, value, quote, prefix_ids, value_ids, message):
    detail = _field_detail(key, value, quote, prefix_ids, value_ids, code)
    pending = None
    if code == "VLM_ROLE_UNCONFIRMED":
        pending = {"key": key, "value_raw": value, "evidence_quote": quote, "block_ids": value_ids}
    return warning(code, f"字段 {key} {message}", pending=pending, detail=detail)


def _line_text(blocks: list) -> str:
    parts = [(block.get("text") or "").strip() for block in blocks]
    return " ".join(part for part in parts if part)


def _union_quad(blocks: list):
    points = [point for block in blocks or [] for point in (block.get("polygon_roi") or [])]
    if len(points) < 4:
        return None
    try:
        xs = [float(point[0]) for point in points]
        ys = [float(point[1]) for point in points]
    except (TypeError, ValueError, IndexError):
        return None
    return [[min(xs), min(ys)], [max(xs), min(ys)], [max(xs), max(ys)], [min(xs), max(ys)]]


def _locate_value(blocks: list, quad, key: str, value: str, block_ids: list[str]):
    by_id = {block.get("block_id"): block for block in blocks if block.get("block_id")}
    if block_ids:
        missing = [item for item in block_ids if item not in by_id]
        chosen = [by_id[item] for item in block_ids if item in by_id]
        if missing or not chosen or not _contains_value(key, "".join(block.get("text") or "" for block in chosen), value):
            return "invalid_ids", chosen
        return "value", chosen
    if quad is None:
        return "absent", []
    overlapping = [block for block in blocks if block.get("polygon_roi") and _boxes_overlap(quad, block.get("polygon_roi"))]
    holders = [block for block in blocks if _contains_value(key, block.get("text") or "", value)]
    overlapped_holders = [block for block in holders if block in overlapping]
    if overlapped_holders:
        return "value", overlapped_holders
    if overlapping and _contains_value(key, "".join(block.get("text") or "" for block in overlapping), value):
        return "value", overlapping
    if holders:
        return "elsewhere", holders
    return "absent", []


def _bind_role(spec: dict, key: str, value: str, value_blocks: list, layout: str | None):
    from mie.recognition import _associated, _group_lines

    prepared = []
    for block in spec.get("ocr_blocks") or []:
        item = dict(block)
        if not item.get("polygon_raw"):
            item["polygon_raw"] = item.get("polygon_roi") or []
        prepared.append(item)
    lines = _group_lines(prepared)
    value_ids = {block.get("block_id") for block in value_blocks if block.get("block_id")}
    matches = []
    for index, line in enumerate(lines):
        owned = [block for block in line["blocks"] if block.get("block_id") in value_ids]
        if not owned:
            continue
        left = min(block["_x1"] for block in owned)
        height = max(block["_h"] for block in line["blocks"])
        limit = max(height * 2.5, 12.0)
        near = []
        for block in line["blocks"]:
            if block.get("block_id") in value_ids or block["_x2"] <= left + 2 and left - block["_x2"] <= limit:
                near.append(block)
        near.sort(key=lambda block: block["_x1"])
        current = _line_text(near)
        text = current
        if index and _associated(lines[index - 1], line):
            text = f"{_line_text(lines[index - 1]['blocks'])}\n{current}"
        role = local_role(key, text, value, layout_value=layout)
        matches.append({"role": role, "near": near, "line": line["blocks"], "text": text})
    good = [item for item in matches if item["role"]]
    if len(good) > 1:
        return None, "VLM_ROLE_UNCONFIRMED", good[0]
    if len(good) == 1:
        return good[0]["role"], None, good[0]
    sample = matches[0] if matches else None
    if sample is None:
        return None, "VLM_LINE_BIND_FAILED", None
    full = _line_text(sample["line"])
    if local_role(key, full, value, layout_value=layout):
        return None, "VLM_LINE_BIND_FAILED", sample
    folded = fold_width(full)
    spans = _value_spans(key, folded, value)
    anchor = None
    if spans:
        same, previous = _nearest_anchor(folded, spans[0][0])
        anchor = same or previous
    if anchor and anchor[0] != key:
        return None, "VLM_ROLE_MISMATCH", sample
    if anchor and anchor[0] == key:
        return None, "VLM_LINE_BIND_FAILED", sample
    if key == "material_name" and layout and fold_width(layout) == fold_width(value):
        return None, "VLM_ROLE_UNCONFIRMED", sample
    return None, "VLM_PREFIX_UNRECOGNIZED", sample


def _format_ok(key: str, value: str) -> bool:
    if key == "batch_no":
        token = fold_width(value).replace(" ", "")
        return bool(norm_batch(value)) and bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/\-]*", token))
    if key in {"production_date", "expiry_date"}:
        return norm_date(value) is not None
    if key == "net_weight":
        return norm_weight(value) is not None
    if key == "shelf_life":
        from mie.recognition import parse_shelf_life

        parsed = parse_shelf_life(value)
        return parsed.get("count") is not None
    if key in {"material_name", "supplier"}:
        return bool(norm_name(value))
    return bool(fold_width(value))


def _contains_value(key: str, text: str, value: str) -> bool:
    return bool(_value_spans(key, fold_width(text), value))


_WEIGHT_TOKEN = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(?:千克|kg|克|g)(?![A-Za-z\d])", re.I)
_DATE_TOKEN = re.compile(r"(?<!\d)(?:20\d{2}\s*[-/.年]\s*\d{1,2}\s*[-/.月]\s*\d{1,2}\s*日?|20\d{6})(?!\d)")


def _value_spans(key: str, folded: str, value: str) -> list[tuple[int, int]]:
    """返回值在原文字符串中的跨度。重量、日期和批号按完整记号比对，不用压缩下标。"""
    target = fold_width(value)
    if not target or not folded:
        return []
    if key == "batch_no":
        spans = []
        for match in re.finditer(re.escape(target), folded, re.I):
            before = folded[match.start() - 1] if match.start() else ""
            after = folded[match.end()] if match.end() < len(folded) else ""
            if _is_boundary(before) and _is_boundary(after):
                spans.append((match.start(), match.end()))
        return spans
    if key == "net_weight":
        wanted = norm_weight(target)
        if not wanted:
            return []
        return [
            (match.start(), match.end())
            for match in _WEIGHT_TOKEN.finditer(folded)
            if norm_weight(match.group(0)) == wanted
        ]
    if key in {"production_date", "expiry_date"}:
        wanted = norm_date(target)
        if not wanted:
            return []
        return [
            (match.start(), match.end())
            for match in _DATE_TOKEN.finditer(folded)
            if norm_date(match.group(0)) == wanted
        ]
    from mie.recognition import find_gapped_phrase

    return find_gapped_phrase(folded, target)


def _is_boundary(char: str) -> bool:
    return not char or char not in _TOKEN_CHAR


def _valid_quad(polygon, width: float, height: float):
    if not isinstance(polygon, list) or len(polygon) != 4 or width <= 0 or height <= 0:
        return None
    points = []
    for point in polygon:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            return None
        try:
            x, y = float(point[0]), float(point[1])
        except (TypeError, ValueError):
            return None
        if not math.isfinite(x) or not math.isfinite(y):
            return None
        if x < -2 or y < -2 or x > width + 2 or y > height + 2:
            return None
        points.append((x, y))
    if len({(round(point[0], 3), round(point[1], 3)) for point in points}) < 4:
        return None
    if polygon_area(points) < 1 or self_intersects(points):
        return None
    return [[round(point[0], 2), round(point[1], 2)] for point in points]


def _raw_position(quad, spec: dict) -> tuple[bool, str | None]:
    matrix = spec.get("roi_to_raw")
    if not matrix:
        return True, None
    raw = apply_polygon(matrix, quad)
    if not raw:
        return False, "VLM_POSITION_UNMAPPED"
    center_x = sum(point[0] for point in raw) / 4
    center_y = sum(point[1] for point in raw) / 4
    occluded = _outers(spec.get("occluded_regions"))
    if any(point_in_polygon(center_x, center_y, region) for region in occluded):
        return False, "VLM_OCCLUDED"
    visible = _outers(spec.get("visible_regions"))
    if visible and not any(point_in_polygon(center_x, center_y, region) for region in visible):
        return False, "VLM_OUTSIDE_VISIBLE"
    return True, None


def _outers(regions) -> list:
    outers = []
    for region in regions or []:
        if isinstance(region, dict) and region.get("outer"):
            outers.append(region["outer"])
        elif isinstance(region, list):
            outers.append(region)
    return outers


def _ocr_support(blocks: list, quad, key: str, value: str, quote: str):
    overlapping = []
    elsewhere = False
    for block in blocks:
        polygon = block.get("polygon_roi")
        if not polygon:
            continue
        hit = _boxes_overlap(quad, polygon)
        owns = _contains_value(key, block.get("text") or "", value) or _compact_has(block.get("text") or "", quote)
        if hit:
            overlapping.append(block)
        elif owns:
            elsewhere = True
    overlapping.sort(key=lambda block: (block.get("line_id") if isinstance(block.get("line_id"), int) else 0, _block_top(block), _block_left(block)))
    valued = []
    quoted = []
    for window in _windows(overlapping):
        text = _join_blocks(window)
        if _contains_value(key, text, value):
            valued.append(window)
        elif _compact_has(text, quote):
            quoted.append(window)
    if valued or quoted:
        return "match", valued + quoted
    if elsewhere:
        return "elsewhere", []
    return "absent", []


def _windows(blocks: list) -> list[list]:
    windows = [[block] for block in blocks]
    count = len(blocks)
    for length in range(2, count + 1):
        for start in range(0, count - length + 1):
            window = blocks[start:start + length]
            if all(_adjacent(window[index], window[index + 1]) for index in range(length - 1)):
                windows.append(window)
    return windows


def _adjacent(left: dict, right: dict) -> bool:
    ax1, ay1, ax2, ay2 = polygon_bounds(left.get("polygon_roi") or [])
    bx1, by1, bx2, by2 = polygon_bounds(right.get("polygon_roi") or [])
    gap_x = max(0.0, max(ax1, bx1) - min(ax2, bx2))
    gap_y = max(0.0, max(ay1, by1) - min(ay2, by2))
    return gap_x <= 16 and gap_y <= 16


def _join_blocks(blocks: list) -> str:
    parts = []
    previous = None
    for block in blocks:
        line_id = block.get("line_id")
        if previous is not None and line_id != previous:
            parts.append("\n")
        parts.append(block.get("text") or "")
        previous = line_id
    return "".join(parts)


def _compact_has(text: str, quote: str) -> bool:
    compact_quote = re.sub(r"\s+", "", fold_width(quote)).casefold()
    compact_text = re.sub(r"\s+", "", fold_width(text)).casefold()
    return bool(compact_quote) and compact_quote in compact_text


def _layout_value(spec: dict, key: str, value: str) -> str | None:
    if key != "material_name":
        return None
    for cand in spec.get("candidates") or []:
        if cand.get("key") != key or cand.get("role_basis") not in {"TITLE_CLUE", "TITLE_REGION"}:
            continue
        raw = cand.get("value_raw") or ""
        if fold_width(raw) == fold_width(value):
            return raw
    return None


def _role_at(key: str, folded: str, start: int) -> str | None:
    same, previous = _nearest_anchor(folded, start)
    if same and same[0] == key and same[1] in {"field", "observation"}:
        return "ANCHOR_SAME_LINE"
    if same is None and previous and previous[0] == key and previous[1] in {"field", "observation"}:
        return "ANCHOR_NEXT_LINE"
    return None


def _nearest_anchor(folded: str, start: int):
    line_start = folded.rfind("\n", 0, start) + 1
    previous_break = folded.rfind("\n", 0, line_start - 1) if line_start else -1
    previous_start = 0 if previous_break < 0 else previous_break + 1
    same = _rightmost(folded[line_start:start], line_start)
    previous = _rightmost(folded[previous_start:line_start - 1], previous_start) if line_start else None
    return same, previous


def _rightmost(segment: str, offset: int):
    from mie.recognition import find_gapped_phrase

    occupied = [False] * (len(segment) + 1)
    found = []
    for phrase, key, kind in _anchors():
        if not phrase:
            continue
        for start, end in find_gapped_phrase(segment, phrase):
            if any(occupied[start:end]) or not _boundary_before(segment, start):
                continue
            for index in range(start, end):
                occupied[index] = True
            found.append((start + offset, key, kind))
    if not found:
        return None
    _at, key, kind = max(found, key=lambda item: item[0])
    return key, kind


def _boundary_before(text: str, index: int) -> bool:
    if index <= 0:
        return True
    prev = text[index - 1]
    return prev in " \t\r\n;；,，:：\u3000"


def _block_top(block: dict) -> float:
    try:
        return polygon_bounds(block.get("polygon_roi") or [])[1]
    except (TypeError, ValueError, IndexError):
        return 0.0


def _block_left(block: dict) -> float:
    try:
        return polygon_bounds(block.get("polygon_roi") or [])[0]
    except (TypeError, ValueError, IndexError):
        return 0.0


def _boxes_overlap(left, right) -> bool:
    try:
        ax1, ay1, ax2, ay2 = polygon_bounds(left)
        bx1, by1, bx2, by2 = polygon_bounds(right)
    except (TypeError, ValueError, IndexError):
        return False
    return ax1 < bx2 and bx1 < ax2 and ay1 < by2 and by1 < ay2


def _accept_legacy(fields: list, spec: dict) -> tuple[list[dict], list[dict]]:
    allowed = set(spec.get("requested_fields") or [])
    blocks = spec.get("ocr_blocks") or []
    corpus = "\n".join(block.get("text") or "" for block in blocks)
    folded_corpus = fold_width(corpus)
    width = float(spec.get("image_width") or 0)
    height = float(spec.get("image_height") or 0)
    unconfirmed = {
        item.get("key")
        for item in spec.get("candidates") or []
        if item.get("role_basis") in {"FIELD_ROLE_UNCONFIRMED", "TITLE_CLUE", "TITLE_REGION"}
    }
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
        value = str(field.get("value_raw") or "").strip()
        quote = (field.get("evidence_quote") or "").strip()
        polygon = field.get("polygon_roi")
        if not value:
            notes.append(warning("VLM_FIELD_REJECTED", f"字段 {key} 没有值"))
            continue
        matched = _blocks_containing(blocks, quote) if quote else []
        quote_has_value = bool(quote) and fold_width(value) in fold_width(quote)
        if quote and matched and not quote_has_value:
            notes.append(warning("VLM_QUOTE_MISMATCH", f"字段 {key} 的引文对不上字段值"))
            continue
        if not (quote and matched and quote_has_value):
            if fold_width(value) not in folded_corpus and _polygon_inside(polygon, width, height):
                notes.append(warning(
                    "VLM_UNVERIFIED_CLUE",
                    f"字段 {key} 的值不在已有 OCR 中，仅保留区域线索",
                    clue={
                        "key": key,
                        "value_raw": value,
                        "evidence_quote": quote,
                        "polygon_roi": polygon,
                        "role_basis": field.get("role_basis") or "",
                        "block_id": field.get("block_id"),
                    },
                ))
            elif polygon and not _polygon_inside(polygon, width, height):
                notes.append(warning("VLM_FIELD_REJECTED", f"字段 {key} 的位置超出安全区域"))
            else:
                notes.append(warning("VLM_FIELD_REJECTED", f"字段 {key} 缺少可回指的原文"))
            continue
        if key in unconfirmed and not field.get("role_basis"):
            notes.append(warning("VLM_FIELD_REJECTED", f"字段 {key} 缺少角色依据"))
            continue
        if field.get("block_id") and not any(block.get("block_id") == field.get("block_id") for block in matched):
            notes.append(warning("VLM_FIELD_REJECTED", f"字段 {key} 的来源块与引文不符"))
            continue
        if not _polygon_inside(polygon, width, height):
            notes.append(warning("VLM_FIELD_REJECTED", f"字段 {key} 的位置超出安全区域"))
            continue
        if not _polygon_matches_blocks(polygon, matched):
            notes.append(warning("VLM_FIELD_REJECTED", f"字段 {key} 的位置与引用块不符"))
            continue
        seen.add(key)
        accepted.append({
            "key": key,
            "value_raw": value,
            "evidence_quote": quote,
            "polygon_roi": polygon,
            "role_basis": field.get("role_basis") or "VLM",
            "block_id": field.get("block_id") or (matched[0].get("block_id") if matched else None),
        })
    return accepted, notes


def _blocks_containing(blocks: list, quote: str) -> list[dict]:
    folded = fold_width(quote)
    return [block for block in blocks if folded and folded in fold_width(block.get("text") or "")]


def _polygon_matches_blocks(polygon, blocks: list[dict]) -> bool:
    boxes = [block.get("polygon_roi") for block in blocks if block.get("polygon_roi")]
    if not boxes:
        return True
    return any(_boxes_overlap(polygon, box) for box in boxes)


def _polygon_inside(polygon, width: float, height: float) -> bool:
    if not isinstance(polygon, list) or len(polygon) < 3 or width <= 0 or height <= 0:
        return False
    for point in polygon:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            return False
        try:
            x, y = float(point[0]), float(point[1])
        except (TypeError, ValueError):
            return False
        if x < -2 or y < -2 or x > width + 2 or y > height + 2:
            return False
    return True
