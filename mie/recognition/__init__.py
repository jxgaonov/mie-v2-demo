from __future__ import annotations

import calendar
import re
import unicodedata
from typing import Any

from mie.domain.common import FIELD_KEYS


# 长词在前。品名不能截中「产品名称」，称重不能写成净重，保质期不能写成失效日期。
ANCHOR_SPECS = [
    ("material_name", "field", ["产品名称", "物料名称", "产品名", "品名", "Material"]),
    ("batch_no", "field", ["批次号", "批号", "LOT", "Batch"]),
    ("production_date", "field", ["生产日期", "制造日期", "MFG"]),
    ("expiry_date", "field", ["有效期至", "失效日期", "有效期", "EXP"]),
    ("shelf_life", "observation", ["保质期"]),
    ("origin", "observation", ["原产地", "产地"]),
    ("net_weight", "field", ["净重", "Net Weight"]),
    ("gross_weight", "exclude", ["毛重", "Gross Weight", "Gross"]),
    ("weighing", "observation", ["散装称重", "称重"]),
    ("supplier", "field", ["供应商", "Supplier"]),
    ("manufacturer", "observation", ["生产商", "制造商"]),
    ("order_no", "exclude", ["订单号", "Order No.", "Order No"]),
]
_PHRASES = sorted(
    ((phrase, key, kind) for key, kind, phrases in ANCHOR_SPECS for phrase in phrases),
    key=lambda item: len(item[0]),
    reverse=True,
)
_DURATION = re.compile(r"\d+\s*(?:个\s*月|个月|天|年)")
_BATCH_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/\-]*")
AMBIGUOUS_CHARS = set("0O1Il8B")
_FIELD_SCORE = {"ANCHOR_SAME_LINE": 0.86, "ANCHOR_NEXT_LINE": 0.78}
_NON_NAME_LABELS = ("原产地", "产地", "地址", "规格")


def fold_width(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").strip()


def norm_batch(value: str) -> str:
    return fold_width(value).strip()


def norm_date(value: str) -> str | None:
    text = fold_width(value)
    match = re.search(r"(20\d{2})\s*[-/.年]\s*(\d{1,2})\s*[-/.月]\s*(\d{1,2})", text)
    if not match:
        match = re.search(r"(20\d{2})(\d{2})(\d{2})", text)
    if not match:
        return None
    year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
    if month < 1 or month > 12:
        return None
    last = calendar.monthrange(year, month)[1]
    if day < 1 or day > last:
        return None
    return f"{year:04d}-{month:02d}-{day:02d}"


def norm_weight(value: str) -> str | None:
    text = fold_width(value).replace(" ", "")
    text = text.replace("千克", "kg").replace("克", "g")
    match = re.search(r"([0-9]+(?:\.[0-9]+)?)(kg|g)", text, re.I)
    if not match:
        return None
    number = match.group(1)
    if number.endswith(".0"):
        number = number[:-2]
    return f"{number}{match.group(2).lower()}"


def norm_name(value: str) -> str:
    return re.sub(r"\s+", " ", fold_width(value)).strip()


def normalize_value(key: str, raw: str) -> str | None:
    if raw is None:
        return None
    if key == "batch_no":
        return norm_batch(raw)
    if key in {"production_date", "expiry_date"}:
        return norm_date(raw)
    if key == "net_weight":
        return norm_weight(raw)
    if key in {"material_name", "supplier"}:
        value = norm_name(raw)
        return value or None
    return fold_width(raw) or None


def confidence_check(blocks: list[dict]) -> dict:
    usable = [b for b in blocks if (b.get("text") or "").strip()]
    if not usable:
        return {"status": "FAIL", "reason": "EMPTY_OCR", "observed": [], "expected": ">=0.75", "block_ids": []}
    low = [b["block_id"] for b in usable if float(b.get("confidence") or 0) < 0.75]
    if low:
        return {"status": "FAIL", "reason": "LOW_CONFIDENCE", "observed": low, "expected": ">=0.75", "block_ids": low}
    return {"status": "PASS", "reason": None, "observed": len(usable), "expected": ">=0.75", "block_ids": []}


def visibility_check(quality_status: str | None, crop_status: str | None, occluded_ratio: float) -> dict:
    if quality_status == "RETAKE":
        return {"status": "FAIL", "reason": "IMAGE_RETAKE", "observed": quality_status, "expected": "PASS", "block_ids": []}
    if crop_status == "UNAVAILABLE":
        return {"status": "FAIL", "reason": "ROI_UNAVAILABLE", "observed": crop_status, "expected": "READY", "block_ids": []}
    if occluded_ratio >= 0.45:
        return {"status": "FAIL", "reason": "LARGE_OCCLUSION", "observed": occluded_ratio, "expected": "<0.45", "block_ids": []}
    return {"status": "PASS", "reason": None, "observed": {"quality": quality_status, "occlusion": occluded_ratio}, "expected": "readable", "block_ids": []}


def code_requirement_check(required: bool, code_ready: bool | None) -> dict:
    if not required:
        return {"status": "NOT_APPLICABLE", "reason": None, "observed": None, "expected": None, "block_ids": []}
    if code_ready:
        return {"status": "PASS", "reason": None, "observed": True, "expected": True, "block_ids": []}
    return {"status": "FAIL", "reason": "CODE_NOT_CONFIRMED", "observed": False, "expected": True, "block_ids": []}


def decide_route(checks: list[dict], *, mode: str = "off") -> dict:
    by_id = {item["check_id"]: item for item in checks}
    ok = all(by_id[key]["status"] == "PASS" for key in ("A", "B", "C", "D")) and by_id["E"]["status"] in {"PASS", "NOT_APPLICABLE"}
    requested = "UIE" if mode == "enforce" and ok else "RULE"
    return {
        "base_channel": requested,
        "requested_channel": requested,
        "executed_channel": requested,
        "passed_checks": [item["check_id"] for item in checks if item["status"] == "PASS"],
        "checks": checks,
        "reason_codes": [item["reason"] for item in checks if item.get("reason")],
    }


def build_checks(
    blocks: list[dict],
    *,
    quality_status: str | None,
    crop_status: str | None,
    occluded_ratio: float,
    uie_requires_code: bool,
    code_ready: bool | None,
    layout_result: dict | None,
    thresholds: dict | None,
) -> list[dict]:
    conf = confidence_check(blocks)
    visible = visibility_check(quality_status, crop_status, occluded_ratio)
    code = code_requirement_check(uie_requires_code, code_ready)
    blocked = [item for item in (conf, visible, code) if item["status"] == "FAIL"]
    if blocked:
        skipped = {"status": "SKIPPED", "reason": blocked[0]["reason"], "observed": None, "expected": None, "block_ids": []}
        supported, structure = skipped, dict(skipped)
    else:
        supported, structure = _heads_from_layout(layout_result, thresholds)
    return [
        _check("A", supported),
        _check("B", conf),
        _check("C", structure),
        _check("D", visible),
        _check("E", code),
    ]


def _heads_from_layout(result: dict | None, thresholds: dict | None) -> tuple[dict, dict]:
    status = (result or {}).get("status")
    reason = (result or {}).get("reason") or "LAYOUT_INFERENCE_FAILED"
    if status != "OK":
        state = "SKIPPED" if status == "SKIPPED" else "FAIL"
        blank = {"status": state, "reason": reason, "observed": None, "expected": None, "block_ids": []}
        return blank, dict(blank)
    scores = (result or {}).get("scores") or {}
    supported = _score_head(scores.get("a"), (thresholds or {}).get("a"), "LAYOUT_UNSUPPORTED_OR_UNCERTAIN")
    structure = _score_head(scores.get("c"), (thresholds or {}).get("c"), "LAYOUT_STRUCTURE_LOW")
    return supported, structure


def _score_head(score, threshold, low_reason: str) -> dict:
    observed = float(score) if isinstance(score, (int, float)) and not isinstance(score, bool) else None
    if observed is None or threshold is None or not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
        return {"status": "FAIL", "reason": "LAYOUT_THRESHOLD_UNSET", "observed": observed, "expected": threshold, "block_ids": []}
    if not (0 < float(threshold) < 1):
        return {"status": "FAIL", "reason": "LAYOUT_THRESHOLD_UNSET", "observed": observed, "expected": threshold, "block_ids": []}
    passed = observed >= float(threshold)
    return {
        "status": "PASS" if passed else "FAIL",
        "reason": None if passed else low_reason,
        "observed": observed,
        "expected": float(threshold),
        "block_ids": [],
    }


def _check(check_id: str, result: dict, **extra: Any) -> dict:
    item = {
        "check_id": check_id,
        "status": result["status"],
        "observed": result.get("observed"),
        "expected": result.get("expected"),
        "reason": result.get("reason"),
        "block_ids": result.get("block_ids") or [],
    }
    item.update({key: value for key, value in extra.items() if value is not None})
    return item


def serialize_ocr(blocks: list[dict]) -> tuple[str, list]:
    lines = _group_lines(blocks)
    text = ""
    char_map: list = []
    for index, line in enumerate(lines):
        if index:
            text += "\n"
            char_map.append(None)
        line_text, line_map = _join_line(line["blocks"])
        text += line_text
        char_map.extend(line_map)
    return text, char_map


def candidates_from_uie(content: str, char_map: list, results: list[dict], blocks: list[dict]) -> list[dict]:
    by_id = {block["block_id"]: block for block in blocks if block.get("block_id")}
    found = []
    for item in results or []:
        key = item.get("key")
        start, end = item.get("start"), item.get("end")
        raw = item.get("text") or ""
        if key not in FIELD_KEYS or not isinstance(start, int) or not isinstance(end, int):
            continue
        if start < 0 or end > len(content) or start >= end or content[start:end] != raw:
            continue
        spans = _spans(char_map, start, end)
        involved = [by_id[span["block_id"]] for span in spans if span["block_id"] in by_id]
        if not spans or not involved:
            continue
        value = normalize_value(key, raw)
        probability = item.get("probability")
        score = float(probability) if isinstance(probability, (int, float)) and not isinstance(probability, bool) else 0.0
        found.append({
            "key": key,
            "value_raw": raw,
            "value": value,
            "engine": "uie",
            "ocr_score": min(float(block.get("confidence") or 0) for block in involved),
            "engine_score": score,
            "role_basis": "UIE_SPAN",
            "polygon_raw": involved[0].get("polygon_raw"),
            "block_ids": [block["block_id"] for block in involved],
            "spans": spans,
            "line_id": involved[0].get("line_id"),
        })
    return found


def extract_fields(blocks: list[dict], *, engine: str, label_bounds) -> list[dict]:
    """按最长锚词和几何同行取字段。订单号、毛重只排除对应片段，不丢同块其他字段。"""
    lines = _group_lines(blocks)
    candidates = []
    x1, y1, x2, y2 = label_bounds
    height = max(1.0, y2 - y1)
    for index, line in enumerate(lines):
        text, char_map = _join_line(line["blocks"])
        hits = _find_anchors(text)
        consumed_until = 0
        for hit_index, hit in enumerate(hits):
            value_end = hits[hit_index + 1]["start"] if hit_index + 1 < len(hits) else len(text)
            raw, value_start = _value_after(text, hit["end"], value_end)
            basis = "ANCHOR_SAME_LINE"
            source_blocks = line["blocks"]
            source_map = char_map
            if not raw and index + 1 < len(lines):
                next_text, next_map = _join_line(lines[index + 1]["blocks"])
                if _near_line(line, lines[index + 1]) and not _find_anchors(next_text):
                    located = next_text.strip(" ：:;")
                    found_at = next_text.find(located) if located else -1
                    if found_at >= 0:
                        raw = located
                        value_start = found_at
                        basis = "ANCHOR_NEXT_LINE"
                        source_blocks = lines[index + 1]["blocks"]
                        source_map = next_map
            if hit["kind"] == "exclude" or not raw:
                continue
            item = _emit(hit, raw, engine, basis, source_blocks, source_map, value_start)
            if item:
                candidates.append(item)
            consumed_until = max(consumed_until, hit["end"])
        if hits:
            continue
        joined = text.strip()
        if not joined:
            continue
        start, end = _raw_span(text, joined)
        if _non_name_line(joined):
            candidates.append(_candidate("material_name", joined, None, engine, line["blocks"], "FIELD_PREFIX_REJECTED", start, end, line["blocks"], char_map))
        elif _isolated_word(joined):
            candidates.append(_candidate("material_name", joined, normalize_value("material_name", joined), engine, line["blocks"], "FIELD_ROLE_UNCONFIRMED", start, end, line["blocks"], char_map))
        elif (_line_center(line) - y1) / height <= 0.28 and _looks_like_title(joined, blocks):
            candidates.append(_candidate("material_name", joined, normalize_value("material_name", joined), engine, line["blocks"], "TITLE_CLUE", start, end, line["blocks"], char_map))
    return [item for item in candidates if item]


def _group_lines(blocks: list[dict]) -> list[dict]:
    prepared = []
    for block in blocks:
        if not (block.get("text") or "").strip():
            continue
        poly = block.get("polygon_raw") or [[0, 0]]
        xs = [point[0] for point in poly]
        ys = [point[1] for point in poly]
        prepared.append({
            **block,
            "_x1": min(xs),
            "_y1": min(ys),
            "_x2": max(xs),
            "_y2": max(ys),
            "_h": max(1.0, max(ys) - min(ys)),
        })
    prepared.sort(key=lambda item: (item["_y1"], item["_x1"], item.get("block_id", "")))
    lines: list[dict] = []
    for block in prepared:
        placed = False
        for line in lines:
            if _same_line(block, line["blocks"]):
                line["blocks"].append(block)
                placed = True
                break
        if not placed:
            lines.append({"blocks": [block]})
    for line in lines:
        line["blocks"].sort(key=lambda item: item["_x1"])
    return lines


def _same_line(block: dict, others: list[dict]) -> bool:
    y1 = min(item["_y1"] for item in others)
    y2 = max(item["_y2"] for item in others)
    overlap = min(block["_y2"], y2) - max(block["_y1"], y1)
    if overlap <= 0 or overlap / max(block["_h"], y2 - y1, 1.0) < 0.45:
        return False
    heights = sorted(item["_h"] for item in others)
    median = heights[len(heights) // 2]
    return not (block["_h"] > median * 2.4 or median > block["_h"] * 2.4)


def _near_line(current: dict, nxt: dict) -> bool:
    bottom = max(item["_y2"] for item in current["blocks"])
    top = min(item["_y1"] for item in nxt["blocks"])
    height = max(item["_h"] for item in current["blocks"])
    return 0 <= top - bottom <= height * 1.3


def _join_line(blocks: list[dict]) -> tuple[str, list]:
    text = ""
    char_map: list = []
    previous = None
    for block in blocks:
        raw = block.get("text") or ""
        if previous is not None and block["_x1"] - previous["_x2"] > max(previous["_h"], 1) * 0.6:
            text += " "
            char_map.append(None)
        for offset, _char in enumerate(raw):
            char_map.append((block["block_id"], offset))
        text += raw
        previous = block
    return text, char_map


def _find_anchors(text: str) -> list[dict]:
    occupied = [False] * len(text)
    found = []
    folded = text.lower()
    for phrase, key, kind in _PHRASES:
        token = phrase.lower()
        start = 0
        while True:
            index = folded.find(token, start)
            if index < 0:
                break
            end = index + len(token)
            if any(occupied[index:end]) or not _boundary_before(text, index):
                start = index + 1
                continue
            for cursor in range(index, end):
                occupied[cursor] = True
            found.append({"key": key, "kind": kind, "phrase": phrase, "start": index, "end": end})
            start = end
    found.sort(key=lambda item: item["start"])
    return found


def _boundary_before(text: str, index: int) -> bool:
    if index <= 0:
        return True
    return text[index - 1] in " \t\r\n;；,，"


def _value_after(text: str, start: int, end: int) -> tuple[str, int]:
    cursor = start
    while cursor < end and text[cursor] in " \t":
        cursor += 1
    if cursor < end and text[cursor] in ":：":
        cursor += 1
    while cursor < end and text[cursor] in " \t":
        cursor += 1
    window = text[cursor:end]
    raw = window.strip(" ；;，,")
    if not raw:
        return "", cursor
    offset = window.find(raw)
    return raw, cursor + (offset if offset >= 0 else 0)


def _emit(hit: dict, raw: str, engine: str, basis: str, blocks: list[dict], char_map: list, value_start: int) -> dict | None:
    key = hit["key"]
    kind = hit["kind"]
    if kind == "observation":
        return _candidate(key, raw, fold_width(raw), engine, blocks, f"OBSERVATION_{key.upper()}", value_start, value_start + len(raw), blocks, char_map)
    if key == "expiry_date" and norm_date(raw) is None and _DURATION.search(fold_width(raw)):
        return _candidate("shelf_life", raw, fold_width(raw), engine, blocks, "OBSERVATION_SHELF_LIFE", value_start, value_start + len(raw), blocks, char_map)
    span_end = None
    if key == "batch_no":
        direct = _BATCH_TOKEN.search(raw)
        if direct:
            value_start += direct.start()
            raw = direct.group(0)
        else:
            folded = fold_width(raw)
            token = _BATCH_TOKEN.search(folded)
            if not token:
                return None
            span_end = value_start + len(raw)
            raw = token.group(0)
    value = normalize_value(key, raw) if raw else None
    if not raw or (key in {"production_date", "expiry_date", "net_weight", "batch_no"} and not value):
        return None
    if span_end is None:
        span_end = value_start + len(raw)
    return _candidate(key, raw, value, engine, blocks, basis, value_start, span_end, blocks, char_map)


def _line_center(line: dict) -> float:
    return sum((item["_y1"] + item["_y2"]) / 2 for item in line["blocks"]) / len(line["blocks"])


def _looks_like_title(text: str, blocks: list[dict]) -> bool:
    if _find_anchors(text) or _non_name_line(text):
        return False
    joined = "\n".join(block.get("text") or "" for block in blocks)
    has_context = any(token in joined for token in ("净重", "规格", "LOT", "批号", "供应商", "生产日期"))
    return has_context and len(text) >= 2


def _non_name_line(text: str) -> bool:
    folded = fold_width(text).strip()
    if not folded:
        return False
    if ":" in folded or "：" in folded:
        return True
    compact = re.sub(r"\s+", "", folded)
    return any(compact.startswith(label) for label in _NON_NAME_LABELS)


def _raw_span(text: str, raw: str) -> tuple[int, int]:
    if not raw:
        return 0, 0
    start = text.find(raw)
    if start < 0:
        start = 0
    return start, start + len(raw)


def _isolated_word(text: str) -> bool:
    return len(text) <= 8 and " " not in text and ":" not in text and "：" not in text and not _find_anchors(text)


def _candidate(key, raw, value, engine, blocks, basis, start, end, _blocks, char_map=None) -> dict:
    involved = blocks
    spans = _spans(char_map, start, end) if char_map else [{"block_id": blocks[0]["block_id"], "start": start, "end": end}]
    if spans:
        ids = {item["block_id"] for item in spans}
        chosen = [block for block in blocks if block["block_id"] in ids]
        if chosen:
            involved = chosen
    confidences = [float(block.get("confidence") or 0) for block in involved]
    return {
        "key": key,
        "value_raw": raw,
        "value": value,
        "engine": engine,
        "ocr_score": min(confidences) if confidences else 0,
        "engine_score": _FIELD_SCORE.get(basis, float(involved[0].get("confidence") or 0)),
        "role_basis": basis,
        "polygon_raw": involved[0].get("polygon_raw"),
        "block_ids": [block["block_id"] for block in involved],
        "spans": spans,
        "line_id": involved[0].get("line_id"),
    }


def _spans(char_map: list | None, start: int, end: int) -> list[dict]:
    if not char_map:
        return []
    grouped = []
    for index in range(max(0, start), min(end, len(char_map))):
        mark = char_map[index]
        if mark is None:
            continue
        block_id, offset = mark
        if grouped and grouped[-1]["block_id"] == block_id and grouped[-1]["end"] == offset:
            grouped[-1]["end"] = offset + 1
        else:
            grouped.append({"block_id": block_id, "start": offset, "end": offset + 1})
    return grouped


def batch_reread_needed(blocks: list[dict], candidates: list[dict]) -> list[dict]:
    """返回需要 PARSeq 重读的批次行。置信度已高且无混淆字符时不重读。"""
    batch = [c for c in candidates if c["key"] == "batch_no" and c.get("role_basis") != "FIELD_ROLE_UNCONFIRMED"]
    lines = []
    if batch:
        for cand in batch:
            score = float(cand.get("engine_score") or 0)
            raw = cand.get("value_raw") or ""
            confused = any(ch in AMBIGUOUS_CHARS for ch in raw) and score < 0.90
            low = score < 0.75
            if low or confused or score < 0.65:
                lines.append(cand)
        return lines
    for block in blocks:
        if re.search(r"(?:LOT|Batch|批号|批次号)", block.get("text") or "", re.I):
            lines.append({
                "key": "batch_no",
                "value_raw": "",
                "engine_score": float(block.get("confidence") or 0),
                "polygon_raw": block.get("polygon_raw"),
                "block_ids": [block["block_id"]],
                "line_id": block.get("line_id"),
                "role_basis": "LOT_ANCHOR_MISREAD",
            })
    return lines


def line_image_box(polygon: list, pad: int = 4) -> tuple[int, int, int, int] | None:
    if not polygon:
        return None
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    return int(min(xs) - pad), int(min(ys) - pad), int(max(xs) + pad), int(max(ys) + pad)
