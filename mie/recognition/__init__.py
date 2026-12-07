from __future__ import annotations

import calendar
import re
import unicodedata
from typing import Any

from mie.domain.common import FIELD_KEYS


# 长词在前。品名不能截中「产品名称」，称重不能写成净重，保质期不能写成失效日期。
# 生产批号必须整词命中，否则内层「批号」会被词边界拦住，整行掉进品名拒绝。
ANCHOR_SPECS = [
    ("material_name", "field", ["产品名称", "物料名称", "产品名", "品名", "Material"]),
    ("batch_no", "field", ["生产批次号", "生产批号", "批次号", "批号", "LOT", "Batch"]),
    ("production_date", "field", ["生产日期", "制造日期", "MFG"]),
    ("expiry_date", "field", ["有效期至", "失效日期", "有效期", "EXP"]),
    ("shelf_life", "observation", ["保质期"]),
    ("origin", "observation", ["原产地", "产地"]),
    ("net_weight", "field", ["净含量", "净重", "Net Content", "Net Weight"]),
    ("gross_weight", "exclude", ["毛重", "Gross Weight", "Gross"]),
    ("weighing", "observation", ["散装称重", "称重"]),
    ("supplier", "field", ["供应商", "供货商", "Supplier"]),
    ("manufacturer", "observation", ["生产商", "制造商", "生产者"]),
    ("order_no", "exclude", ["订单号", "Order No.", "Order No"]),
    ("phone", "boundary", ["联系电话", "电话", "Tel"]),
    ("address", "boundary", ["公司地址", "地址"]),
    ("license", "boundary", ["生产许可证", "许可证编号", "许可证"]),
    ("standard", "boundary", ["执行标准", "产品标准"]),
    ("ingredients", "boundary", ["配料表", "配料"]),
]
_PHRASES = sorted(
    ((phrase, key, kind) for key, kind, phrases in ANCHOR_SPECS for phrase in phrases),
    key=lambda item: len(item[0]),
    reverse=True,
)
_DURATION = re.compile(r"\d+\s*(?:个\s*月|个月|天|年)")
_BATCH_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/\-]*")
_MASS = re.compile(r"(\d+(?:\.\d+)?)\s*(?:千克|kg|克|g)", re.I)
_VOLUME = re.compile(r"(\d+(?:\.\d+)?)\s*(?:毫升|ml|升|(?<![A-Za-z])L(?![A-Za-z]))", re.I)
_COUNT = re.compile(r"(\d+(?:\.\d+)?)\s*(?:袋|包|瓶|盒|支|片|个|听|罐)")
AMBIGUOUS_CHARS = set("0O1Il8B")
_BATCH_ANCHOR = re.compile(r"(?:生产批次号|生产批号|批次号|批号|LOT|Batch)", re.I)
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
    """A–E 矩阵的对照判断。文字主流程以 decide_admission 为准。"""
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


def decide_admission(
    blocks: list[dict],
    *,
    layout_result: dict | None,
    thresholds: dict | None,
    quality_status: str | None,
    crop_status: str | None,
    occluded_ratio: float,
) -> dict:
    """三道门各自给出观测。全部通过才进入 UIE，否则直接进入字段补证。"""
    gates = [
        _gate("layout", "版式匹配", _layout_gate(layout_result, thresholds)),
        _gate("ocr", "OCR 文本置信度", confidence_check(blocks)),
        _gate("occlusion", "遮挡", visibility_check(quality_status, crop_status, occluded_ratio)),
    ]
    passed = all(item["status"] == "PASS" for item in gates)
    entry = "UIE" if passed else "VLM"
    return {
        "entry": entry,
        "base_channel": entry,
        "requested_channel": entry,
        "executed_channel": entry,
        "gates": gates,
        "passed_checks": [item["gate_id"] for item in gates if item["status"] == "PASS"],
        "reason_codes": [item["reason"] for item in gates if item.get("reason")],
        "vlm_fields": [],
        "vlm_reason": None,
        "uie_scores": [],
        "field_sources": [],
    }


def _gate(gate_id: str, label: str, result: dict) -> dict:
    passed = result.get("status") == "PASS"
    return {
        "gate_id": gate_id,
        "label": label,
        "status": "PASS" if passed else "FAIL",
        "observed": result.get("observed"),
        "expected": result.get("expected"),
        "reason": result.get("reason") if passed else (result.get("reason") or "GATE_FAILED"),
        "block_ids": result.get("block_ids") or [],
    }


def _layout_gate(result: dict | None, thresholds: dict | None) -> dict:
    supported, structure = _heads_from_layout(result, thresholds)
    for head in (supported, structure):
        if head.get("status") == "PASS":
            continue
        reason = head.get("reason") or "LAYOUT_UNSUPPORTED"
        observed = "SKIPPED" if head.get("status") == "SKIPPED" else head.get("observed")
        return {
            "status": "FAIL",
            "reason": reason,
            "observed": observed,
            "expected": head.get("expected") or "OK",
            "block_ids": [],
        }
    return {
        "status": "PASS",
        "reason": None,
        "observed": {"a": supported.get("observed"), "c": structure.get("observed")},
        "expected": "supported",
        "block_ids": [],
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
        for hit_index, hit in enumerate(hits):
            value_end = hits[hit_index + 1]["start"] if hit_index + 1 < len(hits) else len(text)
            raw, value_start = _value_after(text, hit["end"], value_end)
            basis = "ANCHOR_SAME_LINE"
            source_blocks = line["blocks"]
            source_map = char_map
            anchor_blocks = _blocks_for_span(line["blocks"], char_map, hit["start"], hit["end"])
            if hit["kind"] == "boundary":
                candidates.append(_candidate("background", text.strip(), None, engine, line["blocks"], "DIAGNOSTIC_BACKGROUND", 0, len(text), line["blocks"], char_map))
                continue
            if hit["kind"] == "exclude":
                if raw:
                    candidates.append(_candidate(hit["key"], raw, fold_width(raw), engine, source_blocks, f"OBSERVATION_{hit['key'].upper()}", value_start, value_start + len(raw), source_blocks, source_map))
                continue
            if not raw and index + 1 < len(lines):
                next_text, next_map = _join_line(lines[index + 1]["blocks"])
                if _associated(line, lines[index + 1]) and _can_continue(next_text):
                    located = next_text.strip(" ：:;")
                    found_at = next_text.find(located) if located else -1
                    if found_at >= 0 and located:
                        raw = located
                        value_start = found_at
                        basis = "ANCHOR_NEXT_LINE"
                        source_blocks = lines[index + 1]["blocks"]
                        source_map = next_map
            if not raw:
                candidates.append(_candidate(hit["key"], "", None, engine, anchor_blocks, "VALUE_MISSING", hit["start"], hit["end"], anchor_blocks, char_map))
                continue
            item = _emit(hit, raw, engine, basis, source_blocks, source_map, value_start, anchor_blocks)
            if item:
                candidates.append(item)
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


def _associated(current: dict, nxt: dict) -> bool:
    """换行接续只接受紧挨着、且仍在同一列附近的下一块。"""
    if not _near_line(current, nxt):
        return False
    left = min(item["_x1"] for item in current["blocks"])
    right = max(item["_x2"] for item in current["blocks"])
    nxt_left = min(item["_x1"] for item in nxt["blocks"])
    width = max(right - left, 1.0)
    if nxt_left < left - width * 0.5:
        return False
    return nxt_left <= right + width


def _can_continue(text: str) -> bool:
    if _find_anchors(text):
        return False
    return bool((text or "").strip(" ：:;"))


def _blocks_for_span(blocks: list[dict], char_map: list, start: int, end: int) -> list[dict]:
    spans = _spans(char_map, start, end)
    ids = {item["block_id"] for item in spans}
    chosen = [block for block in blocks if block.get("block_id") in ids]
    return chosen or list(blocks)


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


def _prefix_gap(char: str) -> bool:
    """前缀字间只认空格，不把换行、批号、日期或重量里的分隔符吃掉。"""
    if char in "\n\r":
        return False
    folded = unicodedata.normalize("NFKC", char)
    return folded in " \t\u00a0"


def find_gapped_phrase(text: str, phrase: str) -> list[tuple[int, int]]:
    """在原文坐标里找字段前缀。字与字之间可以有半角、全角或连续空格。"""
    target = []
    for char in phrase or "":
        if _prefix_gap(char):
            continue
        target.extend(unicodedata.normalize("NFKC", char).casefold())
    if not target or not text:
        return []
    pieces = []
    for index, char in enumerate(text):
        folded = unicodedata.normalize("NFKC", char).casefold()
        for piece in folded:
            pieces.append((index, piece, _prefix_gap(char)))
    spans = []
    for start in range(len(pieces)):
        if pieces[start][2] or pieces[start][1] != target[0]:
            continue
        end = _consume_phrase(pieces, start, target)
        if end is None:
            continue
        spans.append((pieces[start][0], pieces[end - 1][0] + 1))
    return spans


def _consume_phrase(pieces: list[tuple], start: int, target: list[str]) -> int | None:
    gaps = 0
    cursor = start
    matched = 0
    while matched < len(target):
        if cursor >= len(pieces):
            return None
        _index, piece, gap = pieces[cursor]
        if gap:
            if matched == 0:
                return None
            gaps += 1
            if gaps > 16:
                return None
            cursor += 1
            continue
        if piece != target[matched]:
            return None
        gaps = 0
        matched += 1
        cursor += 1
    return cursor


def _find_anchors(text: str) -> list[dict]:
    occupied = [False] * len(text)
    found = []
    for phrase, key, kind in _PHRASES:
        for start, end in find_gapped_phrase(text, phrase):
            if start < 0 or end > len(text) or start >= end:
                continue
            if any(occupied[start:end]) or not _boundary_before(text, start):
                continue
            for cursor in range(start, end):
                occupied[cursor] = True
            found.append({"key": key, "kind": kind, "phrase": phrase, "start": start, "end": end})
    found.sort(key=lambda item: item["start"])
    return found


def _boundary_before(text: str, index: int) -> bool:
    if index <= 0:
        return True
    prev = unicodedata.normalize("NFKC", text[index - 1])
    return prev in " \t\r\n;；,，"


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


def _emit(hit: dict, raw: str, engine: str, basis: str, blocks: list[dict], char_map: list, value_start: int, anchor_blocks: list[dict] | None = None) -> dict | None:
    key = hit["key"]
    kind = hit["kind"]
    if kind == "observation":
        return _candidate(key, raw, fold_width(raw), engine, blocks, f"OBSERVATION_{key.upper()}", value_start, value_start + len(raw), blocks, char_map, anchor_blocks)
    if key == "expiry_date" and norm_date(raw) is None and _DURATION.search(fold_width(raw)):
        return _candidate("shelf_life", raw, fold_width(raw), engine, blocks, "OBSERVATION_SHELF_LIFE", value_start, value_start + len(raw), blocks, char_map, anchor_blocks)
    if key == "net_weight":
        value, reason = _classify_weight(raw)
        if reason:
            return _candidate(key, raw, None, engine, blocks, reason, value_start, value_start + len(raw), blocks, char_map, anchor_blocks)
        return _candidate(key, raw, value, engine, blocks, basis, value_start, value_start + len(raw), blocks, char_map, anchor_blocks)
    span_end = None
    if key == "batch_no":
        token = _BATCH_TOKEN.search(raw)
        if not token:
            return _candidate(key, raw, None, engine, blocks, "FORMAT_INVALID", value_start, value_start + len(raw), blocks, char_map, anchor_blocks)
        value_start += token.start()
        span_end = value_start + len(token.group(0))
        raw = token.group(0)
    value = normalize_value(key, raw) if raw else None
    if not raw or (key in {"production_date", "expiry_date", "batch_no"} and not value):
        return _candidate(key, raw, None, engine, blocks, "FORMAT_INVALID" if raw else "VALUE_MISSING", value_start, value_start + len(raw or ""), blocks, char_map, anchor_blocks)
    if span_end is None:
        span_end = value_start + len(raw)
    return _candidate(key, raw, value, engine, blocks, basis, value_start, span_end, blocks, char_map, anchor_blocks)


def _classify_weight(raw: str) -> tuple[str | None, str | None]:
    """净含量只在唯一的质量单位成立时采纳。体积、计数或并列重量保持歧义。"""
    text = fold_width(raw)
    masses = list(_MASS.finditer(text))
    if len(masses) == 1 and not _VOLUME.search(text) and not _COUNT.search(text):
        value = norm_weight(masses[0].group(0))
        if value:
            return value, None
    if not text.strip():
        return None, "VALUE_MISSING"
    return None, "FORMAT_INVALID"


def _line_center(line: dict) -> float:
    return sum((item["_y1"] + item["_y2"]) / 2 for item in line["blocks"]) / len(line["blocks"])


def _looks_like_title(text: str, blocks: list[dict]) -> bool:
    if _find_anchors(text) or _non_name_line(text):
        return False
    joined = "\n".join(block.get("text") or "" for block in blocks)
    has_context = any(token in joined for token in ("净含量", "净重", "规格", "LOT", "批号", "供应商", "生产日期"))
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


def _candidate(key, raw, value, engine, blocks, basis, start, end, _blocks, char_map=None, extra_blocks=None) -> dict:
    involved = blocks or []
    spans = _spans(char_map, start, end) if char_map else [{"block_id": involved[0]["block_id"], "start": start, "end": end}]
    if spans and involved:
        ids = {item["block_id"] for item in spans}
        chosen = [block for block in involved if block["block_id"] in ids]
        if chosen:
            involved = chosen
    block_ids = [block["block_id"] for block in involved]
    for block in extra_blocks or []:
        if block.get("block_id") and block["block_id"] not in block_ids:
            block_ids.append(block["block_id"])
    confidences = [float(block.get("confidence") or 0) for block in involved]
    return {
        "key": key,
        "value_raw": raw,
        "value": value,
        "engine": engine,
        "ocr_score": min(confidences) if confidences else 0,
        "engine_score": _FIELD_SCORE.get(basis, float(involved[0].get("confidence") or 0) if involved else 0),
        "role_basis": basis,
        "polygon_raw": involved[0].get("polygon_raw") if involved else None,
        "block_ids": block_ids,
        "spans": spans,
        "line_id": involved[0].get("line_id") if involved else None,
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
    """返回需要重读的批次行。判定用 OCR 分数，不用规则引擎的固定分。"""
    batch = [
        c for c in candidates
        if c.get("key") == "batch_no" and c.get("role_basis") not in {"FIELD_ROLE_UNCONFIRMED", "FIELD_PREFIX_REJECTED", "TITLE_CLUE"}
    ]
    lines = []
    if batch:
        for cand in batch:
            score = float(cand.get("ocr_score") or 0)
            raw = str(cand.get("value") or "")
            missing = not cand.get("value") or cand.get("role_basis") in {"VALUE_MISSING", "FORMAT_INVALID"}
            confused = any(ch in AMBIGUOUS_CHARS for ch in raw) and score < 0.90
            if missing or score < 0.75 or confused:
                item = dict(cand)
                item["anchor_only"] = not cand.get("value")
                lines.append(item)
        return lines
    for block in blocks:
        if _BATCH_ANCHOR.search(block.get("text") or ""):
            lines.append({
                "key": "batch_no",
                "value_raw": "",
                "value": None,
                "ocr_score": float(block.get("confidence") or 0),
                "engine_score": float(block.get("confidence") or 0),
                "polygon_raw": block.get("polygon_raw"),
                "block_ids": [block["block_id"]],
                "line_id": block.get("line_id"),
                "role_basis": "VALUE_MISSING",
                "anchor_only": True,
            })
    return lines


def accept_batch_text(raw: str) -> bool:
    text = fold_width(raw).strip()
    return bool(text) and _BATCH_TOKEN.fullmatch(text) is not None


def uie_adoptable(cand: dict) -> bool:
    if cand.get("key") not in FIELD_KEYS or not cand.get("value"):
        return False
    if cand.get("role_basis") != "UIE_SPAN":
        return False
    try:
        if float(cand.get("engine_score") or 0) < 0.75:
            return False
        if float(cand.get("ocr_score") or 0) < 0.75:
            return False
    except (TypeError, ValueError):
        return False
    return True


def plan_uie_followup(
    candidates: list[dict],
    raw_results: list[dict] | None,
    targets: list[str],
) -> tuple[list[dict], list[dict], list[str], str | None, list[dict]]:
    """留下概率达到 0.75 且位置有效的 UIE 字段。其余目标字段合成一次补证。"""
    raw_results = list(raw_results or [])
    grouped: dict[str, list[dict]] = {}
    for cand in candidates or []:
        grouped.setdefault(cand.get("key"), []).append(cand)
    wanted = [key for key in targets if key in FIELD_KEYS]
    kept: list[dict] = []
    sources = []
    scores = []
    gaps = []
    reasons = []
    empty = not raw_results
    for key in FIELD_KEYS:
        items = grouped.get(key) or []
        good = [item for item in items if uie_adoptable(item)]
        values = {item.get("value") for item in good}
        if len(values) > 1:
            kept.extend(good)
            scores.append({"key": key, "probability": _best_probability(good), "status": "CONFLICT", "reason": "FIELD_CONFLICT"})
            sources.append({"key": key, "source": "UIE", "fallback_reason": "FIELD_CONFLICT"})
            continue
        if len(values) == 1:
            kept.extend(good)
            scores.append({"key": key, "probability": _best_probability(good), "status": "PASS", "reason": None})
            sources.append({"key": key, "source": "UIE", "fallback_reason": None})
            continue
        if key not in wanted:
            sources.append({"key": key, "source": "NONE", "fallback_reason": None})
            continue
        reason = _score_gap_reason(key, raw_results, items, empty)
        gaps.append(key)
        reasons.append(reason)
        scores.append({"key": key, "probability": _best_probability(items), "status": "FAIL", "reason": reason})
        sources.append({"key": key, "source": "NONE", "fallback_reason": reason})
    return kept, sources, gaps, _aggregate_vlm_reason(reasons) if gaps else None, scores


def _best_probability(items: list[dict]):
    scores = []
    for item in items:
        try:
            scores.append(float(item.get("engine_score")))
        except (TypeError, ValueError):
            continue
    return max(scores) if scores else None


def _score_gap_reason(key: str, raw_results: list[dict], parsed: list[dict], empty: bool) -> str:
    raw = [item for item in raw_results if item.get("key") == key]
    if raw and all(not isinstance(item.get("probability"), (int, float)) or isinstance(item.get("probability"), bool) for item in raw):
        return "UIE_SCORE_MISSING"
    return _uie_gap_reason(key, raw_results, parsed, empty)


def _aggregate_vlm_reason(reasons: list[str]) -> str:
    unique = list(dict.fromkeys(reasons))
    if unique == ["BELOW_THRESHOLD"]:
        return "UIE_LOW_SCORE"
    if len(unique) == 1:
        return unique[0]
    return "UIE_GAP"


def _uie_gap_reason(key: str, raw_results: list[dict], parsed: list[dict], empty: bool) -> str:
    if empty:
        return "UIE_EMPTY"
    raw = [item for item in raw_results if item.get("key") == key]
    if not raw:
        return "UIE_FIELD_MISSING"
    if not parsed:
        return "UIE_OFFSET_INVALID"
    scores = []
    ocr_scores = []
    for item in parsed:
        try:
            scores.append(float(item.get("engine_score") or 0))
        except (TypeError, ValueError):
            scores.append(0.0)
        try:
            ocr_scores.append(float(item.get("ocr_score") or 0))
        except (TypeError, ValueError):
            ocr_scores.append(0.0)
    if scores and max(scores) < 0.75:
        return "BELOW_THRESHOLD"
    if ocr_scores and max(ocr_scores) < 0.75:
        return "BELOW_THRESHOLD"
    return "FIELD_ROLE_UNCONFIRMED"


def batch_region_in_roi(polygon_raw, roi_to_raw, width: int, height: int, *, anchor_only: bool = False, blockers: list | None = None):
    """把原图上的批次框映回标签 ROI。锚词单独出现时向右和下一行扩展，但避开其他标题。"""
    from mie.imaging.geometry import apply_polygon, invert_affine

    if not polygon_raw or not roi_to_raw or width <= 1 or height <= 1:
        return None
    try:
        inverse = invert_affine(roi_to_raw)
        roi_poly = apply_polygon(inverse, polygon_raw)
    except Exception:
        return None
    xs = [point[0] for point in roi_poly]
    ys = [point[1] for point in roi_poly]
    pad = 4.0
    origin = (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)
    x1, y1, x2, y2 = origin
    if anchor_only:
        line_h = max(8.0, (max(ys) - min(ys)) or 8.0)
        x2 += line_h * 6
        y2 += line_h * 1.2
    x1, y1, x2, y2 = _shrink_blockers(x1, y1, x2, y2, origin, inverse, blockers or [])
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(int(width), int(x2)), min(int(height), int(y2))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return x1, y1, x2, y2


def _shrink_blockers(x1, y1, x2, y2, origin, inverse, blockers: list) -> tuple[float, float, float, float]:
    from mie.imaging.geometry import apply_polygon

    ox1, oy1, ox2, oy2 = origin
    for polygon in blockers:
        if not polygon:
            continue
        try:
            mapped = apply_polygon(inverse, polygon)
        except Exception:
            continue
        cx = sum(point[0] for point in mapped) / len(mapped)
        cy = sum(point[1] for point in mapped) / len(mapped)
        if ox1 <= cx <= ox2 and oy1 <= cy <= oy2:
            continue
        if not (x1 <= cx <= x2 and y1 <= cy <= y2):
            continue
        top = min(point[1] for point in mapped)
        left = min(point[0] for point in mapped)
        if top > oy2 and top < y2:
            y2 = top
        if left > ox2 and left < x2:
            x2 = left
    return x1, y1, x2, y2


def line_image_box(polygon: list, pad: int = 4) -> tuple[int, int, int, int] | None:
    if not polygon:
        return None
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    return int(min(xs) - pad), int(min(ys) - pad), int(max(xs) + pad), int(max(ys) + pad)
