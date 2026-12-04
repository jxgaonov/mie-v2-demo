from __future__ import annotations

import calendar
import re
import unicodedata
from typing import Any


# 长词在前。品名不能截中「产品名称」，称重不能写成净重，保质期不能写成失效日期。
ANCHOR_SPECS = [
    ("material_name", "field", ["产品名称", "物料名称", "产品名", "品名", "Material"]),
    ("batch_no", "field", ["批次号", "批号", "LOT", "Batch"]),
    ("production_date", "field", ["生产日期", "制造日期", "MFG"]),
    ("expiry_date", "field", ["有效期至", "失效日期", "有效期", "EXP"]),
    ("shelf_life", "observation", ["保质期"]),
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
_FIELD_SCORE = {"ANCHOR_SAME_LINE": 0.86, "ANCHOR_NEXT_LINE": 0.78, "TITLE_REGION": 0.8}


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


def block_center(block: dict) -> tuple[float, float]:
    poly = block.get("polygon_raw") or [[0, 0], [0, 0]]
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0


def normalize_point(x: float, y: float, bounds: tuple[float, float, float, float]) -> tuple[float, float]:
    x1, y1, x2, y2 = bounds
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    return (x - x1) / w, (y - y1) / h


def match_template(blocks: list[dict], label_bounds: tuple[float, float, float, float], bundle: dict) -> dict:
    """条件 A。动态值不能当锚词。多个模板相持则失败。"""
    ranked = []
    for template in bundle.get("templates") or []:
        if template.get("role") != "supplier":
            continue
        hits = []
        for anchor in template.get("anchors") or []:
            found = _anchor_hit(blocks, label_bounds, anchor)
            if found:
                hits.append(found)
        ranked.append((len(hits), template, hits))
    ranked.sort(key=lambda item: item[0], reverse=True)
    if not ranked or ranked[0][0] == 0:
        return {"status": "FAIL", "reason": "TEMPLATE_NOT_FOUND", "template": None, "hits": []}
    best_count, best, hits = ranked[0]
    need = int((best.get("baseline") or {}).get("anchor_min", 1))
    if best_count < need:
        return {"status": "FAIL", "reason": "ANCHOR_MISS", "template": best, "hits": hits, "observed": best_count, "expected": need}
    if len(ranked) > 1 and ranked[1][0] == best_count and ranked[1][0] > 0:
        return {"status": "FAIL", "reason": "TEMPLATE_TIE", "template": None, "hits": hits}
    return {"status": "PASS", "reason": None, "template": best, "hits": hits, "observed": best_count, "expected": need}


def _anchor_hit(blocks: list[dict], bounds, anchor: dict) -> dict | None:
    token = anchor["text"].lower()
    tol = float(anchor.get("tol", 0.08))
    for block in blocks:
        if token not in (block.get("text") or "").lower():
            continue
        cx, cy = block_center(block)
        nx, ny = normalize_point(cx, cy, bounds)
        if abs(nx - float(anchor["nx"])) <= tol and abs(ny - float(anchor["ny"])) <= tol:
            return {"anchor": anchor["text"], "block_id": block["block_id"], "nx": nx, "ny": ny}
    return None


def layout_check(blocks: list[dict], template: dict | None, bundle: dict) -> dict:
    """条件 C。没有已发布基线时失败，并与模板匹配分开记录。"""
    if not template:
        return {"status": "FAIL", "reason": "BASELINE_MISSING", "observed": None, "expected": None, "block_ids": []}
    baseline = template.get("baseline")
    if not baseline:
        return {"status": "FAIL", "reason": "BASELINE_MISSING", "observed": None, "expected": None, "block_ids": []}
    if baseline.get("ocr_version") and bundle.get("ocr_version") and baseline["ocr_version"] != bundle["ocr_version"]:
        return {
            "status": "FAIL",
            "reason": "BASELINE_VERSION_MISMATCH",
            "observed": bundle.get("ocr_version"),
            "expected": baseline.get("ocr_version"),
            "block_ids": [b["block_id"] for b in blocks],
        }
    count = len([b for b in blocks if (b.get("text") or "").strip()])
    lines = len({b.get("line_id") for b in blocks})
    lo, hi = baseline.get("block_count") or [1, 99]
    llo, lhi = baseline.get("line_count") or [1, 99]
    observed = {"block_count": count, "line_count": lines}
    expected = {"block_count": [lo, hi], "line_count": [llo, lhi]}
    if not (lo <= count <= hi and llo <= lines <= lhi):
        return {"status": "FAIL", "reason": "LAYOUT_OUT_OF_RANGE", "observed": observed, "expected": expected, "block_ids": [b["block_id"] for b in blocks]}
    return {"status": "PASS", "reason": None, "observed": observed, "expected": expected, "block_ids": []}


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


def decide_route(checks: list[dict]) -> dict:
    by_id = {item["check_id"]: item for item in checks}
    ok = all(by_id[key]["status"] == "PASS" for key in ("A", "B", "C", "D")) and by_id["E"]["status"] in {"PASS", "NOT_APPLICABLE"}
    return {
        "base_channel": "UIE" if ok else "RULE",
        "template_id": by_id["A"].get("template_id"),
        "template_version": by_id["A"].get("template_version"),
        "baseline_version": by_id["C"].get("baseline_version"),
        "passed_checks": [item["check_id"] for item in checks if item["status"] == "PASS"],
        "checks": checks,
        "reason_codes": [item["reason"] for item in checks if item.get("reason")],
    }


def build_checks(
    blocks: list[dict],
    label_bounds,
    bundle: dict,
    *,
    quality_status: str | None,
    crop_status: str | None,
    occluded_ratio: float,
    uie_requires_code: bool,
    code_ready: bool | None,
) -> list[dict]:
    matched = match_template(blocks, label_bounds, bundle)
    template = matched.get("template")
    layout = layout_check(blocks, template if matched["status"] == "PASS" else None, bundle)
    conf = confidence_check(blocks)
    visible = visibility_check(quality_status, crop_status, occluded_ratio)
    code = code_requirement_check(uie_requires_code, code_ready)
    baseline_version = None
    if template and template.get("baseline"):
        baseline_version = template["baseline"].get("source")
    return [
        _check("A", matched, template_id=(template or {}).get("template_id"), template_version=(template or {}).get("version")),
        _check("B", conf),
        _check("C", layout, baseline_version=baseline_version),
        _check("D", visible),
        _check("E", code),
    ]


def _check(check_id: str, result: dict, **extra: Any) -> dict:
    item = {
        "check_id": check_id,
        "status": result["status"],
        "observed": result.get("observed"),
        "expected": result.get("expected"),
        "reason": result.get("reason"),
        "block_ids": result.get("block_ids") or [],
    }
    item.update({k: v for k, v in extra.items() if v is not None})
    if result.get("template") and check_id == "A" and result["status"] == "PASS":
        item["template_id"] = result["template"]["template_id"]
        item["template_version"] = result["template"]["version"]
    return item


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
            if not raw and index + 1 < len(lines) and _near_line(line, lines[index + 1]) and not _find_anchors(_join_line(lines[index + 1]["blocks"])[0]):
                raw = _join_line(lines[index + 1]["blocks"])[0].strip(" ：:;")
                value_start = 0
                basis = "ANCHOR_NEXT_LINE"
                source_blocks = lines[index + 1]["blocks"]
                source_map = _join_line(source_blocks)[1]
            if hit["kind"] == "exclude" or not raw:
                continue
            item = _emit(hit, raw, engine, basis, source_blocks, source_map, value_start)
            if item:
                candidates.append(item)
            consumed_until = max(consumed_until, hit["end"])
        if hits:
            continue
        cy = _line_center(line)
        joined = text.strip()
        if (cy - y1) / height <= 0.28 and _looks_like_title(joined, blocks):
            candidates.append(_candidate("material_name", joined, normalize_value("material_name", joined), engine, line["blocks"], "TITLE_REGION", 0, len(joined), line["blocks"]))
        elif _isolated_word(joined):
            candidates.append(_candidate("material_name", joined, normalize_value("material_name", joined), engine, line["blocks"], "FIELD_ROLE_UNCONFIRMED", 0, len(joined), line["blocks"]))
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
    raw = text[cursor:end].strip(" ；;，,")
    return raw, cursor


def _emit(hit: dict, raw: str, engine: str, basis: str, blocks: list[dict], char_map: list, value_start: int) -> dict | None:
    key = hit["key"]
    kind = hit["kind"]
    if kind == "observation":
        return _candidate(key, raw, fold_width(raw), engine, blocks, f"OBSERVATION_{key.upper()}", value_start, value_start + len(raw), blocks, char_map)
    if key == "expiry_date" and norm_date(raw) is None and _DURATION.search(fold_width(raw)):
        return _candidate("shelf_life", raw, fold_width(raw), engine, blocks, "OBSERVATION_SHELF_LIFE", value_start, value_start + len(raw), blocks, char_map)
    if key == "batch_no":
        token = _BATCH_TOKEN.search(fold_width(raw))
        raw = token.group(0) if token else ""
        value_start = value_start
    value = normalize_value(key, raw) if raw else None
    if not raw or (key in {"production_date", "expiry_date", "net_weight", "batch_no"} and not value):
        return None
    return _candidate(key, raw, value, engine, blocks, basis, value_start, value_start + len(raw), blocks, char_map)


def _line_center(line: dict) -> float:
    return sum((item["_y1"] + item["_y2"]) / 2 for item in line["blocks"]) / len(line["blocks"])


def _looks_like_title(text: str, blocks: list[dict]) -> bool:
    if _find_anchors(text):
        return False
    joined = "\n".join(block.get("text") or "" for block in blocks)
    has_context = any(token in joined for token in ("净重", "规格", "LOT", "批号", "供应商", "生产日期"))
    return has_context and len(text) >= 2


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
