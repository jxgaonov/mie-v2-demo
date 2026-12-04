from __future__ import annotations

import calendar
import re
import unicodedata
from typing import Any


ANCHOR_PATTERNS = [
    ("batch_no", re.compile(r"(?:LOT|Batch|批号|批次号)\s*[:：]?\s*([A-Za-z0-9][A-Za-z0-9._/\-]*)", re.I)),
    ("production_date", re.compile(r"(?:MFG|生产日期|制造日期)\s*[:：]?\s*([0-9]{4}[-/.年][0-9]{1,2}[-/.月][0-9]{1,2}日?|[0-9]{8})")),
    ("expiry_date", re.compile(r"(?:EXP|有效期至|失效日期|有效期)\s*[:：]?\s*([0-9]{4}[-/.年][0-9]{1,2}[-/.月][0-9]{1,2}日?|[0-9]{8})")),
    ("net_weight", re.compile(r"(?:净重|Net\s*Weight)\s*[:：]?\s*([0-9]+(?:\.[0-9]+)?\s*(?:kg|g|千克|克))", re.I)),
    ("supplier", re.compile(r"(?:供应商|Supplier)\s*[:：]?\s*(.+)$", re.I)),
    ("material_name", re.compile(r"(?:品名|物料名称|Material)\s*[:：]?\s*(.+)$", re.I)),
]

ORDER_NO = re.compile(r"(?:订单号|Order\s*No\.?)\s*[:：]?\s*(\S+)", re.I)
GROSS = re.compile(r"(?:毛重|Gross)", re.I)
AMBIGUOUS_CHARS = set("0O1Il8B")


def fold_width(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").strip()


def norm_batch(value: str) -> str:
    return fold_width(value).strip()


def norm_date(value: str) -> str | None:
    text = fold_width(value)
    match = re.search(r"(20\d{2})[-/.年](\d{1,2})[-/.月](\d{1,2})", text)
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
    """在标签范围内按锚词、同行和标题位置生成字段候选。"""
    ordered = sorted(blocks, key=lambda b: (b.get("line_id", 0), b.get("column_id", 0), b.get("block_id", "")))
    candidates = []
    x1, y1, x2, y2 = label_bounds
    height = max(1.0, y2 - y1)
    for block in ordered:
        text = (block.get("text") or "").strip()
        if not text:
            continue
        if ORDER_NO.search(text) or GROSS.search(text):
            continue
        for key, pattern in ANCHOR_PATTERNS:
            match = pattern.search(text)
            if not match:
                continue
            raw = match.group(1).strip(" ：:;")
            start = match.start(1)
            end = match.end(1)
            value = normalize_value(key, raw)
            if key in {"production_date", "expiry_date", "net_weight"} and value is None:
                continue
            candidates.append(_candidate(key, raw, value, engine, block, "ANCHOR_SAME_LINE", start, end))
            break
        else:
            cy = block_center(block)[1]
            top_ratio = (cy - y1) / height
            if top_ratio <= 0.28 and _looks_like_title(text, ordered):
                value = normalize_value("material_name", text)
                candidates.append(_candidate("material_name", text, value, engine, block, "TITLE_REGION", 0, len(text)))
            elif _isolated_word(text):
                candidates.append(_candidate("material_name", text, normalize_value("material_name", text), engine, block, "FIELD_ROLE_UNCONFIRMED", 0, len(text)))
    return candidates


def _looks_like_title(text: str, blocks: list[dict]) -> bool:
    if ORDER_NO.search(text) or any(p.search(text) for _, p in ANCHOR_PATTERNS):
        return False
    joined = "\n".join(b.get("text") or "" for b in blocks)
    has_context = any(token in joined for token in ("净重", "规格", "LOT", "批号", "供应商"))
    return has_context and len(text) >= 2


def _isolated_word(text: str) -> bool:
    return len(text) <= 8 and " " not in text and ":" not in text and "：" not in text


def _candidate(key, raw, value, engine, block, basis, start, end) -> dict:
    return {
        "key": key,
        "value_raw": raw,
        "value": value,
        "engine": engine,
        "engine_score": float(block.get("confidence") or 0),
        "role_basis": basis,
        "polygon_raw": block.get("polygon_raw"),
        "block_ids": [block["block_id"]],
        "spans": [{"block_id": block["block_id"], "start": start, "end": end}],
        "line_id": block.get("line_id"),
    }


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
