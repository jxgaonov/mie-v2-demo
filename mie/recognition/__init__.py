from __future__ import annotations

import calendar
import contextlib
import contextvars
import re
import unicodedata
from datetime import date, timedelta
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
    ("product_no", "exclude", ["产品编号", "Product No.", "Product No", "货号"]),
    ("phone", "boundary", ["联系电话", "电话", "Tel"]),
    ("address", "boundary", ["公司地址", "地址"]),
    ("license", "boundary", ["生产许可证", "许可证编号", "许可证"]),
    ("standard", "boundary", ["执行标准", "产品标准"]),
    ("ingredients", "boundary", ["配料表", "配料"]),
]
_SEGMENT_ANCHORS = [
    (key, kind, phrases)
    for key, kind, phrases in ANCHOR_SPECS
    if kind in {"exclude", "boundary", "observation"} and key not in FIELD_KEYS
]
_PHRASES = sorted(
    ((phrase, key, kind) for key, kind, phrases in ANCHOR_SPECS for phrase in phrases),
    key=lambda item: len(item[0]),
    reverse=True,
)
_DURATION = re.compile(r"\d+\s*(?:个\s*月|个月|天|年)")
_BATCH_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/\-]*")
_MASS = re.compile(r"(\d+(?:\.\d+)?)\s*(?:千克|公斤|kg|克|g)", re.I)
_VOLUME = re.compile(r"(\d+(?:\.\d+)?)\s*(?:毫升|ml|升|(?<![A-Za-z])L(?![A-Za-z]))", re.I)
_COUNT = re.compile(r"(\d+(?:\.\d+)?)\s*(?:袋|包|瓶|盒|支|片|个|听|罐)")
AMBIGUOUS_CHARS = set("0O1Il8B")
# 字段锚词左侧合法分隔：空格、标点、冒号，以及清单式标签的方头括号。
PREFIX_BOUNDARY_BEFORE = " \t\r\n;；,，:：\u3000【」】〔〕"
_BATCH_ANCHOR = re.compile(r"(?:生产批次号|生产批号|批次号|批号|LOT|Batch)", re.I)
_FIELD_SCORE = {"ANCHOR_SAME_LINE": 0.86, "ANCHOR_NEXT_LINE": 0.78}
_NON_NAME_LABELS = ("原产地", "产地", "地址", "规格")


_RULES: contextvars.ContextVar = contextvars.ContextVar("mie_field_rules", default=None)
_INSTALLED = {"digest": None}


def active_rules() -> dict:
    """当前任务快照优先，否则用进程里已经校验过的配置。"""
    found = _RULES.get()
    if isinstance(found, dict) and found.get("roles"):
        return found
    from mie.semantics import current

    return current()


@contextlib.contextmanager
def rules_scope(rules: dict | None):
    """把这一次抽取、补证和换算固定在任务收图时的规则上。"""
    if not isinstance(rules, dict) or not rules.get("roles"):
        yield None
        return
    token = _RULES.set(rules)
    try:
        yield rules
    finally:
        _RULES.reset(token)


def fold_width(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").strip()


def norm_batch(value: str) -> str:
    return fold_width(value).strip()


def norm_date(value: str) -> str | None:
    text = fold_width(value)
    match = re.search(
        r"(?<![0-9A-Za-z])(20\d{2})\s*[-/.年]\s*(\d{1,2})\s*[-/.月]\s*(\d{1,2})(?![0-9])",
        text,
    )
    if not match:
        compact = re.sub(r"\s+", "", text)
        if re.fullmatch(r"(20\d{2})(\d{2})(\d{2})", compact):
            match = re.fullmatch(r"(20\d{2})(\d{2})(\d{2})", compact)
        else:
            match = re.search(r"(?<![0-9A-Za-z])(20\d{2})(\d{2})(\d{2})(?![0-9])", compact)
            if match and len(match.group(0)) != 8:
                match = None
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
    """只接受配置里的质量单位，并换成约定的 kg/g 写法。"""
    text = fold_width(value).replace(" ", "")
    units = sorted(active_rules()["units"]["mass"], key=lambda item: len(item["text"]), reverse=True)
    pattern = "(?:" + "|".join(re.escape(item["text"]) for item in units) + ")"
    match = re.search(rf"([0-9]+(?:\.[0-9]+)?)({pattern})", text, re.I)
    if not match:
        return None
    number = match.group(1)
    if number.endswith(".0"):
        number = number[:-2]
    token = match.group(2)
    canonical = next((item["canonical"] for item in units if item["text"].lower() == token.lower()), token.lower())
    return f"{number}{canonical}"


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
        if key == "supplier":
            from mie.recognition.supplier_resolution import strip_organization_value

            raw = strip_organization_value(raw)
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


def prepare_match_text(text: str) -> list[tuple[int, str, bool]]:
    """逐字符 NFKC、casefold 与间隙标记，供同一段文本上的多次前缀匹配复用。"""
    pieces: list[tuple[int, str, bool]] = []
    for index, char in enumerate(text or ""):
        folded = unicodedata.normalize("NFKC", char).casefold()
        gap = _prefix_gap(char)
        for piece in folded:
            pieces.append((index, piece, gap))
    return pieces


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


def candidates_from_uie(
    content: str,
    char_map: list,
    results: list[dict],
    blocks: list[dict],
    *,
    content_anchors: list[dict] | None = None,
) -> list[dict]:
    """UIE 先证明文字能回溯，再由锚词位置确认角色。高分本身不能确认角色。"""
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
        probability = item.get("probability")
        finite = isinstance(probability, (int, float)) and not isinstance(probability, bool)
        score = float(probability) if finite else 0.0
        role = _confirm_span_role(key, content, start, end, anchors=content_anchors)
        if role != "UIE_ROLE_CONFIRMED":
            from mie.adapters import vlm_accept
            from mie.recognition.field_binding import bind_field_role

            bound, _code, _binding = bind_field_role(
                blocks,
                key,
                raw,
                involved,
                layout_value=None,
                local_role=vlm_accept.local_role,
                group_lines=_group_lines,
                line_text=vlm_accept._line_text,
                associated=_spatial_associated,
                nearest_anchor=vlm_accept._nearest_anchor,
                value_spans=vlm_accept._value_spans,
                fold_width=fold_width,
            )
            if bound:
                role = "UIE_ROLE_CONFIRMED"
        value = normalize_value(key, raw)
        reject = None
        if key == "expiry_date" and value is None and _duration_token(raw):
            key = "shelf_life"
            value = fold_width(raw)
            role = "OBSERVATION_SHELF_LIFE"
        elif key == "net_weight":
            judged, reason = _classify_weight(raw, _header_before(content, start))
            value = judged
            if reason:
                reject = reason
        elif key in {"production_date", "expiry_date", "batch_no"} and raw and not value:
            reject = "FORMAT_INVALID"
        elif key == "supplier" and _hint_only(raw):
            value = None
            reject = "FIELD_ROLE_UNCONFIRMED"
        elif key == "material_name":
            from mie.recognition.spatial import (
                label_bounds_from_blocks,
                material_name_fragment_is_foreign_field,
                material_name_uie_value_is_phantom,
                polish_material_name_raw,
            )

            bounds = label_bounds_from_blocks(blocks)
            if material_name_uie_value_is_phantom(raw, involved, label_bounds=bounds, all_blocks=blocks):
                role = "UIE_SPAN"
                reject = "FIELD_ROLE_UNCONFIRMED"
            elif material_name_fragment_is_foreign_field(raw, _find_anchors):
                role = "UIE_SPAN"
                reject = "FIELD_ROLE_UNCONFIRMED"
            else:
                polished = polish_material_name_raw(raw, _find_anchors)
                if polished and polished != raw.strip():
                    raw = polished
                    value = normalize_value(key, raw)
        if role == "UIE_SPAN" and reject is None:
            reject = "FIELD_ROLE_UNCONFIRMED"
        if not finite and reject is None:
            reject = "UIE_SCORE_MISSING"
        found.append({
            "key": key,
            "value_raw": raw,
            "value": value,
            "engine": "uie",
            "ocr_score": min(float(block.get("confidence") or 0) for block in involved),
            "engine_score": score,
            "role_basis": role,
            "reject_reason": reject,
            "polygon_raw": involved[0].get("polygon_raw"),
            "block_ids": [block["block_id"] for block in involved],
            "spans": spans,
            "line_id": involved[0].get("line_id"),
        })
    return found


def extract_fields(blocks: list[dict], *, engine: str, label_bounds) -> list[dict]:
    """按最长锚词和几何同行取字段。订单号、毛重只排除对应片段，不丢同块其他字段。"""
    from mie.recognition.spatial import (
        LabelSpatialLayout,
        collect_value_column_continuation,
        collect_value_continuation,
        merge_header_lines,
        merge_split_header_row,
        pick_column_value,
        attach_layout_pairing,
        drop_phantom_material_name_blocks,
        polish_material_name_raw,
        refine_material_name_value,
        row_label_edge,
        split_row_columns,
        stitch_material_name_value_column,
        clip_blocks_before_foreign_field,
        pairing_note,
        material_stitch_cross_row_ambiguous,
        material_stitch_reread_block_ids,
        material_name_from_region_reread,
    )

    layout = LabelSpatialLayout.from_blocks(blocks, label_bounds=label_bounds)
    lines = layout.as_display_lines()
    candidates = []
    x1, y1, x2, y2 = label_bounds
    height = max(1.0, y2 - y1)
    consumed_lines: set[int] = set()
    for index, line in enumerate(lines):
        if index in consumed_lines:
            continue
        text, char_map = _join_line(line["blocks"])
        line_prepared = prepare_match_text(text)
        header_blocks = list(line["blocks"])
        if index + 1 < len(lines) and index + 1 not in consumed_lines:
            lower = lines[index + 1]["blocks"]
            stitched = merge_split_header_row(
                layout,
                line["blocks"],
                lower,
                join_line=_join_line,
            )
            if stitched:
                header_prefix, header_map, _h1, _h2 = stitched
                label_edge = row_label_edge(line["blocks"], layout._median_h)
                _, upper_right = split_row_columns(line["blocks"], label_edge, layout._median_h)
                _, lower_right = split_row_columns(lower, label_edge, layout._median_h)
                tail_blocks = sorted(list(upper_right) + list(lower_right), key=lambda item: item["_x1"])
                if tail_blocks:
                    tail_text, tail_map = _join_line(tail_blocks)
                    text = f"{header_prefix} {tail_text}".strip() if tail_text else header_prefix
                    char_map = list(header_map)
                    if tail_text and header_prefix:
                        char_map.append(None)
                    char_map.extend(tail_map)
                else:
                    text, char_map = header_prefix, list(header_map)
                line_prepared = prepare_match_text(text)
                header_blocks = list(line["blocks"]) + list(lower)
                consumed_lines.add(index + 1)
        row_blocks = list(line["blocks"])
        anchor_segments = [
            {
                "text": text,
                "char_map": char_map,
                "blocks": row_blocks,
                "hits": _find_anchors(text, prepared=line_prepared),
                "prepared": line_prepared,
                "anchor_blocks": None,
            }
        ]
        line_had_anchor_hits = False
        for segment in anchor_segments:
            text = segment["text"]
            char_map = segment["char_map"]
            header_blocks = segment["blocks"]
            line_prepared = segment["prepared"]
            hits = segment["hits"]
            segment_anchor_blocks = segment.get("anchor_blocks")
            if hits:
                line_had_anchor_hits = True
            for hit_index, hit in enumerate(hits):
                anchor_end = _compound_header_end(text, hit)
                value_end = hits[hit_index + 1]["start"] if hit_index + 1 < len(hits) else len(text)
                header_line = text[hit["start"]:]
                basis = "ANCHOR_SAME_LINE"
                source_blocks = header_blocks
                source_map = char_map
                anchor_blocks = segment_anchor_blocks or _blocks_for_span(
                    header_blocks,
                    char_map,
                    hit["start"],
                    hit["end"],
                )
                layout_pairing: list[dict] | None = [] if hit["key"] == "material_name" else None
                _wide_table_keys = frozenset({
                    "production_date",
                    "expiry_date",
                    "batch_no",
                    "net_weight",
                    "shelf_life",
                })
                raw, value_start = "", 0
                if hit["key"] in _wide_table_keys and anchor_blocks:
                    column_pick = pick_column_value(
                        layout,
                        hit["key"],
                        anchor_blocks,
                        layout.row_index(anchor_blocks[0].get("block_id") or "") or index,
                        join_line=_join_line,
                        norm_date=norm_date,
                        norm_batch=norm_batch,
                        classify_weight=_classify_weight,
                        norm_name=norm_name,
                        find_anchors=_find_anchors,
                    )
                    if column_pick:
                        raw, source_blocks = column_pick
                        _, source_map = _join_line(source_blocks)
                        joined_text, _ = _join_line(source_blocks)
                        value_start = joined_text.find(raw)
                        if value_start < 0:
                            value_start = 0
                        basis = "ANCHOR_NEXT_LINE"
                if not raw:
                    raw, value_start = _value_after(text, anchor_end, value_end)
                if hit["kind"] == "boundary":
                    candidates.append(_candidate("background", text.strip(), None, engine, line["blocks"], "DIAGNOSTIC_BACKGROUND", 0, len(text), line["blocks"], char_map))
                    continue
                if hit["kind"] == "exclude":
                    if raw:
                        candidates.append(_candidate(hit["key"], raw, fold_width(raw), engine, source_blocks, f"OBSERVATION_{hit['key'].upper()}", value_start, value_start + len(raw), source_blocks, source_map))
                    continue
                if hit["key"] == "net_weight" and _lone_mass_unit(raw):
                    raw = ""
                if not raw:
                    row_pick = layout.value_after_anchor_in_row(
                        anchor_blocks,
                        join_line=_join_line,
                        value_after=_value_after,
                        find_anchors=_find_anchors,
                        anchor_char_end=anchor_end,
                    )
                    if row_pick:
                        raw, value_start, source_blocks, source_map = row_pick
                        basis = "ANCHOR_SAME_LINE"
                if not raw:
                    column_pick = pick_column_value(
                        layout,
                        hit["key"],
                        anchor_blocks,
                        layout.row_index(anchor_blocks[0].get("block_id") or "") or index,
                        join_line=_join_line,
                        norm_date=norm_date,
                        norm_batch=norm_batch,
                        classify_weight=_classify_weight,
                        norm_name=norm_name,
                        find_anchors=_find_anchors,
                    )
                    if column_pick:
                        raw, source_blocks = column_pick
                        _, source_map = _join_line(source_blocks)
                        joined_text, _ = _join_line(source_blocks)
                        value_start = joined_text.find(raw)
                        if value_start < 0:
                            value_start = 0
                        basis = "ANCHOR_NEXT_LINE"
                if not raw and index + 1 < len(lines) and index + 1 not in consumed_lines:
                    next_text, next_map = _join_line(lines[index + 1]["blocks"])
                    if layout.associated(line["blocks"], lines[index + 1]["blocks"]) and _can_continue(next_text):
                        located = next_text.strip(" ：:;")
                        found_at = next_text.find(located) if located else -1
                        if found_at >= 0 and located:
                            raw = located
                            value_start = found_at
                            basis = "ANCHOR_NEXT_LINE"
                            source_blocks = lines[index + 1]["blocks"]
                            source_map = next_map
                pre_stitch_raw = None
                pre_stitch_blocks: list[dict] = []
                if raw:
                    if hit["key"] == "material_name" and layout_pairing is not None:
                        first_code = "ANCHOR_NEXT_LINE" if basis == "ANCHOR_NEXT_LINE" else "SAME_LAYOUT_ROW"
                        pairing_note(
                            layout_pairing,
                            first_code,
                            detail="锚点命中后首段取值（几何行内）",
                            basis=basis,
                            preview=(raw or "")[:80],
                        )
                    continued = collect_value_continuation(
                        layout,
                        hit["key"],
                        raw,
                        source_blocks,
                        layout.row_index((source_blocks[0].get("block_id") or "")) if source_blocks else index,
                        join_line=_join_line,
                        norm_date=norm_date,
                        can_continue=_can_continue,
                        find_anchors=_find_anchors,
                    )
                    if continued:
                        raw, source_blocks, _extra_map = continued
                        _, source_map = _join_line(source_blocks)
                        joined_text, _ = _join_line(source_blocks)
                        value_start = joined_text.find(raw)
                        if value_start < 0:
                            compact = raw.replace(" ", "")
                            value_start = joined_text.replace(" ", "").find(compact)
                            if value_start < 0:
                                value_start = 0
                    row_for_column = (
                        layout.row_index((source_blocks[0].get("block_id") or ""))
                        if source_blocks
                        else layout.row_index((anchor_blocks[0].get("block_id") or "")) if anchor_blocks else index
                    )
                    pre_stitch_raw = raw
                    pre_stitch_blocks = list(source_blocks)
                    column_more = collect_value_column_continuation(
                        layout,
                        hit["key"],
                        raw,
                        source_blocks,
                        anchor_blocks,
                        row_for_column if row_for_column is not None else index,
                        join_line=_join_line,
                        norm_date=norm_date,
                        norm_batch=norm_batch,
                        classify_weight=_classify_weight,
                        norm_name=norm_name,
                        find_anchors=_find_anchors,
                        pairing=layout_pairing,
                    )
                    if column_more:
                        raw, source_blocks = column_more
                        _, source_map = _join_line(source_blocks)
                        joined_text, _ = _join_line(source_blocks)
                        value_start = joined_text.find(raw)
                        if value_start < 0:
                            compact = raw.replace(" ", "")
                            value_start = joined_text.replace(" ", "").find(compact)
                            if value_start < 0:
                                value_start = 0
                if not raw:
                    candidates.append(_candidate(hit["key"], "", None, engine, anchor_blocks, "VALUE_MISSING", hit["start"], hit["end"], anchor_blocks, char_map))
                    continue
                if hit["key"] == "material_name":
                    raw = polish_material_name_raw(raw, _find_anchors)
                    source_blocks = drop_phantom_material_name_blocks(source_blocks, anchor_blocks, layout)
                    source_blocks = clip_blocks_before_foreign_field(
                        source_blocks,
                        _find_anchors,
                        pairing=layout_pairing,
                    )
                    joined_text, _ = _join_line(source_blocks)
                    if raw and raw not in joined_text:
                        compact = raw.replace(" ", "")
                        if compact in joined_text.replace(" ", ""):
                            pos = joined_text.replace(" ", "").find(compact)
                            raw = joined_text[pos : pos + len(raw)] if pos >= 0 else joined_text[: len(raw)]
                        else:
                            raw = joined_text.strip() or raw
                    refined = refine_material_name_value(
                        raw,
                        source_blocks,
                        join_line=_join_line,
                        find_anchors=_find_anchors,
                        pairing=layout_pairing,
                    )
                    if refined:
                        raw, source_blocks = refined
                        _, source_map = _join_line(source_blocks)
                        joined_text, _ = _join_line(source_blocks)
                        value_start = joined_text.find(raw.split()[0]) if raw else 0
                        if value_start < 0:
                            value_start = 0
                item = _emit(hit, raw, engine, basis, source_blocks, source_map, value_start, anchor_blocks, header_line)
                if item:
                    if hit["key"] == "material_name" and layout_pairing is not None:
                        anchor_ri = layout.row_index((anchor_blocks[0].get("block_id") or "")) if anchor_blocks else index
                        value_ri = (
                            layout.row_index((source_blocks[0].get("block_id") or ""))
                            if source_blocks
                            else anchor_ri
                        )
                        ambiguous = material_stitch_cross_row_ambiguous(
                            layout_pairing,
                            basis=basis,
                            anchor_row_index=anchor_ri,
                            value_row_index=value_ri,
                        )
                        if ambiguous:
                            pairing_note(
                                layout_pairing,
                                "STITCH_UNCERTAIN",
                                detail="跨几何行拼接未采纳，待局部 OCR 按坐标复核",
                                basis=basis,
                            )
                            revert_raw = pre_stitch_raw if pre_stitch_raw is not None else item.get("value_raw")
                            revert_blocks = pre_stitch_blocks or source_blocks
                            if revert_raw is not None:
                                item["value_raw"] = revert_raw
                                item["value"] = normalize_value("material_name", str(revert_raw))
                            if revert_blocks:
                                item["block_ids"] = [
                                    block.get("block_id") for block in revert_blocks if block.get("block_id")
                                ]
                                item["polygon_raw"] = union_polygon_raw_blocks(revert_blocks)
                            item["stitch_reread_block_ids"] = material_stitch_reread_block_ids(
                                layout,
                                anchor_blocks,
                                source_blocks or pre_stitch_blocks or [],
                                anchor_row_index=anchor_ri,
                                value_row_index=value_ri,
                                find_anchors=_find_anchors,
                            )
                    attach_layout_pairing(item, layout_pairing)
                    candidates.append(item)
                    if hit["key"] == "shelf_life":
                        parsed = parse_shelf_life(item.get("value_raw") or "")
                        tail = parsed.get("storage_tail")
                        if tail:
                            storage_key = parsed.get("storage_key") or "storage_condition"
                            tail_obs = _candidate(
                                storage_key,
                                item.get("value_raw") or "",
                                tail,
                                engine,
                                source_blocks,
                                f"OBSERVATION_{storage_key.upper()}",
                                value_start,
                                value_start + len(item.get("value_raw") or ""),
                                source_blocks,
                                source_map,
                            )
                            if tail_obs:
                                candidates.append(tail_obs)
        if line_had_anchor_hits:
            continue
        text, char_map = _join_line(row_blocks)
        joined = text.strip()
        if not joined:
            continue
        start, end = _raw_span(text, joined)
        if _non_name_line(joined):
            candidates.append(_candidate("material_name", joined, None, engine, line["blocks"], "FIELD_PREFIX_REJECTED", start, end, line["blocks"], char_map))
        elif (_line_center(line) - y1) / height <= 0.28 and _looks_like_title(joined, blocks):
            candidates.append(_candidate("material_name", joined, normalize_value("material_name", joined), engine, line["blocks"], "TITLE_CLUE", start, end, line["blocks"], char_map))
        elif _isolated_word(joined):
            candidates.append(_candidate("material_name", joined, normalize_value("material_name", joined), engine, line["blocks"], "FIELD_ROLE_UNCONFIRMED", start, end, line["blocks"], char_map))
    cleaned = reject_misassigned_field_values([item for item in candidates if item], blocks)
    return _drop_redundant_title_clues(cleaned)


def reject_misassigned_field_values(
    candidates: list[dict],
    blocks: list[dict] | None = None,
    *,
    rules: dict | None = None,
) -> list[dict]:
    from mie.recognition.candidate_gate import apply_candidate_gate

    return apply_candidate_gate(candidates, ocr_blocks=blocks, rules=rules)


def _drop_redundant_title_clues(candidates: list[dict]) -> list[dict]:
    anchored = [
        item
        for item in candidates
        if item.get("key") == "material_name"
        and item.get("value")
        and item.get("role_basis") in _INPUT_BASIS
    ]
    if not anchored:
        return candidates
    used_ids = {block_id for item in anchored for block_id in (item.get("block_ids") or [])}
    used_raw = {fold_width(item.get("value_raw") or "") for item in anchored}
    out = []
    for item in candidates:
        if item.get("key") != "material_name" or item.get("role_basis") != "TITLE_CLUE":
            out.append(item)
            continue
        if set(item.get("block_ids") or []) & used_ids:
            continue
        if fold_width(item.get("value_raw") or "") in used_raw:
            continue
        out.append(item)
    return out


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


def _near_line(current: dict, nxt: dict) -> bool:
    bottom = max(item["_y2"] for item in current["blocks"])
    top = min(item["_y1"] for item in nxt["blocks"])
    height = max(item["_h"] for item in current["blocks"])
    return 0 <= top - bottom <= height * 1.3


def _spatial_associated(current: dict, nxt: dict) -> bool:
    upper = current.get("blocks") if isinstance(current, dict) and "blocks" in current else current
    lower = nxt.get("blocks") if isinstance(nxt, dict) and "blocks" in nxt else nxt
    if not isinstance(upper, list) or not isinstance(lower, list):
        return _associated(current, nxt)
    from mie.recognition.spatial import LabelSpatialLayout

    layout = LabelSpatialLayout.from_blocks(upper + lower)
    return layout.associated(upper, lower)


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


def _blocks_reading_order(blocks: list[dict]) -> list[dict]:
    """多块合成字段值时按版式阅读序排列：同一几何行左→右，跨行上→下。"""
    enriched: list[dict] = []
    for block in blocks or []:
        if block.get("_y1") is not None and block.get("_x1") is not None:
            enriched.append(block)
            continue
        poly = block.get("polygon_raw") or block.get("polygon_roi") or []
        if not poly:
            enriched.append({**block, "_x1": 0.0, "_y1": 0.0, "_x2": 0.0, "_y2": 0.0, "_h": 1.0})
            continue
        xs = [float(point[0]) for point in poly]
        ys = [float(point[1]) for point in poly]
        enriched.append({
            **block,
            "_x1": min(xs),
            "_y1": min(ys),
            "_x2": max(xs),
            "_y2": max(ys),
            "_h": max(1.0, max(ys) - min(ys)),
        })
    if len(enriched) <= 1:
        return enriched
    ys = [item["_y1"] for item in enriched]
    heights = [item["_h"] for item in enriched]
    median_h = sorted(heights)[len(heights) // 2]
    same_row = max(ys) - min(ys) <= max(median_h * 0.75, 8.0)
    if same_row:
        return sorted(enriched, key=lambda item: (item["_x1"], item["_y1"], item.get("block_id", "")))
    return sorted(enriched, key=lambda item: (item["_y1"], item["_x1"], item.get("block_id", "")))


def _join_line(blocks: list[dict]) -> tuple[str, list]:
    text = ""
    char_map: list = []
    previous = None
    for block in _blocks_reading_order(blocks):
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


def find_gapped_phrase(
    text: str,
    phrase: str,
    *,
    prepared: list[tuple[int, str, bool]] | None = None,
) -> list[tuple[int, int]]:
    """在原文坐标里找字段前缀。字与字之间可以有半角、全角或连续空格。"""
    target = []
    for char in phrase or "":
        if _prefix_gap(char):
            continue
        target.extend(unicodedata.normalize("NFKC", char).casefold())
    if not target or not text:
        return []
    pieces = prepared if prepared is not None else prepare_match_text(text)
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


def _find_anchors(text: str, *, prepared: list[tuple[int, str, bool]] | None = None) -> list[dict]:
    occupied = [False] * len(text)
    found = []
    pieces = prepared if prepared is not None else prepare_match_text(text)
    for phrase, key, kind in _phrases_for():
        for start, end in find_gapped_phrase(text, phrase, prepared=pieces):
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
    return prev in PREFIX_BOUNDARY_BEFORE


def _value_after(text: str, start: int, end: int) -> tuple[str, int]:
    cursor = start
    while cursor < end and text[cursor] in " \t":
        cursor += 1
    if cursor < end and text[cursor] in ":：":
        cursor += 1
    while cursor < end and text[cursor] in " \t":
        cursor += 1
    while cursor < end and text[cursor] in "】〕」":
        cursor += 1
    while cursor < end and text[cursor] in " \t":
        cursor += 1
    window = text[cursor:end]
    raw = window.strip(" ；;，,")
    if not raw:
        return "", cursor
    offset = window.find(raw)
    return raw, cursor + (offset if offset >= 0 else 0)


def _emit(hit: dict, raw: str, engine: str, basis: str, blocks: list[dict], char_map: list, value_start: int, anchor_blocks: list[dict] | None = None, header: str = "") -> dict | None:
    key = hit["key"]
    kind = hit["kind"]
    if kind == "observation":
        if key == "shelf_life" and norm_date(raw):
            # 仅「保质期/贮存」表头不能凭日历值升格为有效期；须有失效/到期类锚词语义。
            if mentions_role(header, "expiry_date"):
                dated = norm_date(raw)
                return _candidate(
                    "expiry_date",
                    raw,
                    dated,
                    engine,
                    blocks,
                    basis,
                    value_start,
                    value_start + len(raw),
                    blocks,
                    char_map,
                    anchor_blocks,
                )
            return _candidate(
                key,
                raw,
                None,
                engine,
                blocks,
                "FORMAT_INVALID",
                value_start,
                value_start + len(raw),
                blocks,
                char_map,
                anchor_blocks,
            )
        return _candidate(key, raw, fold_width(raw), engine, blocks, f"OBSERVATION_{key.upper()}", value_start, value_start + len(raw), blocks, char_map, anchor_blocks)
    if key == "expiry_date" and norm_date(raw) is None and _duration_token(raw):
        return _candidate("shelf_life", raw, fold_width(raw), engine, blocks, "OBSERVATION_SHELF_LIFE", value_start, value_start + len(raw), blocks, char_map, anchor_blocks)
    if key == "net_weight":
        value, reason = _classify_weight(raw, header)
        if reason:
            return _candidate(key, raw, None, engine, blocks, reason, value_start, value_start + len(raw), blocks, char_map, anchor_blocks)
        return _candidate(key, raw, value, engine, blocks, basis, value_start, value_start + len(raw), blocks, char_map, anchor_blocks)
    if key == "supplier" and _hint_only(raw):
        return _candidate(key, raw, None, engine, blocks, "FIELD_ROLE_UNCONFIRMED", value_start, value_start + len(raw), blocks, char_map, anchor_blocks)
    span_end = None
    if key == "batch_no":
        from mie.recognition.field_binding import parse_batch_value_region

        parsed, reject, needs_reread = parse_batch_value_region(raw, norm_batch=norm_batch)
        if reject:
            return _candidate(key, raw, None, engine, blocks, reject, value_start, value_start + len(raw), blocks, char_map, anchor_blocks)
        raw = parsed
        basis = "BATCH_NEEDS_REREAD" if needs_reread else basis
        span_end = value_start + len(raw)
    value = normalize_value(key, raw) if raw else None
    if not raw or (key in {"production_date", "expiry_date", "batch_no"} and not value):
        return _candidate(key, raw, None, engine, blocks, "FORMAT_INVALID" if raw else "VALUE_MISSING", value_start, value_start + len(raw or ""), blocks, char_map, anchor_blocks)
    if span_end is None:
        span_end = value_start + len(raw)
    return _candidate(key, raw, value, engine, blocks, basis, value_start, span_end, blocks, char_map, anchor_blocks)


def _classify_weight(raw: str, header: str = "") -> tuple[str | None, str | None]:
    """净重先确认是唯一的质量量，再换算。表头里的单位可以补到纯数字上。"""
    text = fold_width(raw)
    if _has_quantity(text, "volume") or _has_quantity(text, "count"):
        return None, "FORMAT_INVALID"
    direct = _one_mass_reading(text)
    if direct:
        return direct, None
    compact = re.sub(r"\s+", "", text)
    if re.fullmatch(r"\d+(?:\.\d+)?", compact or ""):
        combined = _one_mass_reading(fold_width(header) + " " + text)
        if combined:
            return combined, None
        return None, "UNIT_MISSING"
    if not text.strip():
        return None, "VALUE_MISSING"
    return None, "FORMAT_INVALID"


def _line_center(line: dict) -> float:
    return sum((item["_y1"] + item["_y2"]) / 2 for item in line["blocks"]) / len(line["blocks"])


def _looks_like_title(text: str, blocks: list[dict]) -> bool:
    if _find_anchors(text) or _non_name_line(text):
        return False
    joined = "\n".join(block.get("text") or "" for block in blocks)
    has_context = any(token in joined for token in (active_rules().get("title_context") or []))
    return has_context and len(text) >= 2


def _non_name_line(text: str) -> bool:
    folded = fold_width(text).strip()
    if not folded:
        return False
    if ":" in folded or "：" in folded:
        return True
    compact = re.sub(r"\s+", "", folded)
    return any(compact.startswith(label) for label in (active_rules().get("name_rejects") or []))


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


def union_polygon_raw_blocks(blocks: list[dict]) -> list | None:
    xs: list[float] = []
    ys: list[float] = []
    for block in blocks or []:
        for point in block.get("polygon_raw") or []:
            try:
                xs.append(float(point[0]))
                ys.append(float(point[1]))
            except (TypeError, ValueError, IndexError):
                continue
    if not xs:
        return None
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def material_stitch_reread_needed(blocks: list[dict], candidates: list[dict]) -> list[dict]:
    """品名跨行拼接存疑时，对值格 union 区域做一次局部 OCR。"""
    block_by_id = {block.get("block_id"): block for block in blocks or [] if block.get("block_id")}
    needed: list[dict] = []
    for cand in candidates or []:
        if cand.get("key") != "material_name":
            continue
        if cand.get("layout_pairing_reason") != "STITCH_UNCERTAIN":
            continue
        if not cand.get("value"):
            continue
        ids = list(cand.get("stitch_reread_block_ids") or cand.get("block_ids") or [])
        picks = [block_by_id[bid] for bid in ids if bid in block_by_id]
        polygon = union_polygon_raw_blocks(picks) or cand.get("polygon_raw")
        if not polygon:
            continue
        row = dict(cand)
        row["key"] = "material_name"
        row["polygon_raw"] = polygon
        row["block_ids"] = ids
        row["line_id"] = cand.get("line_id") or 0
        needed.append(row)
    return needed


def batch_reread_needed(blocks: list[dict], candidates: list[dict]) -> list[dict]:
    """返回需要重读的批次行。判定用 OCR 分数，不用规则引擎的固定分。"""
    trusted = [
        c
        for c in candidates
        if c.get("key") == "batch_no"
        and c.get("value")
        and c.get("role_basis")
        in {"ANCHOR_SAME_LINE", "ANCHOR_NEXT_LINE", "UIE_ROLE_CONFIRMED", "PARSEQ_REREAD", "OCR_REGION_REREAD"}
        and float(c.get("ocr_score") or 0) >= 0.75
    ]
    if len({c.get("value") for c in trusted}) == 1:
        weak = [
            c
            for c in candidates
            if c.get("key") == "batch_no"
            and (
                c.get("role_basis") in {"VALUE_MISSING", "FORMAT_INVALID", "BATCH_NEEDS_REREAD"}
                or not c.get("value")
                or float(c.get("ocr_score") or 0) < 0.75
            )
        ]
        role_fix = [
            c
            for c in candidates
            if c.get("key") == "batch_no"
            and c.get("value")
            and c.get("role_basis") in {"FIELD_ROLE_UNCONFIRMED", "UIE_SPAN"}
        ]
        if not weak and not role_fix:
            return []
    batch = [
        c for c in candidates
        if c.get("key") == "batch_no" and c.get("role_basis") not in {"FIELD_PREFIX_REJECTED", "TITLE_CLUE"}
    ]
    batch = [c for c in batch if c.get("value") or c.get("role_basis") in {"VALUE_MISSING", "FORMAT_INVALID"} or not c.get("value")]
    lines = []
    if batch:
        for cand in batch:
            score = float(cand.get("ocr_score") or 0)
            raw = str(cand.get("value") or "")
            missing = not cand.get("value") or cand.get("role_basis") in {"VALUE_MISSING", "FORMAT_INVALID"}
            confused = any(ch in AMBIGUOUS_CHARS for ch in raw) and score < 0.90
            needs = cand.get("role_basis") == "BATCH_NEEDS_REREAD"
            role_gap = cand.get("role_basis") in {"FIELD_ROLE_UNCONFIRMED", "UIE_SPAN"} and bool(cand.get("value"))
            if missing or score < 0.75 or confused or needs or role_gap:
                item = dict(cand)
                item["anchor_only"] = not cand.get("value")
                lines.append(item)
        return lines
    for block in blocks:
        if _batch_anchor_re().search(block.get("text") or ""):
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
    if cand.get("reject_reason"):
        return False
    if cand.get("role_basis") != "UIE_ROLE_CONFIRMED":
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
    ocr_candidates: list[dict] | None = None,
) -> tuple[list[dict], list[dict], list[str], str | None, list[dict]]:
    """留下角色和分数都过关的 UIE 字段。缺口先用同标签的可靠 OCR 补上，其余再补证。"""
    raw_results = list(raw_results or [])
    grouped: dict[str, list[dict]] = {}
    for cand in candidates or []:
        grouped.setdefault(cand.get("key"), []).append(cand)
    ocr_grouped: dict[str, list[dict]] = {}
    for cand in ocr_candidates or []:
        ocr_grouped.setdefault(cand.get("key"), []).append(cand)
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
            _append_distinct_ocr(kept, ocr_grouped.get(key) or [])
            scores.append({"key": key, "probability": _best_probability(good), "status": "CONFLICT", "reason": "FIELD_CONFLICT"})
            sources.append({"key": key, "source": "UIE", "fallback_reason": "FIELD_CONFLICT"})
            continue
        if len(values) == 1:
            kept.extend(good)
            _append_distinct_ocr(kept, ocr_grouped.get(key) or [])
            scores.append({"key": key, "probability": _best_probability(good), "status": "PASS", "reason": None})
            sources.append({"key": key, "source": "UIE", "fallback_reason": None})
            continue
        if key not in wanted:
            sources.append({"key": key, "source": "NONE", "fallback_reason": None})
            continue
        reason = _score_gap_reason(key, raw_results, items, empty, grouped)
        ocr_pool = _reliable_ocr_candidates(ocr_grouped.get(key) or [])
        ocr_values = {item.get("value") for item in ocr_pool}
        if len(ocr_values) > 1:
            kept.extend(ocr_pool)
            scores.append({"key": key, "probability": _best_probability(ocr_pool), "status": "CONFLICT", "reason": "FIELD_CONFLICT"})
            sources.append({"key": key, "source": "OCR", "fallback_reason": "FIELD_CONFLICT"})
            continue
        filled = ocr_pool if len(ocr_values) == 1 else []
        if filled and reason != "FIELD_CONFLICT":
            kept.extend(filled)
            scores.append({"key": key, "probability": _best_probability(items), "status": "OCR", "reason": reason})
            sources.append({"key": key, "source": "OCR", "fallback_reason": None})
            continue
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


def _score_gap_reason(key: str, raw_results: list[dict], parsed: list[dict], empty: bool, grouped: dict | None = None) -> str:
    raw = [item for item in raw_results if item.get("key") == key]
    if raw and all(not isinstance(item.get("probability"), (int, float)) or isinstance(item.get("probability"), bool) for item in raw):
        return "UIE_SCORE_MISSING"
    return _uie_gap_reason(key, raw_results, parsed, empty, grouped or {})


def _aggregate_vlm_reason(reasons: list[str]) -> str:
    unique = list(dict.fromkeys(reasons))
    if unique == ["BELOW_THRESHOLD"]:
        return "UIE_LOW_SCORE"
    if len(unique) == 1:
        return unique[0]
    return "UIE_GAP"


def _uie_gap_reason(key: str, raw_results: list[dict], parsed: list[dict], empty: bool, grouped: dict | None = None) -> str:
    if empty:
        return "UIE_EMPTY"
    raw = [item for item in raw_results if item.get("key") == key]
    if not raw:
        return "UIE_FIELD_MISSING"
    if not parsed:
        texts = {item.get("text") for item in raw}
        moved = [
            item for item in (grouped or {}).get("shelf_life") or []
            if item.get("value_raw") in texts and item.get("role_basis") == "OBSERVATION_SHELF_LIFE"
        ]
        if key == "expiry_date" and moved:
            return "UIE_FIELD_MISSING"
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
    for code in ("UNIT_MISSING", "FORMAT_INVALID", "FIELD_ROLE_UNCONFIRMED", "UIE_SCORE_MISSING"):
        if any(item.get("reject_reason") == code for item in parsed):
            return code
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


_INPUT_BASIS = {
    "ANCHOR_SAME_LINE",
    "ANCHOR_NEXT_LINE",
    "UIE_ROLE_CONFIRMED",
    "PARSEQ_REREAD",
    "OCR_REGION_REREAD",
    "LAYOUT_CONTEXT",
    "PRINTED_ROLE_SUPPLIER",
}


def _role_names(role: dict) -> list[str]:
    names = list(role.get("aliases") or [])
    for item in role.get("ambiguous_aliases") or []:
        text = item.get("text")
        if text and text not in names:
            names.append(text)
    return names


def _compile_phrases(rules: dict) -> list[tuple]:
    rows = []
    field_phrases: set[str] = set()
    for role in rules.get("roles") or []:
        if role.get("kind") != "field":
            continue
        for phrase in _role_names(role):
            field_phrases.add(phrase)
    for role in rules.get("roles") or []:
        for phrase in _role_names(role):
            rows.append((phrase, role["key"], role["kind"]))
    for role in rules.get("segment_roles") or []:
        key = role.get("key")
        kind = role.get("kind") or "exclude"
        for phrase in role.get("aliases") or []:
            if phrase and phrase not in field_phrases:
                rows.append((phrase, key, kind))
    for key, kind, phrases in _SEGMENT_ANCHORS:
        for phrase in phrases:
            if phrase and phrase not in field_phrases:
                if any(phrase == item[0] for item in rows):
                    continue
                rows.append((phrase, key, kind))
    for role in rules.get("printed_roles") or []:
        key = role.get("key")
        kind = role.get("kind") or "observation"
        for phrase in role.get("aliases") or []:
            if phrase and phrase not in field_phrases:
                rows.append((phrase, key, kind))
    rows.sort(key=lambda item: len(item[0]), reverse=True)
    return rows


def _phrases_for(rules: dict | None = None) -> list[tuple]:
    rules = rules or active_rules()
    digest = rules.get("digest")
    if digest and digest == _INSTALLED.get("digest"):
        return _PHRASES
    return _compile_phrases(rules)


def phrase_rows() -> list[tuple]:
    return list(_phrases_for())


def _install(rules: dict) -> None:
    ANCHOR_SPECS[:] = [(role["key"], role["kind"], _role_names(role)) for role in rules["roles"]]
    _PHRASES[:] = _compile_phrases(rules)
    _INSTALLED["digest"] = rules.get("digest")


def _unit_alt(texts: list[str]) -> str:
    parts = []
    for text in sorted(texts, key=len, reverse=True):
        escaped = re.escape(text)
        if re.fullmatch(r"[A-Za-z]", text):
            parts.append(f"(?<![A-Za-z]){escaped}(?![A-Za-z])")
        else:
            parts.append(escaped)
    return "(?:" + "|".join(parts) + ")" if parts else "(?!)"


def _mass_units() -> list[dict]:
    return list(active_rules()["units"]["mass"])


def _mass_pattern():
    units = sorted(_mass_units(), key=lambda item: len(item["text"]), reverse=True)
    body = "|".join(re.escape(item["text"]) for item in units)
    return re.compile(rf"(\d+(?:\.\d+)?)\s*(?:{body})", re.I)


def _has_quantity(text: str, kind: str) -> bool:
    units = active_rules()["units"].get(kind) or []
    if not text or not units:
        return False
    pattern = re.compile(rf"(\d+(?:\.\d+)?)\s*{_unit_alt(list(units))}", re.I)
    return pattern.search(fold_width(text)) is not None


def _single_mass_unit(text: str) -> str | None:
    folded = fold_width(text)
    units = sorted(_mass_units(), key=lambda item: len(item["text"]), reverse=True)
    found = []
    for match in re.finditer(_unit_alt([item["text"] for item in units]), folded, re.I):
        token = match.group(0)
        for item in units:
            if item["text"].lower() == token.lower():
                found.append(item["canonical"])
                break
    if len(set(found)) == 1:
        return found[0]
    return None


def _one_mass_reading(text: str) -> str | None:
    folded = fold_width(text)
    if not folded or _has_quantity(folded, "volume") or _has_quantity(folded, "count"):
        return None
    masses = list(_mass_pattern().finditer(folded))
    numbers = re.findall(r"\d+(?:\.\d+)?", folded)
    if len(masses) == 1 and len(numbers) == 1:
        return norm_weight(masses[0].group(0))
    if not masses and len(numbers) == 1:
        unit = _single_mass_unit(folded)
        if unit:
            return norm_weight(numbers[0] + unit)
    return None


def _lone_mass_unit(raw: str) -> str | None:
    text = re.sub(r"[\s:：()（）]", "", fold_width(raw))
    if not text:
        return None
    for item in _mass_units():
        if text.lower() == item["text"].lower():
            return item["canonical"]
    return None


def _hint_only(raw: str) -> bool:
    text = fold_width(raw)
    return bool(text) and text in set(active_rules().get("organization_hints") or [])


def _policy(rules: dict | None = None) -> dict:
    return (rules or active_rules()).get("date_policy") or {}


_CN_NUMERAL = {
    "零": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}


def _cn_numeral_to_int(token: str) -> int | None:
    text = re.sub(r"\s+", "", fold_width(token or ""))
    if not text:
        return None
    if text.isdigit():
        return int(text)
    if text == "十":
        return 10
    if text.startswith("十") and len(text) == 2 and text[1] in _CN_NUMERAL:
        return 10 + _CN_NUMERAL[text[1]]
    if "十" in text:
        left, _, right = text.partition("十")
        tens = _CN_NUMERAL.get(left, 1 if not left else None)
        ones = _CN_NUMERAL.get(right, 0 if not right else None)
        if tens is None or ones is None:
            return None
        return tens * 10 + ones
    if len(text) == 1 and text in _CN_NUMERAL:
        return _CN_NUMERAL[text]
    return None


def _duration_match(compact: str, policy: dict):
    units = sorted(policy.get("duration_units") or [], key=lambda item: len(item["text"]), reverse=True)
    for item in units:
        token = item["text"]
        if token.isascii():
            match = re.search(rf"(?i)(\d+)\s*{re.escape(token)}", compact)
        else:
            match = re.search(rf"(\d+){re.escape(token)}", compact)
        if match:
            return int(match.group(1)), item["unit"], match.group(0)
    for item in units:
        if item["text"].isascii():
            continue
        match = re.search(rf"([零一二三四五六七八九十两]+){re.escape(item['text'])}", compact)
        if not match:
            continue
        count = _cn_numeral_to_int(match.group(1))
        if count is not None:
            return count, item["unit"], match.group(0)
    return None


def _duration_token(raw: str) -> bool:
    compact = re.sub(r"\s+", "", fold_width(raw))
    return _duration_match(compact, _policy()) is not None


def _storage_tail_matches(leftover: str, rules: dict | None = None) -> bool:
    if not leftover:
        return True
    rules = rules or active_rules()
    patterns = ((rules.get("value_decomposition") or {}).get("duration") or {}).get("storage_patterns") or []
    if not patterns:
        return False
    folded = fold_width(leftover)
    compact = re.sub(r"\s+", "", folded)
    if _duration_match(compact, _policy(rules)):
        return False
    for pattern in patterns:
        try:
            if re.search(pattern, folded, re.I) or re.search(pattern, compact, re.I):
                return True
        except re.error:
            continue
    return False


def _compound_header_end(text: str, hit: dict, rules: dict | None = None) -> int:
    """复合表头（如保质期和贮存条件）时，把锚点边界延伸到整段表头之后。"""
    rules = rules or active_rules()
    end = hit["end"]
    for item in rules.get("header_composition") or []:
        if item.get("primary_key") != hit["key"]:
            continue
        tail = text[end : min(len(text), end + 96)]
        connectors = item.get("connectors") or []
        hints = item.get("secondary_hints") or []
        best = 0
        for conn in connectors:
            idx = tail.find(conn)
            if idx < 0:
                continue
            after = tail[idx + len(conn) :]
            for hint in sorted(hints, key=len, reverse=True):
                hidx = after.find(hint)
                if hidx < 0 and hint.isascii():
                    hidx = after.lower().find(hint.lower())
                if hidx < 0:
                    continue
                local = idx + len(conn) + hidx + len(hint)
                while local < len(tail) and tail[local] not in ":：":
                    ch = tail[local]
                    if ch in " \t":
                        local += 1
                        continue
                    if ch.isdigit():
                        break
                    local += 1
                best = max(best, local)
        if best > 0:
            end = hit["start"] + best
    return end


def parse_shelf_life(raw: str, rules: dict | None = None) -> dict:
    """把保质期原文收成整数天、月或年。时长与贮存条件连体时抽时长，残余作贮存线索。"""
    rules = rules or active_rules()
    policy = _policy(rules)
    text = fold_width(raw)
    compact = re.sub(r"\s+", "", text)
    if not compact:
        return {"status": "rejected", "reason": "AMBIGUOUS_DURATION", "raw": text}
    if norm_date(text) or norm_date(compact):
        return {"status": "rejected", "reason": "CALENDAR_NOT_DURATION", "raw": text}
    found = _duration_match(compact, policy)
    for token in sorted(policy.get("other_starts") or [], key=len, reverse=True):
        if token and token in compact:
            return {
                "status": "rejected",
                "reason": "START_UNCONFIRMED",
                "raw": text,
                "count": found[0] if found else None,
                "unit": found[1] if found else None,
            }
    if re.search(r"约|左右|以上|以下|~|～|至", compact):
        return {"status": "rejected", "reason": "AMBIGUOUS_DURATION", "raw": text}
    if not found:
        return {"status": "rejected", "reason": "AMBIGUOUS_DURATION", "raw": text}
    count, unit, token = found
    leftover = re.sub(r"[：:，,。；;（）()]", "", compact.replace(token, "", 1))
    if leftover and not _storage_tail_matches(leftover, rules):
        return {"status": "rejected", "reason": "AMBIGUOUS_DURATION", "raw": text}
    result = {"status": "ok", "count": count, "unit": unit, "raw": text, "duration_raw": token}
    if leftover:
        tail_key = ((rules.get("value_decomposition") or {}).get("duration") or {}).get("tail_observation_key") or "storage_condition"
        result["storage_tail"] = leftover
        result["storage_key"] = tail_key
    return result


def _shift_months(year: int, month: int, day: int, months: int) -> date:
    index = year * 12 + (month - 1) + months
    year, month_index = divmod(index, 12)
    month = month_index + 1
    last = calendar.monthrange(year, month)[1]
    return date(year, month, min(day, last))


def add_period(iso_date: str, count: int, unit: str, policy: dict) -> str | None:
    """按配置的端点口径做日历加法。目标月没有同一日时取月末。"""
    parsed = norm_date(iso_date)
    if not parsed or not isinstance(count, int) or count < 0:
        return None
    year, month, day = (int(part) for part in parsed.split("-"))
    if unit == "day":
        base = date(year, month, day) + timedelta(days=count)
    elif unit == "month":
        base = _shift_months(year, month, day, count)
    elif unit == "year":
        base = _shift_months(year, month, day, count * 12)
    else:
        return None
    if policy.get("subtract_day"):
        base -= timedelta(days=1)
    return base.isoformat()


def _confirm_span_role(
    key: str,
    content: str,
    start: int,
    end: int,
    *,
    anchors: list[dict] | None = None,
) -> str:
    """值必须落在同字段锚词后面，并且没有跨进下一个字段。"""
    anchors = anchors if anchors is not None else _find_anchors(content)
    line_start = content.rfind("\n", 0, start) + 1
    same = [item for item in anchors if line_start <= item["start"] and item["end"] <= start]
    owner = max(same, key=lambda item: item["start"]) if same else None
    if owner is None and line_start:
        prev_end = line_start - 1
        prev_start = content.rfind("\n", 0, prev_end) + 1 if prev_end > 0 else 0
        previous = [item for item in anchors if prev_start <= item["start"] < line_start]
        if previous and not any(line_start <= item["start"] < start for item in anchors):
            owner = max(previous, key=lambda item: item["start"])
    if owner is None or any(start < item["start"] < end for item in anchors):
        return "UIE_SPAN"
    if owner["key"] == key and owner["kind"] == "field":
        return "UIE_ROLE_CONFIRMED"
    return "UIE_SPAN"


def _header_before(content: str, start: int) -> str:
    line_start = content.rfind("\n", 0, start) + 1
    prefix = content[line_start:start]
    if _find_anchors(prefix) or _single_mass_unit(prefix):
        return prefix
    if not line_start:
        return prefix
    prev_end = line_start - 1
    prev_start = content.rfind("\n", 0, prev_end) + 1 if prev_end > 0 else 0
    return content[prev_start:prev_end]


def _batch_anchor_re():
    role = next(item for item in active_rules()["roles"] if item["key"] == "batch_no")
    parts = [re.escape(alias) for alias in role["aliases"] if alias]
    return re.compile("(?:" + "|".join(parts) + ")", re.I)


def mentions_role(text: str, key: str) -> bool:
    folded = fold_width(text).casefold()
    role = next((item for item in active_rules()["roles"] if item["key"] == key), None)
    if not role:
        return False
    return any(name and name.casefold() in folded for name in _role_names(role))


def select_uie_prompts(
    blocks: list[dict],
    *,
    content: str | None = None,
    content_prepared: list[tuple[int, str, bool]] | None = None,
) -> list[dict]:
    """每个字段只带一个提示词。只命中一个别名时用那个别名，多个或没有时回到标准词。"""
    if content is None:
        content, _char_map = serialize_ocr(blocks)
    prepared = content_prepared if content_prepared is not None else prepare_match_text(content)
    by_key = {role["key"]: role for role in active_rules()["roles"]}
    prompts = []
    for key in FIELD_KEYS:
        role = by_key[key]
        hits = [alias for alias in _role_names(role) if find_gapped_phrase(content, alias, prepared=prepared)]
        distinct = list(dict.fromkeys(hits))
        text = distinct[0] if len(distinct) == 1 else role["prompt"]
        prompts.append({"key": key, "text": text})
    return prompts


def promote_material_title_candidates(found: list[dict], label_bounds) -> list[dict]:
    """无前缀品名：唯一标题线索具版面上下文时提升为 LAYOUT_CONTEXT。"""
    titles = [
        item
        for item in found
        if item.get("key") == "material_name"
        and item.get("role_basis") == "TITLE_CLUE"
        and item.get("value")
    ]
    if len(titles) != 1:
        return found
    anchored = [
        item
        for item in found
        if item.get("key") == "material_name"
        and item.get("role_basis") in {"ANCHOR_SAME_LINE", "ANCHOR_NEXT_LINE", "UIE_ROLE_CONFIRMED"}
        and item.get("value")
    ]
    if anchored:
        return found
    title = titles[0]
    competitors = [
        item
        for item in found
        if item.get("key") == "material_name"
        and item.get("role_basis") in {"FIELD_ROLE_UNCONFIRMED", "TITLE_CLUE"}
        and item is not title
        and item.get("value")
    ]
    if competitors:
        return found
    out = []
    for item in found:
        if item is title:
            row = dict(item)
            row["role_basis"] = "LAYOUT_CONTEXT"
            out.append(row)
        else:
            out.append(item)
    return out


def _reliable_ocr_candidates(items: list[dict]) -> list[dict]:
    usable = []
    for item in items:
        if item.get("role_basis") not in {"ANCHOR_SAME_LINE", "ANCHOR_NEXT_LINE", "LAYOUT_CONTEXT"} or not item.get("value"):
            continue
        try:
            if float(item.get("ocr_score") or 0) < 0.75:
                continue
        except (TypeError, ValueError):
            continue
        usable.append(item)
    return usable


def _single_reliable_ocr(items: list[dict]) -> list[dict]:
    usable = _reliable_ocr_candidates(items)
    if len({item.get("value") for item in usable}) != 1:
        return []
    return usable


def _append_distinct_ocr(kept: list[dict], ocr_items: list[dict]) -> None:
    seen = {(item.get("key"), item.get("value"), item.get("value_raw"), item.get("role_basis")) for item in kept}
    for item in _reliable_ocr_candidates(ocr_items):
        mark = (item.get("key"), item.get("value"), item.get("value_raw"), item.get("role_basis"))
        if mark in seen:
            continue
        kept.append(dict(item))
        seen.add(mark)


def _observations_from_found(found: list[dict]) -> list[dict]:
    return [
        dict(item)
        for item in found
        if str(item.get("role_basis") or "").startswith("OBSERVATION") and item.get("value_raw")
    ]


def _reliable_from_found(found: list[dict], *, label_bounds=None) -> list[dict]:
    if label_bounds is not None:
        found = promote_material_title_candidates(found, label_bounds)
    grouped: dict[str, list[dict]] = {}
    for cand in found:
        grouped.setdefault(cand.get("key"), []).append(cand)
    kept = []
    for key in FIELD_KEYS:
        for item in _single_reliable_ocr(grouped.get(key) or []):
            copied = dict(item)
            copied["source_kind"] = "OCR_RULE"
            kept.append(copied)
    return kept


def reliable_rule_candidates(
    blocks: list[dict],
    label_bounds,
    engine: str = "PaddleOCR",
    *,
    found: list[dict] | None = None,
) -> list[dict]:
    parsed = found
    if parsed is None:
        parsed = extract_fields(blocks, engine=engine, label_bounds=label_bounds or (0, 0, 1, 1))
    return _reliable_from_found(parsed)


def observation_candidates(
    blocks: list[dict],
    label_bounds,
    engine: str = "PaddleOCR",
    *,
    found: list[dict] | None = None,
) -> list[dict]:
    parsed = found
    if parsed is None:
        parsed = extract_fields(blocks, engine=engine, label_bounds=label_bounds or (0, 0, 1, 1))
    return _observations_from_found(parsed)


def _is_shelf(cand: dict) -> bool:
    return cand.get("key") == "shelf_life" and bool(cand.get("value_raw") or cand.get("value"))


def _usable_value(cand: dict, key: str) -> bool:
    return cand.get("key") == key and bool(cand.get("value")) and cand.get("role_basis") in _INPUT_BASIS


def _mark_source(sources: list[dict], scores: list[dict], key: str, source: str, status: str, reason, fallback) -> None:
    for item in sources:
        if item.get("key") == key:
            item["source"] = source
            item["fallback_reason"] = fallback
    for item in scores:
        if item.get("key") == key:
            item["status"] = status
            item["reason"] = reason
            return
    scores.append({"key": key, "probability": None, "status": status, "reason": reason})


def _gap_reason(sources: list[dict], gaps: list[str]) -> str | None:
    by_key = {item.get("key"): item for item in sources}
    reasons = [(by_key.get(key) or {}).get("fallback_reason") for key in gaps]
    reasons = [item for item in reasons if item]
    if not gaps:
        return None
    return _aggregate_vlm_reason(reasons) if reasons else "UIE_GAP"


def _ready_shelf(candidates: list[dict]) -> bool:
    return any(_is_shelf(item) and parse_shelf_life(item.get("value_raw") or "").get("status") == "ok" for item in candidates)


def _append_projection(kept, added, status, sources, scores, gaps):
    if not added:
        return gaps
    kept.append(added)
    if status == "adopted":
        gaps = [key for key in gaps if key != "expiry_date"]
        _mark_source(sources, scores, "expiry_date", "COMPUTED", "PASS", None, None)
    elif status == "printed_mismatch":
        gaps = [gap for gap in gaps if gap != "expiry_date"]
        _mark_source(
            sources,
            scores,
            "expiry_date",
            "OCR",
            "REVIEW",
            "EXPIRY_DATE_CONFLICT",
            "EXPIRY_DATE_CONFLICT",
        )
    elif status == "conflict":
        if "expiry_date" not in gaps:
            gaps.append("expiry_date")
        _mark_source(sources, scores, "expiry_date", "NONE", "FAIL", "EXPIRY_DATE_CONFLICT", "EXPIRY_DATE_CONFLICT")
    return gaps


def _enrich_uie_with_layout_stitch(uie_candidates: list[dict], rule_found: list[dict]) -> list[dict]:
    """UIE 单块跨度不足以覆盖续行时，用规则几何拼接扩展 value_raw 与块证据。"""
    best: dict[str, dict] = {}
    for item in rule_found or []:
        key = item.get("key")
        if key not in FIELD_KEYS or not item.get("value"):
            continue
        if item.get("role_basis") not in _INPUT_BASIS:
            continue
        if item.get("layout_pairing_reason") == "STITCH_UNCERTAIN":
            continue
        prev = best.get(key)
        if not prev or len(str(item.get("value_raw") or "")) > len(str(prev.get("value_raw") or "")):
            best[key] = item
    enriched = []
    for cand in uie_candidates or []:
        row = dict(cand)
        rule = best.get(row.get("key"))
        if rule and row.get("role_basis") == "UIE_ROLE_CONFIRMED":
            uie_raw = str(row.get("value_raw") or "")
            rule_raw = str(rule.get("value_raw") or "")
            compact_rule = rule_raw.replace(" ", "")
            compact_uie = uie_raw.replace(" ", "")
            rule_ids = {bid for bid in (rule.get("block_ids") or []) if isinstance(bid, str)}
            uie_ids = {bid for bid in (row.get("block_ids") or []) if isinstance(bid, str)}
            stitch = (
                rule_raw
                and compact_uie
                and compact_uie in compact_rule
                and len(rule_raw) > len(uie_raw)
            )
            if row.get("key") == "material_name" and uie_ids and rule_ids and uie_ids <= rule_ids and rule_raw != uie_raw:
                stitch = True
            if stitch:
                row["value_raw"] = rule_raw
                row["value"] = normalize_value(row["key"], rule_raw)
                row["block_ids"] = list(rule.get("block_ids") or row.get("block_ids") or [])
                row["polygon_raw"] = rule.get("polygon_raw") or row.get("polygon_raw")
                row["spans"] = list(rule.get("spans") or row.get("spans") or [])
        enriched.append(row)
    return enriched


def finish_field_route(
    uie_candidates,
    raw_results,
    targets,
    blocks,
    label_bounds,
    *,
    rule_found: list[dict] | None = None,
):
    """UIE 候选、可靠 OCR 和保质期换算合成这一轮字段。"""
    bounds = label_bounds or (0, 0, 1, 1)
    found = rule_found if rule_found is not None else extract_fields(blocks, engine="PaddleOCR", label_bounds=bounds)
    found = promote_material_title_candidates(found, bounds)
    observed = _observations_from_found(found)
    uie_candidates = _enrich_uie_with_layout_stitch(uie_candidates, found)
    kept, sources, gaps, _reason, scores = plan_uie_followup(
        uie_candidates,
        raw_results,
        targets,
        _reliable_from_found(found, label_bounds=bounds),
    )
    added, status = project_expiry(list(kept) + observed)
    gaps = _append_projection(kept, added, status, sources, scores, gaps)
    internal = ["shelf_life"] if "expiry_date" in gaps and not _ready_shelf(list(kept) + observed) else []
    seen = {(item.get("key"), item.get("value_raw"), item.get("role_basis")) for item in kept}
    for item in observed:
        mark = (item.get("key"), item.get("value_raw"), item.get("role_basis"))
        if mark not in seen:
            kept.append(item)
    return kept, sources, gaps, _gap_reason(sources, gaps), scores, internal


def finish_vlm_entry(targets, blocks, label_bounds, *, rule_found: list[dict] | None = None):
    """未进 UIE 时，先收可靠 OCR，再决定这一次补证还缺什么。"""
    bounds = label_bounds or (0, 0, 1, 1)
    found = rule_found if rule_found is not None else extract_fields(blocks, engine="PaddleOCR", label_bounds=bounds)
    found = promote_material_title_candidates(found, bounds)
    observed = _observations_from_found(found)
    kept = _reliable_from_found(found, label_bounds=bounds)
    have = {item["key"] for item in kept if item.get("value")}
    gaps = [key for key in targets if key not in have]
    sources = []
    for key in FIELD_KEYS:
        if key in have:
            sources.append({"key": key, "source": "OCR", "fallback_reason": None})
        else:
            sources.append({"key": key, "source": "NONE", "fallback_reason": "GATE_FAILED" if key in gaps else None})
    added, status = project_expiry(list(kept) + observed)
    gaps = _append_projection(kept, added, status, sources, [], gaps)
    internal = ["shelf_life"] if "expiry_date" in gaps and not _ready_shelf(list(kept) + observed) else []
    for item in observed:
        mark = (item.get("key"), item.get("value_raw"), item.get("role_basis"))
        if mark not in {(row.get("key"), row.get("value_raw"), row.get("role_basis")) for row in kept}:
            kept.append(item)
    return kept, gaps, internal, sources


from mie.recognition.expiry_adjudicator import project_expiry, rebuild_expiry  # noqa: E402


def _install_current() -> None:
    from mie.semantics import current, subscribe

    subscribe(_install)
    _install(current())


_install_current()
