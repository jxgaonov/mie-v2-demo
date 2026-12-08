"""字段值在 OCR 块上的定位，供 VLM 验收与规则抽取共用。"""

from __future__ import annotations

import re


def locate_field_value(
    blocks: list,
    key: str,
    value: str,
    *,
    quad=None,
    block_ids: list[str] | None = None,
    contains_value,
    boxes_overlap,
) -> tuple[str, list, str | None]:
    """在标签 OCR 块上定位字段值。返回 (support, blocks, diagnostic)。"""
    by_id = {block.get("block_id"): block for block in blocks if block.get("block_id")}
    listed = [item for item in (block_ids or []) if isinstance(item, str)]
    if listed:
        missing = [item for item in listed if item not in by_id]
        chosen = [by_id[item] for item in listed if item in by_id]
        joined = "".join(block.get("text") or "" for block in chosen)
        if missing or not chosen or not contains_value(key, joined, value):
            diag = "VLM_BLOCK_ID_INVALID" if missing or not chosen else "VLM_BLOCK_ID_VALUE_MISMATCH"
            fallback, fb_blocks = _locate_by_quad(blocks, quad, key, value, contains_value, boxes_overlap)
            if fallback == "value":
                return fallback, fb_blocks, diag
            return "invalid_ids", chosen, diag
        return "value", chosen, None
    if quad is None:
        return "absent", [], None
    support, located = _locate_by_quad(blocks, quad, key, value, contains_value, boxes_overlap)
    return support, located, None


def _locate_by_quad(blocks, quad, key, value, contains_value, boxes_overlap) -> tuple[str, list]:
    overlapping = [block for block in blocks if block.get("polygon_roi") and boxes_overlap(quad, block.get("polygon_roi"))]
    holders = [block for block in blocks if contains_value(key, block.get("text") or "", value)]
    overlapped_holders = [block for block in holders if block in overlapping]
    if overlapped_holders:
        if _unique_value_match(holders, key, value, contains_value):
            return "value", overlapped_holders
        return "elsewhere", overlapped_holders
    if overlapping and contains_value(key, "".join(block.get("text") or "" for block in overlapping), value):
        return "value", overlapping
    if holders:
        if quad is not None:
            return "elsewhere", holders
        if len(holders) == 1 or _unique_value_match(holders, key, value, contains_value):
            return "value", holders[:1] if len(holders) > 1 else holders
        return "elsewhere", holders
    return "absent", []


def _unique_value_match(holders: list, key: str, value: str, contains_value) -> bool:
    if len(holders) <= 1:
        return True
    matched = [block for block in holders if contains_value(key, block.get("text") or "", value)]
    return len(matched) == 1


def parse_batch_value_region(raw: str, *, norm_batch) -> tuple[str, str | None, bool]:
    """解析批号值区全文。返回 (value_raw, reject_reason, needs_reread)。"""
    from mie.recognition import fold_width

    text = fold_width(raw).strip(" ：:;，,")
    if not text:
        return "", "VALUE_MISSING", False
    compact = text.replace(" ", "")
    if compact and norm_batch(compact) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/\-]*", compact):
        needs = " " in text and len(text.split()) > 1
        return text if needs else compact, None, needs
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/\-]*(?:\s+[A-Za-z0-9][A-Za-z0-9._/\-]*)+", text):
        return text, None, True
    token = re.search(r"[A-Za-z0-9][A-Za-z0-9._/\-]*", text)
    if token and token.group(0):
        truncated = token.end() < len(text.strip())
        return token.group(0), None, truncated or " " in text
    return text, "FORMAT_INVALID", False