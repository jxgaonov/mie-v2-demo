"""字段值在 OCR 块上的定位与角色绑定，供规则抽取、UIE 与 VLM 验收共用。"""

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


def bind_field_role(
    blocks: list[dict],
    key: str,
    value: str,
    value_blocks: list[dict],
    *,
    layout_value: str | None,
    local_role,
    group_lines,
    line_text,
    associated,
    nearest_anchor,
    value_spans,
    fold_width,
) -> tuple[str | None, str | None, dict | None]:
    """按 OCR 阅读序行、几何行和锚词邻居确认字段角色。"""
    from mie.recognition import fold_width as _fold

    prepared = []
    for block in blocks:
        item = dict(block)
        if not item.get("polygon_raw"):
            item["polygon_raw"] = item.get("polygon_roi") or []
        prepared.append(item)
    geom = _with_geom(prepared)
    by_id = {item.get("block_id"): item for item in geom if item.get("block_id")}
    value_ids = {block.get("block_id") for block in value_blocks if block.get("block_id")}
    row_ids = {by_id[bid].get("line_id") for bid in value_ids if bid in by_id}
    row_ids.discard(None)
    for line_id in sorted(row_ids, key=lambda item: (0, item) if isinstance(item, int) else (1, str(item))):
        peers = [item for item in geom if item.get("line_id") == line_id]
        if not peers:
            continue
        peers.sort(key=lambda item: item["_x1"])
        text = line_text(peers)
        role = local_role(key, text, value, layout_value=layout_value)
        if role:
            return role, None, {"near": peers, "line": peers, "text": text}

    lines = group_lines(geom)
    value_ids = {block.get("block_id") for block in value_blocks if block.get("block_id")}
    matches = []
    for index, line in enumerate(lines):
        owned = [block for block in line["blocks"] if block.get("block_id") in value_ids]
        if not owned:
            continue
        peers = list(line["blocks"])
        peers.sort(key=lambda block: block["_x1"])
        text = line_text(peers)
        role = local_role(key, text, value, layout_value=layout_value)
        if role:
            return role, None, {"near": peers, "line": peers, "text": text}
        left = min(block["_x1"] for block in owned)
        height = max(block["_h"] for block in line["blocks"])
        limit = max(height * 2.5, 12.0)
        near = []
        for block in line["blocks"]:
            if block.get("block_id") in value_ids:
                near.append(block)
            elif block["_x2"] <= left + 2 and left - block["_x2"] <= limit:
                near.append(block)
        near.sort(key=lambda block: block["_x1"])
        current = line_text(near)
        merged = current
        if index and associated(lines[index - 1], line):
            merged = f"{line_text(lines[index - 1]['blocks'])}\n{current}"
        role = local_role(key, merged, value, layout_value=layout_value)
        matches.append({"role": role, "near": near, "line": line["blocks"], "text": merged})
    good = [item for item in matches if item["role"]]
    if len(good) > 1:
        return None, "VLM_ROLE_UNCONFIRMED", good[0]
    if len(good) == 1:
        return good[0]["role"], None, good[0]
    sample = matches[0] if matches else None
    if sample is None:
        return None, "VLM_LINE_BIND_FAILED", None
    full = line_text(sample["line"])
    if local_role(key, full, value, layout_value=layout_value):
        return None, "VLM_LINE_BIND_FAILED", sample
    folded = fold_width(full)
    spans = value_spans(key, folded, value)
    anchor = None
    if spans:
        same, previous = nearest_anchor(folded, spans[0][0])
        anchor = same or previous
    if anchor and anchor[0] != key:
        return None, "VLM_ROLE_MISMATCH", sample
    if anchor and anchor[0] == key:
        return None, "VLM_LINE_BIND_FAILED", sample
    if key == "material_name" and layout_value and _fold(layout_value) == _fold(value):
        return None, "VLM_ROLE_UNCONFIRMED", sample
    return None, "VLM_PREFIX_UNRECOGNIZED", sample


def _with_geom(blocks: list[dict]) -> list[dict]:
    out = []
    for block in blocks:
        if not (block.get("text") or "").strip():
            continue
        poly = block.get("polygon_raw") or block.get("polygon_roi") or [[0, 0]]
        xs = [point[0] for point in poly]
        ys = [point[1] for point in poly]
        out.append({
            **block,
            "_x1": min(xs),
            "_y1": min(ys),
            "_x2": max(xs),
            "_y2": max(ys),
            "_h": max(1.0, max(ys) - min(ys)),
        })
    return out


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