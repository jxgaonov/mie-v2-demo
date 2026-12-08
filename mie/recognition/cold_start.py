"""未见版式 / 未走 UIE 时的宽进候选与暂采纳标记。值须能在 OCR 全文核对，不等同于与标签完全一致。"""

from __future__ import annotations

from mie.recognition import (
    FIELD_KEYS,
    extract_fields,
    fold_width,
    mentions_role,
    norm_batch,
    norm_date,
    norm_name,
    norm_weight,
    normalize_value,
)

PROVISIONAL_ROLE = "COLD_START_PROVISIONAL"
TRUST_PROVISIONAL = "PROVISIONAL"

_ROLE_OK = {"ANCHOR_SAME_LINE", "ANCHOR_NEXT_LINE", "LAYOUT_CONTEXT", "UIE_ROLE_CONFIRMED", "PARSEQ_REREAD", "OCR_REGION_REREAD"}
_ROLE_SOFT = {"TITLE_CLUE", "FIELD_ROLE_UNCONFIRMED", "VLM"}


def route_is_cold_start(route: dict | None) -> bool:
    """准入未进 UIE（典型：版式未命中），整条 OCR+VLM 支路需人工复核。"""
    if not route:
        return False
    entry = route.get("entry") or route.get("executed_channel")
    if entry == "UIE":
        return False
    if entry in {"VLM", "UIE_FAILED"}:
        return True
    if route.get("requested_channel") == "UIE" and route.get("executed_channel") not in {None, "UIE"}:
        return True
    return route.get("requested_channel") == "VLM"


def candidate_is_provisional(cand: dict) -> bool:
    if (cand.get("trust_tier") or "") == TRUST_PROVISIONAL:
        return True
    return cand.get("role_basis") == PROVISIONAL_ROLE


def tag_provisional(cand: dict, *, reason: str | None = None) -> dict:
    row = dict(cand)
    row["trust_tier"] = TRUST_PROVISIONAL
    row["role_basis"] = PROVISIONAL_ROLE
    row["requires_human_review"] = True
    if reason:
        row["provisional_reason"] = reason
    return row


def _corpus(blocks: list[dict]) -> str:
    return fold_width("\n".join(block.get("text") or "" for block in blocks))


def _value_in_corpus(key: str, value: str, corpus: str) -> bool:
    from mie.adapters.vlm_accept import _contains_value

    target = fold_width(value)
    if not target:
        return False
    if target in corpus:
        return True
    return _contains_value(key, corpus, value)


def _format_ok(key: str, value: str) -> bool:
    if key == "batch_no":
        return bool(norm_batch(value))
    if key in {"production_date", "expiry_date"}:
        return norm_date(value) is not None
    if key == "net_weight":
        return norm_weight(value) is not None
    if key in {"material_name", "supplier"}:
        return bool(norm_name(value))
    return bool(fold_width(value).strip())


def supplement_provisional_ocr(
    candidates: list[dict],
    blocks: list[dict],
    bounds,
    wanted_keys: list[str],
) -> list[dict]:
    """在冷启动定稿前，从规则抽取里宽进补齐仍缺项的字段（须格式合法且出现在 OCR 全文）。"""
    if not wanted_keys or not blocks:
        return []
    held = {
        item["key"]
        for item in candidates
        if item.get("key") in wanted_keys and item.get("value") and not candidate_is_provisional(item)
    }
    provisional_held = {
        item["key"]
        for item in candidates
        if item.get("key") in wanted_keys and item.get("value") and candidate_is_provisional(item)
    }
    gaps = [key for key in wanted_keys if key not in held and key not in provisional_held]
    if not gaps:
        return []
    corpus = _corpus(blocks)
    x1, y1, x2, y2 = bounds or (0, 0, 1, 1)
    found = extract_fields(blocks, engine="PaddleOCR", label_bounds=(x1, y1, x2, y2))
    by_id = {block.get("block_id"): block for block in blocks if block.get("block_id")}
    added: list[dict] = []
    seen: set[tuple] = set()
    for cand in found:
        key = cand.get("key")
        if key not in gaps or not cand.get("value"):
            continue
        raw = str(cand.get("value_raw") or cand.get("value") or "").strip()
        if not raw or not _format_ok(key, raw):
            continue
        if not _value_in_corpus(key, raw, corpus):
            continue
        basis = cand.get("role_basis") or ""
        if basis in _ROLE_OK:
            pass
        elif basis in _ROLE_SOFT:
            if basis != "TITLE_CLUE" and not mentions_role(corpus, key):
                continue
        else:
            continue
        norm = normalize_value(key, raw)
        mark = (key, norm)
        if mark in seen:
            continue
        scores = [float((by_id.get(bid) or {}).get("confidence") or 0) for bid in cand.get("block_ids") or []]
        if scores and min(scores) < 0.45:
            continue
        row = tag_provisional(
            {
                **cand,
                "key": key,
                "value_raw": raw,
                "value": norm,
                "engine": "PaddleOCR",
                "engine_score": min(scores) if scores else 0.75,
                "ocr_score": min(scores) if scores else 0.75,
                "source_kind": "OCR_COLD_START",
            },
            reason="OCR_RULE_RELAXED",
        )
        seen.add(mark)
        added.append(row)
    return added