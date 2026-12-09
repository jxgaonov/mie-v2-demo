from __future__ import annotations

from mie.evidence.comparison import comparison_key
from mie.recognition.cold_start import candidate_is_provisional

ENGINE_FLOOR = {
    "PaddleOCR": 0.75,
    "Paddle-UIE": 0.75,
    "rule-kie": 0.75,
    "PARSeq": 0.65,
    "Qwen2.5-VL": None,
}

# 标题线索、角色未确认和字段前缀残片没有语义资格，不能和明确锚词争用同一个字段。
_INELIGIBLE_ROLE = {
    "FIELD_ROLE_UNCONFIRMED": "FIELD_ROLE_UNCONFIRMED",
    "TITLE_CLUE": "TITLE_CLUE",
    "TITLE_REGION": "TITLE_CLUE",
    "FIELD_PREFIX_REJECTED": "FIELD_PREFIX_REJECTED",
    "VALUE_MISSING": "VALUE_MISSING",
    "FORMAT_INVALID": "FORMAT_INVALID",
    "UNIT_MISSING": "UNIT_MISSING",
    "DATE_POLICY_UNCONFIRMED": "DATE_POLICY_UNCONFIRMED",
    "START_UNCONFIRMED": "START_UNCONFIRMED",
    "PRODUCTION_DATE_CONFLICT": "PRODUCTION_DATE_CONFLICT",
    "AMBIGUOUS_DURATION": "AMBIGUOUS_DURATION",
    "DIAGNOSTIC_BACKGROUND": "DIAGNOSTIC_BACKGROUND",
    "VLM_UNVERIFIED": "VLM_UNVERIFIED",
}
_COMPUTED_EXPIRY_BASIS = frozenset({
    "EXPIRY_COMPUTED",
    "DATE_POLICY_UNCONFIRMED",
    "START_UNCONFIRMED",
    "PRODUCTION_DATE_CONFLICT",
})


def _is_computed_expiry(cand: dict) -> bool:
    if cand.get("key") != "expiry_date":
        return False
    if cand.get("source_kind") == "COMPUTED":
        return True
    return (cand.get("role_basis") or "") in _COMPUTED_EXPIRY_BASIS


def _is_printed_expiry(cand: dict) -> bool:
    return cand.get("key") == "expiry_date" and bool(cand.get("value")) and not _is_computed_expiry(cand)


def _computed_expiry_audit_value(key: str, item: dict) -> str | None:
    if item.get("value"):
        return comparison_key(key, item) or str(item["value"])
    derivation = item.get("derivation") or {}
    computed = derivation.get("computed")
    if computed:
        from mie.recognition import norm_date

        return norm_date(str(computed)) or str(computed)
    raw = item.get("value_raw")
    if raw:
        from mie.recognition import norm_date

        return norm_date(str(raw)) or str(raw)
    return None


def _publish_computed_audit(item: dict) -> dict:
    row = {key: value for key, value in item.items() if key != "_reject"}
    if not row.get("value"):
        calc = (row.get("derivation") or {}).get("computed") or row.get("value_raw")
        if calc:
            row = dict(row)
            row["value"] = calc
    return _publish(row, "CONFLICT")


def _resolve_expiry_printed_vs_computed(
    key: str,
    accepted: list[dict],
    rejected: list[dict],
) -> dict | None:
    """印字失效日与 rule-kie 推算不一致时保留印字并须复核（EXPIRY_PRINTED_VS_COMPUTED）。"""
    printed = [item for item in accepted if _is_printed_expiry(item)]
    audit_computed = [item for item in accepted if _is_computed_expiry(item)]
    audit_computed += [item for item in rejected if _is_computed_expiry(item)]
    if not printed or not audit_computed:
        return None
    printed_buckets: dict[str, list[dict]] = {}
    for item in printed:
        bucket = comparison_key(key, item) or str(item["value"])
        printed_buckets.setdefault(bucket, []).append(item)
    if len(printed_buckets) != 1:
        return None
    computed_values = {
        value for item in audit_computed if (value := _computed_expiry_audit_value(key, item))
    }
    if len(computed_values) != 1:
        return None
    printed_key = next(iter(printed_buckets))
    if printed_key in computed_values:
        return None
    group = printed_buckets[printed_key]
    best = max(group, key=lambda item: float(item.get("engine_score") or 0))
    computed_in_accepted = [item for item in audit_computed if item in accepted]
    computed_rejected = [item for item in audit_computed if item in rejected]
    others = [item for item in accepted if item not in group and item not in computed_in_accepted]
    reject_rest = [item for item in rejected if item not in computed_rejected]
    candidates = (
        [_publish(item, "ACCEPTED") for item in group]
        + [_publish_computed_audit(item) for item in computed_in_accepted]
        + [_publish_computed_audit(item) for item in computed_rejected]
        + [_publish(item, "CONFLICT") for item in others]
        + [_publish(item, "REJECTED") for item in reject_rest]
    )
    return {
        "key": key,
        "status": "PROVISIONAL",
        "value_raw": best.get("value_raw"),
        "value": best.get("value"),
        "confidence": min(float(item.get("engine_score") or 0) for item in group),
        "source": best.get("engine") or "",
        "evidence_ids": _ids(group + audit_computed),
        "reason": "EXPIRY_DATE_CONFLICT",
        "requires_human_review": True,
        "candidates": candidates,
    }


_REASON_PRIORITY = (
    "VALUE_MISSING",
    "FORMAT_INVALID",
    "UNIT_MISSING",
    "FIELD_OCCLUDED",
    "BELOW_THRESHOLD",
    "FIELD_ROLE_UNCONFIRMED",
    "DATE_POLICY_UNCONFIRMED",
    "START_UNCONFIRMED",
    "PRODUCTION_DATE_CONFLICT",
    "AMBIGUOUS_DURATION",
    "TITLE_CLUE",
    "FIELD_PREFIX_REJECTED",
    "VLM_UNVERIFIED",
    "NO_VALUE",
    "DIAGNOSTIC_BACKGROUND",
)


def resolve_fields(
    candidates: list[dict],
    *,
    required_keys: list[str],
    occluded_polygons: list | None = None,
    supplier_resolution: dict | None = None,
    field_rules: dict | None = None,
    ocr_blocks: list[dict] | None = None,
) -> list[dict]:
    """按标签字段隔离候选。同值合并，合格但不一致则 CONFLICT，订单期望值不能消解冲突。"""
    from mie.recognition.candidate_gate import apply_candidate_gate

    pool = apply_candidate_gate(list(candidates), ocr_blocks=ocr_blocks, rules=field_rules)
    if supplier_resolution:
        from mie.recognition.supplier_resolution import apply_supplier_resolution

        pool = apply_supplier_resolution(pool, supplier_resolution, rules=field_rules)
    pool = _prepare_material_name_resolve_pool(pool)
    grouped: dict[str, list[dict]] = {}
    for cand in pool:
        item = _classify(cand, occluded_polygons or [])
        grouped.setdefault(item["key"], []).append(item)

    keys = list(dict.fromkeys([*required_keys, *grouped.keys()]))
    resolved = []
    for key in keys:
        items = grouped.get(key) or []
        rejected = [item for item in items if item.get("_reject")]
        accepted = [item for item in items if not item.get("_reject")]
        if not accepted:
            reason = _missing_reason(rejected)
            resolved.append(_empty(key, "NOT_FOUND", reason, [_publish(item, "REJECTED") for item in rejected]))
            continue
        if key == "expiry_date":
            printed_vs_computed = _resolve_expiry_printed_vs_computed(key, accepted, rejected)
            if printed_vs_computed:
                resolved.append(printed_vs_computed)
                continue
        by_value: dict[str, list[dict]] = {}
        for item in accepted:
            bucket = comparison_key(key, item) or str(item["value"])
            by_value.setdefault(bucket, []).append(item)
        if len(by_value) == 1:
            group = next(iter(by_value.values()))
            value = next(
                (item["value"] for item in group if item.get("value")),
                group[0].get("value"),
            )
            verified = [item for item in group if not candidate_is_provisional(item)]
            pool = verified if verified else group
            best = max(pool, key=lambda item: float(item.get("engine_score") or 0))
            provisional = not verified and all(candidate_is_provisional(item) for item in group)
            status = "PROVISIONAL" if provisional else "RECOGNIZED"
            resolved.append({
                "key": key,
                "status": status,
                "value_raw": best.get("value_raw"),
                "value": value,
                "confidence": min(float(item.get("engine_score") or 0) for item in pool),
                "source": best.get("engine") or "",
                "evidence_ids": _ids(group),
                "reason": "NEEDS_HUMAN_REVIEW" if provisional else None,
                "requires_human_review": provisional,
                "candidates": [_publish(item, "ACCEPTED") for item in group] + [_publish(item, "REJECTED") for item in rejected],
            })
            continue
        conflict = "BATCH_EVIDENCE_CONFLICT" if key == "batch_no" else "FIELD_CONFLICT"
        if key == "expiry_date" and any(item.get("role_basis") == "EXPIRY_COMPUTED" for item in accepted):
            conflict = "EXPIRY_DATE_CONFLICT"
        resolved.append({
            "key": key,
            "status": "CONFLICT",
            "value_raw": None,
            "value": None,
            "confidence": None,
            "source": "",
            "evidence_ids": _ids(accepted),
            "reason": conflict,
            "candidates": [_publish(item, "CONFLICT") for item in accepted] + [_publish(item, "REJECTED") for item in rejected],
        })
    return resolved


def _material_name_compact(value: str) -> str:
    from mie.recognition import fold_width

    return fold_width(value or "").replace(" ", "").casefold()


def _prepare_material_name_resolve_pool(candidates: list[dict]) -> list[dict]:
    """品名：局部 OCR 重读优先，去掉临时跨行片段与已被整格读数覆盖的 UIE/锚点短值。"""
    pool = list(candidates)
    rereads = [
        item
        for item in pool
        if item.get("key") == "material_name"
        and item.get("role_basis") in {"OCR_REGION_REREAD", "PARSEQ_REREAD"}
        and item.get("value")
    ]
    if not rereads:
        return [
            item
            for item in pool
            if not (
                item.get("key") == "material_name"
                and item.get("layout_pairing_reason") == "STITCH_UNCERTAIN"
            )
        ]
    reread = max(rereads, key=lambda item: len(_material_name_compact(str(item.get("value") or ""))))
    reread_compact = _material_name_compact(str(reread.get("value") or ""))
    out: list[dict] = []
    for item in pool:
        if item.get("key") != "material_name":
            out.append(item)
            continue
        if item.get("layout_pairing_reason") == "STITCH_UNCERTAIN":
            continue
        if item.get("role_basis") in {"OCR_REGION_REREAD", "PARSEQ_REREAD"}:
            if item is reread:
                out.append(item)
            continue
        item_compact = _material_name_compact(str(item.get("value") or ""))
        if (
            item_compact
            and reread_compact
            and item_compact in reread_compact
            and len(item_compact) < len(reread_compact)
        ):
            continue
        out.append(item)
    return out


def _classify(cand: dict, occluded_polygons: list) -> dict:
    item = dict(cand)
    basis = item.get("role_basis") or ""
    if basis in _INELIGIBLE_ROLE:
        item["_reject"] = _INELIGIBLE_ROLE[basis]
        return item
    if _occluded(item.get("polygon_raw"), occluded_polygons):
        item["_reject"] = "FIELD_OCCLUDED"
        return item
    if not item.get("value"):
        item["_reject"] = "NO_VALUE"
        return item
    if not _passes_floor(item):
        item["_reject"] = "BELOW_THRESHOLD"
        return item
    return item


def _missing_reason(rejected: list[dict]) -> str:
    reasons = [item.get("_reject") for item in rejected if item.get("_reject")]
    for code in _REASON_PRIORITY:
        if code in reasons:
            return code
    if not reasons:
        return "NOT_FOUND"
    return reasons[0]


def _publish(item: dict, acceptance: str) -> dict:
    published = {key: value for key, value in item.items() if key != "_reject"}
    published["acceptance"] = acceptance
    if acceptance == "ACCEPTED":
        published.pop("reason", None)
    elif acceptance == "REJECTED":
        published["reason"] = item.get("_reject")
    else:
        if item.get("key") == "batch_no":
            published["reason"] = "BATCH_EVIDENCE_CONFLICT"
        elif item.get("key") == "expiry_date" and item.get("role_basis") == "EXPIRY_COMPUTED":
            published["reason"] = "EXPIRY_DATE_CONFLICT"
        else:
            published["reason"] = "FIELD_CONFLICT"
    return published


def _passes_floor(item: dict) -> bool:
    if candidate_is_provisional(item):
        return bool(item.get("value"))
    engine = item.get("engine") or ""
    floor = ENGINE_FLOOR.get(engine, 0.75)
    if floor is None:
        return bool(item.get("value")) and bool(item.get("polygon_raw")) and bool(item.get("evidence_quote"))
    if item.get("ocr_score") is not None and float(item.get("ocr_score") or 0) < 0.75:
        return False
    return float(item.get("engine_score") or 0) >= floor


def _ids(items: list[dict]) -> list[str]:
    found = []
    for item in items:
        for evid in item.get("evidence_ids") or []:
            if evid not in found:
                found.append(evid)
    return found


def _empty(key: str, status: str, reason: str, items: list[dict]) -> dict:
    return {
        "key": key,
        "status": status,
        "value_raw": None,
        "value": None,
        "confidence": None,
        "source": "",
        "evidence_ids": _ids(items),
        "reason": reason,
        "candidates": items,
    }


def _occluded(polygon, regions) -> bool:
    if not polygon or not regions:
        return False
    cx = sum(p[0] for p in polygon) / len(polygon)
    cy = sum(p[1] for p in polygon) / len(polygon)
    from mie.imaging.geometry import point_in_polygon

    return any(point_in_polygon(cx, cy, region) for region in regions)
