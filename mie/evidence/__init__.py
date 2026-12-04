from __future__ import annotations


ENGINE_FLOOR = {
    "PaddleOCR": 0.75,
    "Paddle-UIE": 0.75,
    "rule-kie": 0.75,
    "PARSeq": 0.65,
    "Qwen2.5-VL": None,
}


def resolve_fields(candidates: list[dict], *, required_keys: list[str], occluded_polygons: list | None = None) -> list[dict]:
    """按标签字段隔离候选。同值合并，合格但不一致则 CONFLICT，订单期望值不能消解冲突。"""
    grouped: dict[str, list[dict]] = {}
    for cand in candidates:
        if cand.get("role_basis") == "FIELD_ROLE_UNCONFIRMED":
            grouped.setdefault(cand["key"], [])
            grouped[cand["key"]].append({**cand, "_reject": "FIELD_ROLE_UNCONFIRMED"})
            continue
        if _occluded(cand.get("polygon_raw"), occluded_polygons or []):
            grouped.setdefault(cand["key"], [])
            grouped[cand["key"]].append({**cand, "_reject": "FIELD_OCCLUDED"})
            continue
        grouped.setdefault(cand["key"], []).append(cand)

    keys = list(dict.fromkeys([*required_keys, *grouped.keys()]))
    resolved = []
    for key in keys:
        items = grouped.get(key) or []
        rejected = [item for item in items if item.get("_reject")]
        accepted = [item for item in items if not item.get("_reject") and _passes_floor(item) and item.get("value")]
        if not accepted:
            reason = rejected[0]["_reject"] if rejected else "NOT_FOUND"
            resolved.append(_empty(key, "NOT_FOUND", reason, rejected or items))
            continue
        by_value: dict[str, list[dict]] = {}
        for item in accepted:
            by_value.setdefault(str(item["value"]), []).append(item)
        if len(by_value) == 1:
            value = next(iter(by_value))
            group = by_value[value]
            best = max(group, key=lambda item: float(item.get("engine_score") or 0))
            resolved.append({
                "key": key,
                "status": "RECOGNIZED",
                "value_raw": best.get("value_raw"),
                "value": value,
                "confidence": min(float(item.get("engine_score") or 0) for item in group),
                "source": best.get("engine") or "",
                "evidence_ids": _ids(group),
                "reason": None,
                "candidates": group,
            })
            continue
        resolved.append({
            "key": key,
            "status": "CONFLICT",
            "value_raw": None,
            "value": None,
            "confidence": None,
            "source": "",
            "evidence_ids": _ids(accepted),
            "reason": "BATCH_EVIDENCE_CONFLICT" if key == "batch_no" else "FIELD_CONFLICT",
            "candidates": accepted,
        })
    return resolved


def _passes_floor(item: dict) -> bool:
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
