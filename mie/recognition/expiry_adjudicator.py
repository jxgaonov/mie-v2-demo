"""有效期推算与印字/推算冲突裁决（rule-kie）。由 recognition 管道单点调用。"""
from __future__ import annotations

_USABLE_EXPIRY_BASIS = frozenset({
    "ANCHOR_SAME_LINE",
    "ANCHOR_NEXT_LINE",
    "UIE_ROLE_CONFIRMED",
    "PARSEQ_REREAD",
    "OCR_REGION_REREAD",
    "LAYOUT_CONTEXT",
    "PRINTED_ROLE_SUPPLIER",
})

_COMPUTED_ROLE_BASIS = frozenset({
    "EXPIRY_COMPUTED",
    "DATE_POLICY_UNCONFIRMED",
    "START_UNCONFIRMED",
    "PRODUCTION_DATE_CONFLICT",
})


def _active_rules():
    from mie.recognition import active_rules

    return active_rules()


def _policy(rules: dict | None = None) -> dict:
    return (rules or _active_rules()).get("date_policy") or {}


def _usable_value(cand: dict, key: str) -> bool:
    return cand.get("key") == key and bool(cand.get("value")) and cand.get("role_basis") in _USABLE_EXPIRY_BASIS


def _is_shelf(cand: dict) -> bool:
    return cand.get("key") == "shelf_life" and bool(cand.get("value_raw") or cand.get("value"))


def _score_of(*items) -> float:
    scores = []
    for item in items:
        for attr in ("ocr_score", "engine_score"):
            try:
                number = float(item.get(attr))
            except (TypeError, ValueError):
                continue
            if number > 0:
                scores.append(number)
    return min(scores) if scores else 0.75


def _computed_candidate(value: str, production: dict, shelf: dict, derivation: dict, adoptable: bool) -> dict:
    score = _score_of(production, shelf)
    blocks = []
    evidence = []
    for item in (production, shelf):
        for block_id in item.get("block_ids") or []:
            if block_id not in blocks:
                blocks.append(block_id)
        for evid in item.get("evidence_ids") or []:
            if evid not in evidence:
                evidence.append(evid)
    return {
        "key": "expiry_date",
        "value_raw": value,
        "value": value if adoptable else None,
        "engine": "rule-kie",
        "engine_score": score,
        "ocr_score": score,
        "role_basis": "EXPIRY_COMPUTED" if adoptable else "DATE_POLICY_UNCONFIRMED",
        "polygon_raw": production.get("polygon_raw") or shelf.get("polygon_raw"),
        "block_ids": blocks,
        "spans": list(production.get("spans") or []) + list(shelf.get("spans") or []),
        "evidence_ids": evidence,
        "derivation": derivation,
        "source_kind": "COMPUTED",
    }


def _pending_expiry(reason: str, source: dict | None, parsed: dict | None = None) -> dict:
    basis = reason if reason in {"START_UNCONFIRMED", "DATE_POLICY_UNCONFIRMED", "PRODUCTION_DATE_CONFLICT"} else "DATE_POLICY_UNCONFIRMED"
    rules = _active_rules()
    return {
        "key": "expiry_date",
        "value_raw": (source or {}).get("value_raw"),
        "value": None,
        "engine": "rule-kie",
        "engine_score": 0,
        "ocr_score": 0,
        "role_basis": basis,
        "reject_reason": reason,
        "polygon_raw": (source or {}).get("polygon_raw"),
        "block_ids": list((source or {}).get("block_ids") or []),
        "derivation": {
            "reason": reason,
            "shelf_life_raw": (parsed or {}).get("raw"),
            "rules_version": rules.get("rules_version"),
        },
        "source_kind": "COMPUTED",
    }


def project_expiry(candidates: list[dict], rules: dict | None = None) -> tuple[dict | None, str]:
    """用生产日期与保质期推算失效日；有印字直取时优先印字，不一致只追加对照线索（printed_mismatch）。"""
    from mie.recognition import add_period, parse_shelf_life

    rules = rules or _active_rules()
    policy = _policy(rules)
    productions = [item for item in candidates if _usable_value(item, "production_date")]
    directs = [item for item in candidates if _usable_value(item, "expiry_date")]
    shelves = []
    for cand in candidates:
        if not _is_shelf(cand):
            continue
        shelves.append((cand, parse_shelf_life(cand.get("value_raw") or cand.get("value") or "", rules)))
    prod_values = {item["value"] for item in productions}
    if len(prod_values) > 1:
        return _pending_expiry("PRODUCTION_DATE_CONFLICT", productions[0]), "clue"
    ready = [(cand, parsed) for cand, parsed in shelves if parsed.get("status") == "ok"]
    blocked = [parsed for _cand, parsed in shelves if parsed.get("reason") == "START_UNCONFIRMED"]
    if blocked and not ready:
        return _pending_expiry("START_UNCONFIRMED", shelves[0][0], shelves[0][1]), "clue"
    kinds = {(parsed["count"], parsed["unit"]) for _cand, parsed in ready}
    if len(prod_values) != 1 or len(kinds) != 1:
        return None, "none"
    if policy.get("default_start") != "production_date":
        return _pending_expiry("START_UNCONFIRMED", ready[0][0], ready[0][1]), "clue"
    count, unit = next(iter(kinds))
    computed = add_period(next(iter(prod_values)), count, unit, policy)
    if not computed:
        return None, "none"
    production = productions[0]
    shelf = ready[0][0]
    derivation = {
        "method": "calendar_add",
        "endpoint": policy.get("endpoint"),
        "subtract_day": bool(policy.get("subtract_day")),
        "production_date": production.get("value"),
        "shelf_life_raw": shelf.get("value_raw"),
        "count": count,
        "unit": unit,
        "computed": computed,
        "rules_version": rules.get("rules_version"),
        "rules_digest": rules.get("digest"),
    }
    direct_values = {item["value"] for item in directs}
    if direct_values:
        if len(direct_values) == 1:
            only = next(iter(direct_values))
            if computed and only in prod_values and only != computed and policy.get("confirmed"):
                return _computed_candidate(computed, production, shelf, derivation, True), "adopted"
            if computed and only not in prod_values and only != computed:
                return _computed_candidate(computed, production, shelf, derivation, False), "printed_mismatch"
            return None, "support" if computed in direct_values else "none"
        return None, "none"
    if not policy.get("confirmed"):
        return _computed_candidate(computed, production, shelf, derivation, False), "clue"
    return _computed_candidate(computed, production, shelf, derivation, True), "adopted"


def rebuild_expiry(candidates: list[dict], rules: dict | None = None) -> list[dict]:
    """每次裁定都从本轮候选重算，不沿用上一次推算。"""
    rules = rules or _active_rules()
    dropped = set(_COMPUTED_ROLE_BASIS)
    base = [item for item in candidates if item.get("role_basis") not in dropped and item.get("source_kind") != "COMPUTED"]
    added, _status = project_expiry(base, rules)
    if added:
        base.append(added)
    return base