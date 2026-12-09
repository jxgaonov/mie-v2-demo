"""供应商业务角色与印刷角色映射。策略来自 business.supplier_resolution。"""

from __future__ import annotations

import re
import unicodedata


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").strip()


def _norm_name(value: str) -> str:
    import re as _re

    return _re.sub(r"\s+", " ", _fold(value)).strip()


_CONTACT_LABEL = re.compile(r"^(联系方式|联系电话|电话)\s*[:：]?")
_NON_ORG_TAIL = re.compile(r"贮存条件|储藏条件|存储条件|保质期|生产日期")


def _promotable_supplier_organization(value: str) -> bool:
    """印刷角色提升为 supplier 时，排除联系方式、贮存条件等非主体名称。"""
    text = _fold(value)
    if not text:
        return False
    if _CONTACT_LABEL.match(text):
        return False
    if _NON_ORG_TAIL.search(text):
        return False
    digits = sum(ch.isdigit() for ch in text)
    if digits >= 8 and digits >= len(text) * 0.45:
        return False
    return True


_DEFAULT = {
    "accept_printed_roles": ["supplier", "manufacturer", "importer", "domestic_agent"],
    "promote_observation_to_field": True,
    "vlm_when_primary_missing": True,
}

_OBSERVATION_ROLE_PREFIX = "OBSERVATION_"
_PRINTED_TO_SUPPLIER = {
    "manufacturer": "manufacturer",
    "importer": "importer",
    "domestic_agent": "domestic_agent",
}
_DIRECT_SUPPLIER_BASIS = {
    "ANCHOR_SAME_LINE",
    "ANCHOR_NEXT_LINE",
    "LAYOUT_CONTEXT",
    "UIE_ROLE_CONFIRMED",
    "PARSEQ_REREAD",
    "OCR_REGION_REREAD",
    "PRINTED_ROLE_SUPPLIER",
    "VLM",
}


def supplier_resolution_of(business: dict | None) -> dict:
    raw = (business or {}).get("supplier_resolution")
    if not isinstance(raw, dict):
        return dict(_DEFAULT)
    merged = {**_DEFAULT, **raw}
    if not isinstance(merged.get("accept_printed_roles"), list):
        merged["accept_printed_roles"] = list(_DEFAULT["accept_printed_roles"])
    return merged


def strip_organization_value(value: str, rules: dict | None = None) -> str:
    """去掉双语表头残留，保留公司主体。"""
    from mie.recognition import active_rules

    text = _fold(value or "")
    if not text:
        return text
    patterns = (rules or active_rules()).get("organization_label_prefixes") or []
    cleaned = text
    for pattern in patterns:
        try:
            cleaned = re.sub(rf"^{pattern}\s*[:：]?\s*", "", cleaned, flags=re.I).strip()
        except re.error:
            continue
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or text


def _has_supplier_field_candidate(candidates: list[dict]) -> bool:
    for item in candidates:
        if item.get("key") != "supplier":
            continue
        if not (item.get("value_raw") or item.get("value")):
            continue
        basis = str(item.get("role_basis") or "")
        if basis in {"FIELD_PREFIX_REJECTED", "DIAGNOSTIC_BACKGROUND", "FIELD_ROLE_UNCONFIRMED"}:
            continue
        if basis not in _DIRECT_SUPPLIER_BASIS:
            continue
        if basis == "PRINTED_ROLE_SUPPLIER" and item.get("printed_role") not in {None, "supplier"}:
            continue
        if item.get("value"):
            return True
    return False


def apply_supplier_resolution(
    candidates: list[dict],
    resolution: dict | None,
    *,
    rules: dict | None = None,
) -> list[dict]:
    """将配置的印刷角色观察提升为 supplier 候选（不删除原观察）。"""
    resolution = resolution or {}
    if not resolution.get("promote_observation_to_field"):
        return candidates
    if any(
        item.get("key") == "supplier"
        and item.get("role_basis") == "PRINTED_ROLE_SUPPLIER"
        and item.get("value")
        for item in candidates
    ):
        return candidates
    if _has_supplier_field_candidate(candidates):
        return candidates
    accept = {str(item) for item in (resolution.get("accept_printed_roles") or [])}
    if "supplier" not in accept and not accept & set(_PRINTED_TO_SUPPLIER):
        return candidates
    promoted: list[dict] = []
    for item in candidates:
        key = item.get("key")
        mapped = _PRINTED_TO_SUPPLIER.get(key)
        if not mapped or mapped not in accept:
            continue
        if not str(item.get("role_basis") or "").startswith(_OBSERVATION_ROLE_PREFIX):
            continue
        raw = item.get("value_raw") or item.get("value") or ""
        cleaned = strip_organization_value(str(raw), rules)
        if not _promotable_supplier_organization(cleaned):
            continue
        value = _norm_name(cleaned)
        if not value:
            continue
        row = dict(item)
        row.update({
            "key": "supplier",
            "value_raw": cleaned,
            "value": value,
            "role_basis": "PRINTED_ROLE_SUPPLIER",
            "printed_role": key,
            "source_kind": row.get("source_kind") or "ROLE_PROMOTION",
        })
        promoted.append(row)
    if not promoted:
        return candidates
    values = {str(row.get("value") or "") for row in promoted}
    if len(values) > 1:
        return [*candidates, *promoted]
    return [*candidates, promoted[0]]


def supplier_vlm_suppressed(
    resolved: list[dict],
    merged: list[dict] | None,
    *,
    resolution: dict | None = None,
) -> bool:
    """是否在字段补读计划中去掉 supplier。"""
    resolution = supplier_resolution_of({"supplier_resolution": resolution} if resolution else None)
    by_key = {item["key"]: item for item in resolved}
    supplier = by_key.get("supplier") or {}
    if supplier.get("status") == "RECOGNIZED" or supplier.get("value"):
        return False
    if supplier.get("reason") not in {None, "NOT_FOUND", "FIELD_ROLE_UNCONFIRMED", "NO_VALUE"}:
        return False
    pool = merged or []
    has_supplier_clue = any(
        item.get("key") == "supplier"
        and (item.get("value_raw") or item.get("value"))
        and item.get("role_basis") not in {"FIELD_PREFIX_REJECTED", "DIAGNOSTIC_BACKGROUND"}
        for item in pool
    )
    if has_supplier_clue:
        return False
    if resolution.get("vlm_when_primary_missing", True):
        return False
    return any(
        item.get("key") in _PRINTED_TO_SUPPLIER
        and item.get("value")
        and str(item.get("role_basis") or "").startswith(_OBSERVATION_ROLE_PREFIX)
        for item in pool
    )