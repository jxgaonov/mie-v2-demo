"""字段候选统一闸门：裁决前只做可配置的「角色绑定」与「跨字段同值」校验。

设计目标：一处收口、幂等、避免在 extract / finish / resolve 各打各补丁。
新增标签问题优先改 field_semantics.candidate_policy，而不是再加分支。
"""

from __future__ import annotations

# 仅规则 OCR / 版式提升产生的候选需要做锚词复核；UIE/VLM/重读已有独立确认链。
_ANCHOR_BIND_BASIS = frozenset({
    "ANCHOR_SAME_LINE",
    "ANCHOR_NEXT_LINE",
    "LAYOUT_CONTEXT",
    "PRINTED_ROLE_SUPPLIER",
})

_DEFAULT_POLICY = {
    "require_anchor_binding": {
        "keys": ["batch_no", "production_date", "expiry_date", "net_weight", "supplier"],
        "role_basis": list(_ANCHOR_BIND_BASIS),
    },
    "forbid_shared_value": [
        {
            "donor_key": "production_date",
            "recipient_key": "expiry_date",
            "when": "expiry_computed_differs",
        }
    ],
}


def candidate_policy(rules: dict | None = None) -> dict:
    rules = rules or {}
    raw = rules.get("candidate_policy")
    if not raw:
        return _DEFAULT_POLICY
    return raw


def apply_candidate_gate(
    candidates: list[dict],
    *,
    ocr_blocks: list[dict] | None = None,
    rules: dict | None = None,
) -> list[dict]:
    """幂等：不合格候选降为 FIELD_ROLE_UNCONFIRMED，不删证据供审计与 CONFLICT。"""
    from mie.recognition import active_rules

    rules = rules or active_rules()
    policy = candidate_policy(rules)
    blocks = ocr_blocks or []
    computed_expiry = _computed_expiry_preview(candidates, rules)
    out: list[dict] = []
    for cand in candidates:
        row = dict(cand)
        if _must_anchor_bind(row, policy) and blocks and not _bind_confirms_field(row, blocks):
            row["role_basis"] = "FIELD_ROLE_UNCONFIRMED"
        if _forbidden_value_share(row, candidates, policy, computed_expiry=computed_expiry):
            row["role_basis"] = "FIELD_ROLE_UNCONFIRMED"
        out.append(row)
    return out


def _reliable_input_basis(policy: dict) -> frozenset[str]:
    configured = (policy.get("require_anchor_binding") or {}).get("role_basis")
    if isinstance(configured, list) and configured:
        return frozenset(str(item) for item in configured)
    return _ANCHOR_BIND_BASIS


def _must_anchor_bind(cand: dict, policy: dict) -> bool:
    bind = policy.get("require_anchor_binding") or {}
    keys = bind.get("keys") or []
    if cand.get("key") not in keys:
        return False
    if not cand.get("value"):
        return False
    basis = cand.get("role_basis") or ""
    if basis == "PRINTED_ROLE_SUPPLIER":
        return False
    return basis in _reliable_input_basis(policy)


def _forbidden_value_share(
    cand: dict,
    all_candidates: list[dict],
    policy: dict,
    *,
    computed_expiry: str | None,
) -> bool:
    recipient_key = cand.get("key")
    value = cand.get("value")
    basis = cand.get("role_basis") or ""
    if not recipient_key or not value or basis not in _reliable_input_basis(policy):
        return False
    for rule in policy.get("forbid_shared_value") or []:
        if not isinstance(rule, dict):
            continue
        if rule.get("recipient_key") != recipient_key:
            continue
        donor_key = rule.get("donor_key")
        if not donor_key:
            continue
        donors = {
            item["value"]
            for item in all_candidates
            if item.get("key") == donor_key
            and item.get("value")
            and (item.get("role_basis") or "") in _reliable_input_basis(policy)
        }
        if value not in donors:
            continue
        when = rule.get("when") or "always"
        if when == "always":
            return True
        if when == "expiry_computed_differs":
            return bool(computed_expiry and computed_expiry != value)
    return False


def _computed_expiry_preview(candidates: list[dict], rules: dict) -> str | None:
    from mie.recognition import (
        _is_shelf,
        _policy,
        _usable_value,
        add_period,
        parse_shelf_life,
    )

    policy = _policy(rules)
    productions = [item for item in candidates if _usable_value(item, "production_date")]
    prod_values = {item["value"] for item in productions}
    if len(prod_values) != 1:
        return None
    ready = []
    for cand in candidates:
        if not _is_shelf(cand):
            continue
        parsed = parse_shelf_life(cand.get("value_raw") or cand.get("value") or "", rules)
        if parsed.get("status") == "ok":
            ready.append(parsed)
    kinds = {(parsed["count"], parsed["unit"]) for parsed in ready}
    if len(kinds) != 1 or policy.get("default_start") != "production_date":
        return None
    count, unit = next(iter(kinds))
    return add_period(next(iter(prod_values)), count, unit, policy)


def _bind_confirms_field(cand: dict, blocks: list[dict]) -> bool:
    from mie.adapters import vlm_accept
    from mie.recognition import _group_lines, _spatial_associated, fold_width, mentions_role, norm_date
    from mie.recognition.field_binding import bind_field_role

    key = cand.get("key")
    value = cand.get("value")
    if not key or not value:
        return True
    if cand.get("role_basis") == "PRINTED_ROLE_SUPPLIER" and cand.get("printed_role"):
        return True
    if _wide_table_date_binding(cand, blocks, norm_date=norm_date, mentions_role=mentions_role):
        return True
    value_blocks = [block for block in blocks if block.get("block_id") in set(cand.get("block_ids") or [])]
    if not value_blocks:
        return True
    role, _code, _binding = bind_field_role(
        blocks,
        key,
        str(cand.get("value_raw") or value),
        value_blocks,
        layout_value=None,
        local_role=vlm_accept.local_role,
        group_lines=_group_lines,
        line_text=vlm_accept._line_text,
        associated=_spatial_associated,
        nearest_anchor=vlm_accept._nearest_anchor,
        value_spans=vlm_accept._value_spans,
        fold_width=fold_width,
    )
    return role is not None


def _wide_table_date_binding(
    cand: dict,
    blocks: list[dict],
    *,
    norm_date,
    mentions_role,
) -> bool:
    """宽表右列日期：值块与锚词块相邻几何行，值不必与锚词在同一阅读序行。"""
    key = cand.get("key")
    value = cand.get("value")
    basis = cand.get("role_basis") or ""
    if key not in {"production_date", "expiry_date"} or not value or basis != "ANCHOR_NEXT_LINE":
        return False
    by_id = {block.get("block_id"): block for block in blocks or [] if block.get("block_id")}
    ids = [bid for bid in (cand.get("block_ids") or []) if bid in by_id]
    if not ids:
        return False
    picked = [by_id[bid] for bid in ids]
    anchor_blocks = [
        block
        for block in picked
        if mentions_role(block.get("text") or "", key)
    ]
    date_blocks = [
        block
        for block in picked
        if norm_date((block.get("text") or "").strip()) == value
    ]
    if not anchor_blocks or not date_blocks:
        return False
    from mie.recognition.spatial import LabelSpatialLayout

    layout = LabelSpatialLayout(blocks)

    def _row_index(block: dict) -> int | None:
        return layout.row_index(block.get("block_id") or "")

    anchor_ri = _row_index(anchor_blocks[0])
    date_ri = _row_index(date_blocks[0])
    if anchor_ri is None or date_ri is None:
        return False
    return abs(anchor_ri - date_ri) <= 1