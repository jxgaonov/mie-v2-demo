"""字段语义配置。

叫法、别名、单位和日期口径放在配置里。坐标配对、角色确认、冲突裁定和日期换算在 recognition。
校验通过后才切换当前规则；失败时保持上一份有效配置。

角色分层（不要混在 roles[] 里加字段）：
- roles[]：六字段 FIELD_KEYS（kind=field）+ 唯一辅助 shelf_life（kind=observation），key 集合固定。
- printed_roles[]：标签上印刷的组织/委托等观察角色（生产商、进口商…）。
- segment_roles[]：排版锚词/邻列截断（产品编号、配料表、电话…），不算业务六字段。
改规则只动别名、口径、rules_version；不要增删六字段 key。
"""

from __future__ import annotations

import json
from pathlib import Path

from mie.domain.common import FIELD_KEYS, digest_of


SCHEMA_VERSION = 1
_KINDS = {"field", "observation", "exclude", "boundary"}
# roles[] 允许的 key：六字段 + 推算有效期用的保质期观察位。
_ROLES_ALLOWLIST = tuple([*FIELD_KEYS, "shelf_life"])
_CANONICAL_MASS = {"kg", "g"}
_current: dict | None = None
_listeners: list = []


class SemanticsError(ValueError):
    """配置无法生效。调用方应保留上一份规则。"""


def default_path() -> Path:
    return Path(__file__).resolve().parents[1] / "config" / "field_semantics.json"


def subscribe(listener) -> None:
    _listeners.append(listener)


def current() -> dict:
    global _current
    if _current is None:
        _current = load_file(default_path())
    return _current


def snapshot(rules: dict | None = None) -> dict:
    """任务创建时复制一份不可变规则。续跑沿用这份，不跟随之后的热更新。"""
    body = rules or current()
    return json.loads(json.dumps(body, ensure_ascii=False))


def standard_prompt(key: str, rules: dict | None = None) -> str:
    for role in (rules or current())["roles"]:
        if role["key"] == key and role.get("prompt"):
            return role["prompt"]
    raise KeyError(key)


def load_file(path: Path | str) -> dict:
    source = Path(path)
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SemanticsError(f"非法 JSON: {exc.msg}") from exc
    except OSError as exc:
        raise SemanticsError(f"无法读取配置: {exc}") from exc
    return validate(raw)


def reload(path: Path | str | None = None) -> dict:
    """显式热更新。先完整校验，通过后才替换进程内规则。"""
    rules = load_file(path or default_path())
    global _current
    _current = rules
    for listener in list(_listeners):
        listener(rules)
    return {
        "schema_version": rules["schema_version"],
        "rules_version": rules["rules_version"],
        "digest": rules["digest"],
    }


def validate(data: dict) -> dict:
    if not isinstance(data, dict):
        raise SemanticsError("配置必须是对象")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise SemanticsError(f"不兼容的 schema_version: {data.get('schema_version')}")
    version = data.get("rules_version")
    if not isinstance(version, str) or not version.strip():
        raise SemanticsError("缺少 rules_version")
    roles = _roles(data.get("roles"))
    role_owners = _alias_owners(roles)
    body = {
        "schema_version": SCHEMA_VERSION,
        "rules_version": version.strip(),
        "roles": roles,
        "units": _units(data.get("units")),
        "date_policy": _policy(data.get("date_policy")),
        "organization_hints": _strings(data.get("organization_hints") or [], "organization_hints"),
        "name_rejects": _strings(data.get("name_rejects") or [], "name_rejects"),
        "title_context": _strings(data.get("title_context") or [], "title_context"),
        "printed_roles": _printed_roles(data.get("printed_roles"), role_owners),
        "segment_roles": _segment_roles(data.get("segment_roles"), role_owners),
        "header_composition": _header_composition(data.get("header_composition")),
        "value_decomposition": _value_decomposition(data.get("value_decomposition")),
        "organization_label_prefixes": _regex_strings(data.get("organization_label_prefixes") or [], "organization_label_prefixes"),
        "candidate_policy": _candidate_policy(data.get("candidate_policy")),
        "value_binding": _value_binding(data.get("value_binding")),
    }
    body["digest"] = digest_of(body)
    return body


def _value_binding(raw) -> dict:
    if raw is None:
        return {"separators": [":", "："]}
    if not isinstance(raw, dict):
        raise SemanticsError("value_binding 必须是对象")
    separators = raw.get("separators")
    if separators is None:
        return {"separators": [":", "："]}
    if not isinstance(separators, list) or not all(isinstance(item, str) and item for item in separators):
        raise SemanticsError("value_binding.separators 无效")
    return {"separators": [str(item) for item in separators]}


def _candidate_policy(raw) -> dict:
    """候选闸门策略：可配置锚词绑定范围与跨字段同值禁止，缺省用内置默认。"""
    from mie.recognition.candidate_gate import _ANCHOR_BIND_BASIS, _DEFAULT_POLICY

    if raw is None:
        return dict(_DEFAULT_POLICY)
    if not isinstance(raw, dict):
        raise SemanticsError("candidate_policy 必须是对象")
    bind = raw.get("require_anchor_binding")
    if bind is None:
        require_anchor_binding = dict(_DEFAULT_POLICY["require_anchor_binding"])
    else:
        if not isinstance(bind, dict):
            raise SemanticsError("candidate_policy.require_anchor_binding 必须是对象")
        keys = bind.get("keys")
        if not isinstance(keys, list) or not all(isinstance(item, str) and item.strip() for item in keys):
            raise SemanticsError("require_anchor_binding.keys 必须是非空字符串数组")
        role_basis = bind.get("role_basis")
        if role_basis is None:
            basis_list = list(_ANCHOR_BIND_BASIS)
        elif not isinstance(role_basis, list) or not all(isinstance(item, str) for item in role_basis):
            raise SemanticsError("require_anchor_binding.role_basis 必须是字符串数组")
        else:
            basis_list = [str(item) for item in role_basis]
        require_anchor_binding = {"keys": [item.strip() for item in keys], "role_basis": basis_list}
    rules = raw.get("forbid_shared_value")
    if rules is None:
        forbid_shared_value = list(_DEFAULT_POLICY["forbid_shared_value"])
    else:
        if not isinstance(rules, list):
            raise SemanticsError("candidate_policy.forbid_shared_value 必须是数组")
        forbid_shared_value = []
        allowed_when = {"always", "expiry_computed_differs"}
        for item in rules:
            if not isinstance(item, dict):
                raise SemanticsError("forbid_shared_value 项必须是对象")
            donor = item.get("donor_key")
            recipient = item.get("recipient_key")
            when = item.get("when") or "always"
            if not isinstance(donor, str) or not isinstance(recipient, str):
                raise SemanticsError("forbid_shared_value 需要 donor_key 与 recipient_key")
            if when not in allowed_when:
                raise SemanticsError(f"forbid_shared_value.when 无效：{when}")
            forbid_shared_value.append({
                "donor_key": donor.strip(),
                "recipient_key": recipient.strip(),
                "when": when,
            })
    return {"require_anchor_binding": require_anchor_binding, "forbid_shared_value": forbid_shared_value}


def _alias_owners(roles: list[dict]) -> dict[str, str]:
    owners: dict[str, str] = {}
    for role in roles:
        for text in role.get("aliases") or []:
            owners.setdefault(str(text).casefold(), role["key"])
        for item in role.get("ambiguous_aliases") or []:
            owners.setdefault(str(item.get("text") or "").casefold(), role["key"])
    return owners


def _segment_roles(raw, role_owners: dict[str, str]) -> list[dict]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise SemanticsError("segment_roles 必须是数组")
    cleaned = []
    seen_keys: list[str] = []
    for role in raw:
        if not isinstance(role, dict):
            raise SemanticsError("segment_roles 项必须是对象")
        key = role.get("key")
        kind = role.get("kind") or "exclude"
        if not isinstance(key, str) or not key.strip():
            raise SemanticsError("segment_roles 缺少 key")
        if kind not in {"exclude", "boundary", "observation"}:
            raise SemanticsError(f"segment_roles.{key} 的 kind 必须是 exclude、boundary 或 observation")
        if key in FIELD_KEYS or key == "shelf_life":
            raise SemanticsError(f"segment_roles 不得使用六字段或 shelf_life key：{key}")
        if key in seen_keys:
            raise SemanticsError(f"segment_roles 重复 {key}")
        seen_keys.append(key)
        aliases = role.get("aliases")
        if not isinstance(aliases, list) or not all(isinstance(item, str) and item.strip() for item in aliases):
            raise SemanticsError(f"segment_roles.{key} 缺少别名")
        names = [item.strip() for item in aliases]
        seen_alias: set[str] = set()
        for text in names:
            folded = text.casefold()
            if folded in seen_alias:
                raise SemanticsError(f"分段锚词 {key} 的别名「{text}」重复")
            seen_alias.add(folded)
            owner = role_owners.get(folded)
            if owner:
                raise SemanticsError(f"分段锚词 {key} 的别名「{text}」已属于字段 {owner}")
        cleaned.append({"key": key.strip(), "kind": kind, "aliases": names})
    return cleaned


def _printed_roles(raw, role_owners: dict[str, str]) -> list[dict]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise SemanticsError("printed_roles 必须是数组")
    cleaned = []
    seen_keys: list[str] = []
    for role in raw:
        if not isinstance(role, dict):
            raise SemanticsError("printed_roles 项必须是对象")
        key = role.get("key")
        kind = role.get("kind") or "observation"
        if not isinstance(key, str) or not key.strip():
            raise SemanticsError("printed_roles 缺少 key")
        if kind not in _KINDS:
            raise SemanticsError(f"printed_roles.{key} 的 kind 无效")
        if key in seen_keys:
            raise SemanticsError(f"printed_roles 重复 {key}")
        seen_keys.append(key)
        aliases = role.get("aliases")
        if not isinstance(aliases, list) or not all(isinstance(item, str) and item.strip() for item in aliases):
            raise SemanticsError(f"printed_roles.{key} 缺少别名")
        names = [item.strip() for item in aliases]
        seen_alias: set[str] = set()
        for text in names:
            folded = text.casefold()
            if folded in seen_alias:
                raise SemanticsError(f"印刷角色 {key} 的别名「{text}」重复")
            seen_alias.add(folded)
            owner = role_owners.get(folded)
            if owner:
                raise SemanticsError(f"印刷角色 {key} 的别名「{text}」已属于字段 {owner}")
        cleaned.append({"key": key.strip(), "kind": kind, "aliases": names})
    return cleaned


def _header_composition(raw) -> list[dict]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise SemanticsError("header_composition 必须是数组")
    cleaned = []
    for item in raw:
        if not isinstance(item, dict):
            raise SemanticsError("header_composition 项必须是对象")
        primary = item.get("primary_key")
        if not isinstance(primary, str) or not primary.strip():
            raise SemanticsError("header_composition 缺少 primary_key")
        connectors = item.get("connectors")
        hints = item.get("secondary_hints")
        if not isinstance(connectors, list) or not connectors:
            raise SemanticsError(f"header_composition.{primary} 缺少 connectors")
        if not isinstance(hints, list) or not hints:
            raise SemanticsError(f"header_composition.{primary} 缺少 secondary_hints")
        cleaned.append({
            "primary_key": primary.strip(),
            "connectors": [str(token).strip() for token in connectors if str(token).strip()],
            "secondary_hints": [str(token).strip() for token in hints if str(token).strip()],
        })
    return cleaned


def _value_decomposition(raw) -> dict:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise SemanticsError("value_decomposition 必须是对象")
    duration = raw.get("duration")
    if duration is None:
        return {}
    if not isinstance(duration, dict):
        raise SemanticsError("value_decomposition.duration 无效")
    patterns = duration.get("storage_patterns")
    if patterns is not None and (
        not isinstance(patterns, list) or not all(isinstance(item, str) and item.strip() for item in patterns)
    ):
        raise SemanticsError("storage_patterns 无效")
    key = duration.get("tail_observation_key")
    if key is not None and not isinstance(key, str):
        raise SemanticsError("tail_observation_key 无效")
    return {
        "duration": {
            "tail_observation_key": (key or "storage_condition").strip() if isinstance(key, str) else "storage_condition",
            "storage_patterns": [item.strip() for item in (patterns or [])],
        }
    }


def _regex_strings(raw, label: str) -> list[str]:
    if not raw:
        return []
    if not isinstance(raw, list) or not all(isinstance(item, str) and item.strip() for item in raw):
        raise SemanticsError(f"{label} 无效")
    import re

    out = []
    for item in raw:
        text = item.strip()
        try:
            re.compile(text)
        except re.error as exc:
            raise SemanticsError(f"{label} 正则无效: {exc}") from exc
        out.append(text)
    return out


def _roles(raw) -> list[dict]:
    if not isinstance(raw, list) or not raw:
        raise SemanticsError("缺少 roles")
    seen: list[str] = []
    owners: dict[str, str] = {}
    cleaned = []
    for role in raw:
        if not isinstance(role, dict):
            raise SemanticsError("角色必须是对象")
        key = role.get("key")
        kind = role.get("kind")
        if not isinstance(key, str) or not key.strip():
            raise SemanticsError("角色缺少 key")
        if kind not in _KINDS:
            raise SemanticsError(f"{key} 的 kind 无效")
        if key in seen:
            raise SemanticsError(f"重复角色 {key}")
        seen.append(key)
        if key not in _ROLES_ALLOWLIST:
            raise SemanticsError(
                f"roles 不允许未知 key「{key}」。六字段与 shelf_life 固定；"
                "生产商/产品编号等请写入 printed_roles 或 segment_roles"
            )
        if key in FIELD_KEYS and kind != "field":
            raise SemanticsError(f"{key} 在 roles 中必须为 kind=field")
        if key == "shelf_life" and kind != "observation":
            raise SemanticsError("shelf_life 在 roles 中必须为 kind=observation")
        aliases = role.get("aliases")
        if not isinstance(aliases, list) or not all(isinstance(item, str) and item.strip() for item in aliases):
            raise SemanticsError(f"{key} 缺少别名")
        prompt = role.get("prompt") if isinstance(role.get("prompt"), str) else ""
        if key in FIELD_KEYS and not prompt.strip():
            raise SemanticsError(f"{key} 缺少标准提示词")
        ambiguous = []
        for item in role.get("ambiguous_aliases") or []:
            if not isinstance(item, dict) or not isinstance(item.get("text"), str) or not item["text"].strip():
                raise SemanticsError(f"{key} 的歧义别名缺少 text")
            if item.get("when") not in {"date", "duration"}:
                raise SemanticsError(f"别名「{item.get('text')}」缺少判断条件")
            else_key = item.get("else_key")
            if else_key is not None and not isinstance(else_key, str):
                raise SemanticsError(f"别名「{item['text']}」的 else_key 无效")
            ambiguous.append({
                "text": item["text"].strip(),
                "when": item["when"],
                "else_key": else_key,
                "else_when": item.get("else_when") if item.get("else_when") in {"date", "duration"} else None,
            })
        names = [item.strip() for item in aliases]
        for text in [*names, *(item["text"] for item in ambiguous)]:
            folded = text.casefold()
            owner = owners.setdefault(folded, key)
            if owner != key:
                raise SemanticsError(f"别名「{text}」同时属于 {owner} 和 {key}")
        cleaned.append({
            "key": key,
            "kind": kind,
            "prompt": prompt.strip(),
            "value_type": role.get("value_type") if isinstance(role.get("value_type"), str) else "",
            "aliases": names,
            "ambiguous_aliases": ambiguous,
        })
    missing = [key for key in FIELD_KEYS if key not in seen]
    if missing:
        raise SemanticsError("缺少字段 " + ", ".join(missing))
    if "shelf_life" not in seen:
        raise SemanticsError("roles 缺少辅助角色 shelf_life（观察位，用于有效期推算）")
    extra = [key for key in seen if key not in _ROLES_ALLOWLIST]
    if extra:
        raise SemanticsError("roles 含未允许的 key: " + ", ".join(extra))
    known = set(seen)
    for role in cleaned:
        for item in role["ambiguous_aliases"]:
            if item["else_key"] and item["else_key"] not in known:
                raise SemanticsError(f"歧义别名指向未知角色 {item['else_key']}")
    return cleaned


def _units(raw) -> dict:
    if not isinstance(raw, dict):
        raise SemanticsError("缺少 units")
    mass = raw.get("mass")
    if not isinstance(mass, list) or not mass:
        raise SemanticsError("缺少质量单位")
    cleaned = []
    for item in mass:
        if not isinstance(item, dict) or not isinstance(item.get("text"), str) or not item["text"].strip():
            raise SemanticsError("质量单位必须包含 text 和 canonical")
        canonical = item.get("canonical")
        if canonical not in _CANONICAL_MASS:
            raise SemanticsError(f"未实现的质量单位口径 {canonical}")
        cleaned.append({"text": item["text"].strip(), "canonical": canonical})
    return {
        "mass": cleaned,
        "volume": _strings(raw.get("volume") or [], "volume"),
        "count": _strings(raw.get("count") or [], "count"),
    }


def _policy(raw) -> dict:
    if not isinstance(raw, dict):
        raise SemanticsError("缺少 date_policy")
    endpoint = raw.get("endpoint")
    subtract = raw.get("subtract_day")
    if endpoint not in {"inclusive", "exclusive"}:
        raise SemanticsError("date_policy.endpoint 无效")
    if not isinstance(subtract, bool):
        raise SemanticsError("date_policy.subtract_day 必须是布尔值")
    if endpoint == "inclusive" and subtract:
        raise SemanticsError("inclusive 口径不能同时减一天")
    if endpoint == "exclusive" and not subtract:
        raise SemanticsError("exclusive 口径必须减一天")
    if raw.get("month_end") != "clip":
        raise SemanticsError("未实现的月末口径")
    default_start = raw.get("default_start")
    if default_start not in {"production_date", None}:
        raise SemanticsError("未实现的起算口径")
    if not isinstance(raw.get("confirmed"), bool):
        raise SemanticsError("date_policy.confirmed 必须是布尔值")
    units = raw.get("duration_units")
    if not isinstance(units, list) or not units:
        raise SemanticsError("缺少 duration_units")
    cleaned = []
    for item in units:
        if not isinstance(item, dict) or item.get("unit") not in {"day", "month", "year"}:
            raise SemanticsError("duration_units 无效")
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            raise SemanticsError("duration_units 无效")
        cleaned.append({"text": text.strip(), "unit": item["unit"]})
    return {
        "confirmed": raw["confirmed"],
        "endpoint": endpoint,
        "subtract_day": subtract,
        "month_end": "clip",
        "default_start": default_start,
        "other_starts": _strings(raw.get("other_starts") or [], "other_starts"),
        "duration_units": cleaned,
    }


def _strings(raw, label: str) -> list[str]:
    if not isinstance(raw, list) or not all(isinstance(item, str) and item.strip() for item in raw):
        raise SemanticsError(f"{label} 无效")
    return [item.strip() for item in raw]
