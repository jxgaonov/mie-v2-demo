"""字段语义配置。

叫法、别名、单位和日期口径放在配置里。坐标配对、角色确认、冲突裁定和日期换算在 recognition。
校验通过后才切换当前规则；失败时保持上一份有效配置。
"""

from __future__ import annotations

import json
from pathlib import Path

from mie.domain.common import FIELD_KEYS, digest_of


SCHEMA_VERSION = 1
_KINDS = {"field", "observation", "exclude", "boundary"}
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
    body = {
        "schema_version": SCHEMA_VERSION,
        "rules_version": version.strip(),
        "roles": roles,
        "units": _units(data.get("units")),
        "date_policy": _policy(data.get("date_policy")),
        "organization_hints": _strings(data.get("organization_hints") or [], "organization_hints"),
        "name_rejects": _strings(data.get("name_rejects") or [], "name_rejects"),
        "title_context": _strings(data.get("title_context") or [], "title_context"),
    }
    body["digest"] = digest_of(body)
    return body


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
