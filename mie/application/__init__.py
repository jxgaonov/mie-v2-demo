from __future__ import annotations

import json
from pathlib import Path

from mie.adapters.layout import layout_snapshot
from mie.config import Settings
from mie.domain.common import FIELD_KEYS
from mie.semantics import snapshot as semantics_snapshot


def _read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def business_profile(business_type: str, settings=None) -> dict:
    settings = settings or Settings.from_env()
    path = settings.receiving_profile if business_type == "receiving_verification" else settings.preparation_profile
    return _read_json(path)


def validate_fallback_fields(raw) -> list[str]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("recognition_fallback_fields 不能为空")
    seen = []
    for key in raw:
        if key not in FIELD_KEYS:
            raise ValueError(f"未知补读字段 {key}")
        if key not in seen:
            seen.append(key)
    return seen


def fallback_fields_of(business: dict) -> list[str]:
    """旧快照没有补读清单时，沿用当时的订单必核字段。"""
    raw = business.get("recognition_fallback_fields")
    if raw is None:
        raw = business.get("required_supplier_fields") or ["material_name", "batch_no"]
    seen = []
    for key in raw or []:
        if key in FIELD_KEYS and key not in seen:
            seen.append(key)
    return seen or ["material_name", "batch_no"]


def frozen_profile(business_type: str, settings) -> dict:
    business = dict(business_profile(business_type, settings))
    raw = business.get("recognition_fallback_fields")
    if raw is None:
        raw = business.get("required_supplier_fields") or ["material_name", "batch_no"]
    business["recognition_fallback_fields"] = validate_fallback_fields(list(raw))
    quality = _read_json(settings.quality_profile)
    geometry = _read_json(settings.geometry_profile)
    layout = layout_snapshot(settings)
    semantics = semantics_snapshot()
    return {
        "profile_version": business.get("policy_version"),
        "pipeline_versions": {
            "quality": quality["version"],
            "geometry": geometry["version"],
            "layout": layout.get("release_id"),
            "detector": settings.detector_manifest.name,
            "field_semantics": semantics.get("rules_version"),
        },
        "field_semantics": semantics,
        "business": business,
        "quality_profile": quality,
        "geometry_profile": geometry,
        "layout": layout,
        "server": {
            "server_budget_ms": settings.server_budget_ms,
            "vlm_hard_limit_ms": settings.vlm_hard_limit_ms,
            "commit_reserve_ms": settings.commit_reserve_ms,
            "enable_vlm_crop": settings.enable_vlm_crop,
            "enable_vlm_fallback_server": settings.enable_vlm_fallback_server,
            "enable_parseq": settings.enable_parseq,
            "enable_supplier_role_scoring": settings.enable_supplier_role_scoring,
            "detect_input": settings.detect_input,
            "detect_score": settings.detect_score,
            "work_long_side": settings.work_long_side,
            "prompt_version": settings.prompt_version,
            "ocr_strong_fallback": bool(getattr(settings, "ocr_strong_fallback", True)),
            "ocr_device": settings.ocr_device,
            "ocr_base_url": settings.ocr_base_url,
            "ocr_signature": settings.ocr_signature,
            "ocr_http_jpeg_quality": settings.ocr_http_jpeg_quality,
            "ocr_http_transport": settings.ocr_http_transport,
            "vlm_base_url": settings.vlm_base_url,
            "vlm_model": settings.vlm_model,
            "layout_mode": settings.layout_mode,
            "uie_base_url": settings.uie_base_url,
            "parseq_base_url": settings.parseq_base_url,
        },
    }
