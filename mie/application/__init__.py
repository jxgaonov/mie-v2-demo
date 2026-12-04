from __future__ import annotations

import json
from pathlib import Path

from mie.adapters.layout import layout_snapshot
from mie.config import Settings


def _read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def business_profile(business_type: str, settings=None) -> dict:
    settings = settings or Settings.from_env()
    path = settings.receiving_profile if business_type == "receiving_verification" else settings.preparation_profile
    return _read_json(path)


def frozen_profile(business_type: str, settings) -> dict:
    business = business_profile(business_type, settings)
    quality = _read_json(settings.quality_profile)
    geometry = _read_json(settings.geometry_profile)
    layout = layout_snapshot(settings)
    return {
        "profile_version": business.get("policy_version"),
        "pipeline_versions": {
            "quality": quality["version"],
            "geometry": geometry["version"],
            "layout": layout.get("release_id"),
            "detector": settings.detector_manifest.name,
        },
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
            "ocr_device": settings.ocr_device,
            "ocr_base_url": settings.ocr_base_url,
            "ocr_signature": settings.ocr_signature,
            "vlm_base_url": settings.vlm_base_url,
            "vlm_model": settings.vlm_model,
            "layout_mode": settings.layout_mode,
            "uie_base_url": settings.uie_base_url,
        },
    }
