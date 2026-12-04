from __future__ import annotations

import json
from pathlib import Path

from mie.config import RESOURCES


def load_resource(name: str) -> dict:
    return json.loads((RESOURCES / name).read_text(encoding="utf-8"))


def business_profile(business_type: str) -> dict:
    if business_type == "receiving_verification":
        return load_resource("receiving_demo.json")
    return load_resource("preparation_demo.json")


def frozen_profile(business_type: str, settings) -> dict:
    business = business_profile(business_type)
    return {
        "profile_version": business.get("policy_version"),
        "pipeline_versions": {
            "quality": load_resource("quality_profile.json")["version"],
            "geometry": load_resource("geometry_profile.json")["version"],
            "templates": load_resource("templates.json")["bundle_version"],
            "detector": settings.detector_manifest.name,
        },
        "business": business,
        "quality_profile": load_resource("quality_profile.json"),
        "geometry_profile": load_resource("geometry_profile.json"),
        "templates": load_resource("templates.json"),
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
            "vlm_base_url": settings.vlm_base_url,
            "vlm_model": settings.vlm_model,
        },
    }
