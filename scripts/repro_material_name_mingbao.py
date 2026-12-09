#!/usr/bin/env python3
"""Repro: 茗宝标签 品名桑椹（干） 不应被邻列产品编号覆盖。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TASK = ROOT / "data" / "tasks" / "07a8e3b2-b426-4c48-86a1-ddd931e1efe4"


def main() -> int:
    ocr = json.loads(next(TASK.glob("OCR-*.json")).read_text(encoding="utf-8"))
    crop = json.loads(next(TASK.glob("CROP-*.json")).read_text(encoding="utf-8"))
    doc = next(d for d in ocr["payload"]["documents"] if d["label_id"] == "L-001")
    blocks = doc["blocks"]
    bounds = (0.0, 0.0, 1.0, 1.0)
    for label in crop["payload"]["labels"]:
        if label.get("label_id") == "L-001":
            w, h = label["roi_size_px"]
            bounds = (0.0, 0.0, float(w), float(h))
            break

    from mie.recognition import extract_fields, project_expiry
    from mie.semantics import reload, default_path

    reload(default_path())

    cands = extract_fields(blocks, engine="PaddleOCR", label_bounds=bounds)
    picked = [
        c
        for c in cands
        if c.get("key") == "material_name"
        and c.get("role_basis") in {"ANCHOR_SAME_LINE", "ANCHOR_NEXT_LINE", "LAYOUT_CONTEXT"}
        and c.get("value")
    ]
    for c in picked:
        print("candidate", c.get("value_raw"), c.get("role_basis"), c.get("layout_pairing_reason"))

    bad = [c for c in picked if "产品编号" in (c.get("value_raw") or "")]
    if bad:
        print("FAIL: material_name contains 产品编号")
        return 1
    good = [c for c in picked if "桑椹" in (c.get("value_raw") or "")]
    if not good:
        print("FAIL: expected 桑椹 in material_name")
        return 1
    print("OK: material_name is", good[0].get("value_raw"))

    expiry = [
        c
        for c in cands
        if c.get("key") == "expiry_date" and c.get("value") and c.get("role_basis") in {"ANCHOR_SAME_LINE", "ANCHOR_NEXT_LINE"}
    ]
    if not expiry or expiry[0].get("value") != "2027-09-25":
        print("FAIL: expiry_date should be OCR 2027-09-25, got", expiry)
        return 1
    added, status = project_expiry(cands)
    if added and added.get("role_basis") == "EXPIRY_COMPUTED" and added.get("value") != expiry[0].get("value"):
        print("FAIL: project_expiry overrode printed expiry with", added.get("value"))
        return 1
    print("OK: expiry_date is", expiry[0].get("value"), "project", status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())