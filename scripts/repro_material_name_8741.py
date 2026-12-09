#!/usr/bin/env python3
"""Repro: IMG-8741f776 material_name should be 佛手, not phantom OCR LH-5-02."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TASK = ROOT / "data" / "tasks" / "1f94b2d3-f7a1-4dd8-b84f-1676a3c04d2a"
OCR_JSON = next(TASK.glob("OCR-*.json"))
CROP_JSON = next(TASK.glob("CROP-*.json"))


def label_bounds_from_crop(payload: dict) -> tuple[float, float, float, float]:
    for label in payload.get("labels") or []:
        if label.get("label_id") != "L-001":
            continue
        w, h = label.get("roi_size_px") or (1, 1)
        return (0.0, 0.0, float(w), float(h))
    return (0.0, 0.0, 1.0, 1.0)


def main() -> int:
    ocr = json.loads(OCR_JSON.read_text(encoding="utf-8"))
    crop = json.loads(CROP_JSON.read_text(encoding="utf-8"))
    doc = next(d for d in ocr["payload"]["documents"] if d["label_id"] == "L-001")
    blocks = doc["blocks"]
    bounds = label_bounds_from_crop(crop["payload"])

    phantom = [b for b in blocks if b.get("text") == "LH-5-02"]
    anchor = [b for b in blocks if "产品名称" in (b.get("text") or "")]

    from mie.recognition import candidates_from_uie, extract_fields, serialize_ocr

    cands = extract_fields(blocks, engine="PaddleOCR", label_bounds=bounds)
    content, char_map = serialize_ocr(blocks)
    phantom_start = content.find("LH-5-02")
    uie_phantom = candidates_from_uie(
        content,
        char_map,
        [{"key": "material_name", "text": "LH-5-02", "start": phantom_start, "end": phantom_start + 7, "probability": 0.95}],
        blocks,
    )
    if any(c.get("value_raw") == "LH-5-02" and c.get("role_basis") == "UIE_ROLE_CONFIRMED" for c in uie_phantom):
        print("FAIL: UIE adopted phantom LH-5-02")
        return 1
    picked = [c for c in cands if c.get("key") == "material_name" and c.get("role_basis") in {
        "ANCHOR_SAME_LINE",
        "ANCHOR_NEXT_LINE",
        "UIE_ROLE_CONFIRMED",
    }]

    print("bounds", bounds)
    print("phantom_blocks", len(phantom), phantom[0]["block_id"] if phantom else None)
    print("anchor_blocks", anchor[0]["text"] if anchor else None)
    # material_name candidates with reliable role
    for c in picked:
        print(
            "candidate",
            c.get("value_raw"),
            c.get("role_basis"),
            c.get("layout_pairing_reason"),
            c.get("block_ids"),
        )

    bad = [c for c in picked if c.get("value_raw") == "LH-5-02"]
    if bad:
        print("FAIL: material_name is LH-5-02 (OCR phantom at crop right edge)")
        return 1
    good = [c for c in picked if c.get("value") and "佛手" in (c.get("value_raw") or "")]
    if not good:
        print("FAIL: expected 佛手 in material_name candidates")
        return 1
    print("OK: material_name includes 佛手")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())