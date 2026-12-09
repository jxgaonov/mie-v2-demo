import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TASK = ROOT / "data/tasks/87491fb7-c4fc-4386-95a3-6d6dd199519a"


def main():
    ocr = json.loads(next(TASK.glob("OCR-*.json")).read_text(encoding="utf-8"))
    crop = json.loads(next(TASK.glob("CROP-*.json")).read_text(encoding="utf-8"))
    doc = next(d for d in ocr["payload"]["documents"])
    blocks = doc["blocks"]
    bounds = (0, 0, 1.0, 1.0)
    for label in crop["payload"]["labels"]:
        if label.get("label_id") == doc.get("label_id"):
            w, h = label["roi_size_px"]
            bounds = (0.0, 0.0, float(w), float(h))
    print("bounds", bounds)
    for b in sorted(blocks, key=lambda x: (x.get("polygon_raw") or [[0, 0]])[0][1]):
        poly = b.get("polygon_raw") or [[0, 0]]
        y, x = poly[0][1], poly[0][0]
        if 700 < y < 850:
            print(f"{b.get('block_id'):20} x={x:6.0f} y={y:6.0f} {(b.get('text') or '')!r}")

    from mie.recognition import extract_fields
    from mie.evidence import resolve_fields
    from mie.domain.common import FIELD_KEYS
    from mie.semantics import reload, default_path, current
    from mie.recognition.supplier_resolution import apply_supplier_resolution

    reload(default_path())
    found = extract_fields(blocks, engine="PaddleOCR", label_bounds=bounds)
    for key in ("expiry_date", "production_date", "supplier", "batch_no", "manufacturer"):
        rows = [c for c in found if c.get("key") == key]
        print(f"\n== extract {key} ==")
        for c in rows:
            print(c.get("value"), c.get("value_raw"), c.get("role_basis"), c.get("reject_reason"), c.get("layout_pairing_reason"))
    print("\n== all with 曼氏 or 2027 ==")
    for c in found:
        raw = str(c.get("value_raw") or "")
        if "曼氏" in raw or "2027" in raw or "6263" in raw:
            print(c)

    merged = apply_supplier_resolution(found, {"promote_observation_to_field": True, "accept_printed_roles": ["supplier", "manufacturer"]})
    resolved = {
        i["key"]: i
        for i in resolve_fields(merged, required_keys=list(FIELD_KEYS), ocr_blocks=blocks, field_rules=current())
    }
    for key in ("expiry_date", "production_date", "supplier"):
        f = resolved.get(key) or {}
        print(f"\n== resolved {key} ==", f.get("status"), f.get("value"), f.get("reason"))


if __name__ == "__main__":
    main()