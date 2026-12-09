import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mie.recognition import _join_line, _value_after, _find_anchors, norm_date
from mie.recognition import norm_batch, _classify_weight, norm_name
from mie.recognition.spatial import LabelSpatialLayout, pick_column_value

TASK = ROOT / "data/tasks/87491fb7-c4fc-4386-95a3-6d6dd199519a"
ocr = json.loads(next(TASK.glob("OCR-*.json")).read_text(encoding="utf-8"))
doc = next(d for d in ocr["payload"]["documents"])
blocks = doc["blocks"]
bounds = (0.0, 0.0, 959.0, 1056.0)
layout = LabelSpatialLayout.from_blocks(blocks, label_bounds=bounds)
by_id = {b["block_id"]: b for b in layout.prepared}

for i, row in enumerate(layout.rows):
    texts = [(b["block_id"], b.get("text", "")[:20]) for b in row]
    if any("生产" in t or "保质" in t or "2027" in t or "2026" in t for _, t in texts):
        print("layout row", i, texts)

for label, bid in [("prod", "L-001:r1:B10"), ("exp", "L-001:r1:B14")]:
    anchor = [by_id[bid]]
    pick = layout.value_after_anchor_in_row(
        anchor,
        join_line=_join_line,
        value_after=_value_after,
        find_anchors=_find_anchors,
    )
    print(label, "pick", pick)
    row = layout.blocks_in_same_row(anchor)
    ri = layout.row_index(bid)
    col = pick_column_value(
        layout,
        "production_date" if label == "prod" else "expiry_date",
        anchor,
        ri or 0,
        join_line=_join_line,
        norm_date=norm_date,
        norm_batch=norm_batch,
        classify_weight=_classify_weight,
        norm_name=norm_name,
        find_anchors=_find_anchors,
    )
    print("  column_pick", col)
    print("  row_index", ri)
    print("  row ids", [b["block_id"] for b in row])
    for b in row:
        t = b.get("text", "")
        print("   ", b["block_id"], t, "date?", norm_date(t))