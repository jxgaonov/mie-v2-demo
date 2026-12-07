import json
import time

import numpy as np

from mie.adapters import _accept_vlm_fields, _vlm_payload
from mie.adapters.vlm_prompt import CURRENT_VERSION, LEGACY_VERSION, comparison_record
from mie.application.stages import reread_vlm_clues
from mie.config import Settings


def _spec(**extra):
    body = {
        "prompt_version": CURRENT_VERSION,
        "requested_fields": ["batch_no", "material_name", "net_weight", "expiry_date", "supplier", "production_date"],
        "image_width": 240,
        "image_height": 180,
        "ocr_blocks": [],
        "candidates": [],
    }
    body.update(extra)
    return body


def _block(block_id, text, box, line_id=0):
    x, y, w, h = box
    return {
        "block_id": block_id,
        "line_id": line_id,
        "text": text,
        "polygon_roi": [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
    }


def _field(key, value, quote, box, **extra):
    x, y, w, h = box
    item = {
        "key": key,
        "value_raw": value,
        "evidence_quote": quote,
        "polygon_roi": [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
        "role_basis": "ANCHOR_SAME_LINE",
    }
    item.update(extra)
    return item


def test_prompt_injects_only_requested_definitions_and_keeps_legacy():
    settings = Settings(prompt_version=CURRENT_VERSION, vlm_model="qwen2.5vl:7b")
    payload = _vlm_payload(settings, {
        "requested_fields": ["batch_no"],
        "image_width": 200,
        "image_height": 80,
        "ocr_blocks": [_block("B1", "生产批号：00-A24", (18, 40, 160, 24), 2)],
        "candidates": [{"key": "material_name", "value_raw": "佛手"}],
        "expected": {"allowed_batch_nos": ["00123"]},
        "image_base64": "abc",
    })
    assert payload["temperature"] == 0
    assert len(payload["messages"]) == 1
    body = json.loads(payload["messages"][0]["content"][0]["text"])
    assert body["prompt_version"] == CURRENT_VERSION
    assert list(body["field_definitions"]) == ["batch_no"]
    assert "订单号、物料编码" in body["field_definitions"]["batch_no"]
    assert body["response_schema"]["fields"][0]["key"] == "batch_no"
    assert len(body["response_schema"]["fields"][0]["polygon_roi"]) == 4
    assert body["ocr_blocks"][0]["line_id"] == 2
    assert "expected" not in body
    assert "00123" not in payload["messages"][0]["content"][0]["text"]

    legacy = _vlm_payload(settings, {"prompt_version": LEGACY_VERSION, "requested_fields": ["batch_no"]})
    old = json.loads(legacy["messages"][0]["content"][0]["text"])
    assert old["prompt_version"] == LEGACY_VERSION
    assert "field_definitions" not in old
    assert "只根据当前供应商安全区域" in old["instruction"]
    missing = _vlm_payload(Settings(prompt_version=""), {"prompt_version": None, "requested_fields": ["batch_no"]})
    assert json.loads(missing["messages"][0]["content"][0]["text"])["prompt_version"] == LEGACY_VERSION


def test_strict_acceptance_keeps_real_batch_and_rejects_lookalikes():
    blocks = [
        _block("B1", "订单号：00123", (10, 10, 140, 20), 0),
        _block("B2", "生产批号：", (10, 40, 70, 20), 1),
        _block("B3", "0024", (84, 40, 50, 20), 1),
        _block("B4", "品名：佛手", (10, 70, 120, 20), 2),
        _block("B5", "产地：四川", (140, 70, 80, 20), 2),
        _block("B6", "净重：10kg", (10, 100, 90, 20), 3),
        _block("B7", "毛重：12kg", (110, 100, 90, 20), 3),
        _block("B8", "有效期至：2027-01-01", (10, 130, 180, 20), 4),
        _block("B9", "保质期：12个月", (10, 156, 140, 18), 5),
        _block("B10", "供应商：甲公司", (10, 130, 100, 18), 6),
        _block("B11", "生产商：乙工厂", (140, 130, 90, 18), 6),
    ]
    spec = _spec(ocr_blocks=blocks)
    accepted, notes = _accept_vlm_fields([
        _field("batch_no", "0024", "生产批号：0024", (10, 40, 124, 20)),
        _field("batch_no", "024", "生产批号：0024", (10, 40, 124, 20)),
    ], spec)
    assert accepted == []
    assert notes[0]["code"] == "VLM_FIELD_AMBIGUOUS"

    accepted, notes = _accept_vlm_fields(
        [_field("batch_no", "024", "生产批号：0024", (10, 40, 124, 20))],
        spec,
    )
    assert accepted == []
    assert notes[0]["code"] == "VLM_QUOTE_MISMATCH"
    accepted, notes = _accept_vlm_fields([
        _field("batch_no", "00123", "订单号：00123", (10, 10, 140, 20)),
        _field("material_name", "四川", "产地：四川", (140, 70, 80, 20)),
        _field("net_weight", "12kg", "毛重：12kg", (110, 100, 90, 20)),
        _field("expiry_date", "12个月", "保质期：12个月", (10, 156, 140, 18)),
        _field("supplier", "乙工厂", "生产商：乙工厂", (140, 130, 90, 18)),
        {"key": "phone", "value_raw": "123", "evidence_quote": "电话：123", "polygon_roi": [[1, 1], [8, 1], [8, 8], [1, 8]]},
        "bad",
    ], spec)
    assert accepted == []
    assert {note["code"] for note in notes} >= {"VLM_ROLE_UNCONFIRMED", "VLM_FIELD_REJECTED"}

    accepted, notes = _accept_vlm_fields([
        _field("batch_no", "0024", "生产批号：0024", (10, 40, 124, 20)),
        _field("material_name", "佛手", "品名：佛手", (10, 70, 120, 20)),
        _field("net_weight", "10kg", "净重：10kg", (10, 100, 90, 20)),
        _field("expiry_date", "2027-01-01", "有效期至：2027-01-01", (10, 130, 180, 20)),
        _field("supplier", "甲公司", "供应商：甲公司", (10, 130, 100, 18)),
    ], spec)
    assert notes == []
    by_key = {item["key"]: item for item in accepted}
    assert by_key["batch_no"]["value_raw"] == "0024"
    assert by_key["batch_no"]["block_ids"] == ["B2", "B3"]
    assert by_key["batch_no"]["role_basis"] == "ANCHOR_SAME_LINE"
    assert by_key["material_name"]["value_raw"] == "佛手"
    assert by_key["net_weight"]["role_basis"] == "ANCHOR_SAME_LINE"
    assert by_key["expiry_date"]["value_raw"] == "2027-01-01"
    assert by_key["supplier"]["value_raw"] == "甲公司"


def test_same_text_in_another_region_cannot_support_the_quote():
    spec = _spec(
        requested_fields=["material_name"],
        ocr_blocks=[_block("B1", "品名：佛手", (10, 10, 100, 20))],
    )
    accepted, notes = _accept_vlm_fields(
        [_field("material_name", "佛手", "品名：佛手", (10, 120, 100, 20))],
        spec,
    )
    assert accepted == []
    assert notes[0]["code"] == "VLM_QUOTE_REGION"


def test_title_without_prefix_uses_existing_layout_clue():
    spec = _spec(
        requested_fields=["material_name"],
        ocr_blocks=[_block("B1", "佛手", (20, 16, 80, 24))],
        candidates=[{"key": "material_name", "value_raw": "佛手", "role_basis": "TITLE_CLUE"}],
    )
    accepted, notes = _accept_vlm_fields(
        [_field("material_name", "佛手", "佛手", (20, 16, 80, 24), role_basis="LAYOUT_CONTEXT")],
        spec,
    )
    assert notes == []
    assert accepted[0]["role_basis"] == "LAYOUT_CONTEXT"
    bare = _spec(requested_fields=["material_name"], ocr_blocks=[_block("B1", "佛手", (20, 16, 80, 24))])
    accepted, notes = _accept_vlm_fields([_field("material_name", "佛手", "佛手", (20, 16, 80, 24))], bare)
    assert accepted == []
    assert notes[0]["code"] == "VLM_ROLE_UNCONFIRMED"


def test_occluded_polygon_and_illegal_quad_are_rejected():
    quad = [[10, 10], [80, 10], [80, 30], [10, 30]]
    spec = _spec(
        requested_fields=["batch_no"],
        ocr_blocks=[_block("B1", "批号：00-A24", (10, 10, 70, 20))],
        roi_to_raw=[1, 0, 0, 0, 1, 0, 0, 0, 1],
        occluded_regions=[{"outer": [[0, 0], [100, 0], [100, 40], [0, 40]]}],
    )
    accepted, notes = _accept_vlm_fields(
        [_field("batch_no", "00-A24", "批号：00-A24", (10, 10, 70, 20))],
        spec,
    )
    assert accepted == []
    assert notes[0]["code"] == "VLM_OCCLUDED"
    accepted, notes = _accept_vlm_fields(
        [{"key": "batch_no", "value_raw": "00-A24", "evidence_quote": "批号：00-A24", "polygon_roi": [quad[0], quad[2], quad[1], quad[3]]}],
        _spec(requested_fields=["batch_no"], ocr_blocks=[_block("B1", "批号：00-A24", (10, 10, 70, 20))]),
    )
    assert accepted == []
    assert notes[0]["code"] == "VLM_FIELD_REJECTED"


def test_legacy_parser_still_accepts_a_batch_substring():
    spec = {
        "prompt_version": LEGACY_VERSION,
        "acceptance": "legacy",
        "requested_fields": ["batch_no"],
        "image_width": 80,
        "image_height": 40,
        "ocr_blocks": [_block("B1", "批号：0024", (4, 4, 60, 16))],
    }
    accepted, _notes = _accept_vlm_fields(
        [_field("batch_no", "024", "批号：0024", (4, 4, 60, 16))],
        spec,
    )
    assert accepted[0]["value_raw"] == "024"
    strict, notes = _accept_vlm_fields(
        [_field("batch_no", "024", "批号：0024", (4, 4, 60, 16))],
        {**spec, "prompt_version": CURRENT_VERSION, "acceptance": "strict"},
    )
    assert strict == []
    assert notes[0]["code"] == "VLM_QUOTE_MISMATCH"


def test_region_reread_confirms_denies_and_stops_when_the_budget_is_gone():
    roi = np.zeros((40, 80, 3), np.uint8)
    clues = [
        {"key": "batch_no", "value_raw": "00-A24", "polygon_roi": [[4, 4], [36, 4], [36, 16], [4, 16]], "label_id": "L", "evidence_quote": "批号：00-A24"},
        {"key": "material_name", "value_raw": "佛手", "polygon_roi": [[4, 8], [30, 8], [30, 18], [4, 18]], "label_id": "L", "evidence_quote": "品名：佛手"},
    ]

    class Reader:
        backend = "paddleocr"

        def __init__(self):
            self.calls = 0

        def read(self, image, sha, transform):
            self.calls += 1
            return [{"text": "批号：00-A24 品名：佛手", "confidence": 0.9}], []

    reader = Reader()
    promoted, pending, elapsed = reread_vlm_clues(roi, [1, 0, 0, 0, 1, 0, 0, 0, 1], clues, reader, "sha", deadline=time.perf_counter() + 5)
    assert reader.calls == 1
    assert {item["key"] for item in promoted} == {"batch_no", "material_name"}
    assert pending == []
    assert elapsed is not None
    assert all(item["localize_source"] == "Qwen2.5-VL" for item in promoted)

    class Deny(Reader):
        def read(self, image, sha, transform):
            self.calls += 1
            return [{"text": "看不清", "confidence": 0.2}], []

    denied = Deny()
    promoted, pending, _elapsed = reread_vlm_clues(roi, None, clues[:1], denied, "sha", deadline=time.perf_counter() + 5)
    assert promoted == []
    assert pending[0]["key"] == "batch_no"
    promoted, pending, elapsed = reread_vlm_clues(roi, None, clues[:1], denied, "sha", deadline=time.perf_counter() - 1)
    assert promoted == []
    assert elapsed is None
    assert denied.calls == 1


def test_comparison_record_marks_held_out_metrics_pending():
    record = comparison_record()
    assert set(record["groups"]) == {"A", "B", "C"}
    assert record["groups"]["A"]["acceptance"] == "legacy"
    assert record["groups"]["B"]["prompt_version"] == CURRENT_VERSION
    assert record["groups"]["C"]["acceptance"] == "strict"
    assert record["held_out"] == "待测"
    assert record["groups"]["C"]["metrics"]["correct_reads"]["status"] == "待测"
    assert record["groups"]["C"]["metrics"]["false_auto_pass"]["count"] is None
