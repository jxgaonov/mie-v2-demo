"""六字段锚词、拒绝归属和 UIE 补证。对照字段方案与分流方案。"""

from __future__ import annotations

import pytest

from mie.application.stages import _extract_for_route
from mie.domain.common import FIELD_KEYS
from mie.evidence import resolve_fields
from mie.recognition import extract_fields


def _box(x, y, w=180, h=28):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def _block(block_id, text, x, y, w=220, confidence=0.96):
    return {
        "block_id": block_id,
        "text": text,
        "confidence": confidence,
        "polygon_raw": _box(x, y, w),
        "line_id": y,
        "column_id": 0,
    }


def _by_key(found):
    grouped = {}
    for item in found:
        grouped.setdefault(item["key"], []).append(item)
    return grouped


def _resolved(found, keys=None):
    return {
        item["key"]: item
        for item in resolve_fields(found, required_keys=keys or list(FIELD_KEYS))
    }


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("净含量：7.5kg", "7.5kg"),
        ("净含量 7500 克", "7500g"),
    ],
)
def test_net_content_mass_maps_to_net_weight(text, value):
    found = extract_fields([_block("B1", text, 0, 10)], engine="rule-kie", label_bounds=(0, 0, 400, 300))
    weight = _by_key(found)["net_weight"][0]
    assert weight["value"] == value
    assert "净含量" not in (weight["value_raw"] or "")
    assert weight["polygon_raw"]
    resolved = _resolved(found)
    assert resolved["net_weight"]["status"] == "RECOGNIZED"
    assert resolved["net_weight"]["value"] == value


@pytest.mark.parametrize("text", ["净含量：500mL", "净含量：24袋", "毛重：8kg"])
def test_non_mass_quantity_does_not_fill_net_weight(text):
    found = extract_fields([_block("B1", text, 0, 10)], engine="rule-kie", label_bounds=(0, 0, 400, 300))
    resolved = _resolved(found)
    assert resolved["net_weight"]["status"] == "NOT_FOUND"
    assert resolved["net_weight"]["value"] is None
    if text.startswith("毛重"):
        assert _by_key(found)["gross_weight"][0]["role_basis"] == "OBSERVATION_GROSS_WEIGHT"
    else:
        assert resolved["net_weight"]["reason"] == "FORMAT_INVALID"
        assert resolved["net_weight"]["candidates"][0]["value"] is None


def test_spaced_prefix_keeps_the_value_separators():
    found = extract_fields(
        [_block("B1", "品   名：佛手", 0, 8), _block("B2", "生产者：甲公司", 0, 48)],
        engine="PaddleOCR",
        label_bounds=(0, 0, 400, 300),
    )
    by_key = _by_key(found)
    assert by_key["material_name"][0]["value"] == "佛手"
    assert by_key["material_name"][0]["role_basis"] == "ANCHOR_SAME_LINE"
    assert "supplier" not in by_key
    assert by_key["manufacturer"][0]["role_basis"] == "OBSERVATION_MANUFACTURER"


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("生产批号：B20261207", "B20261207"),
        ("生产批次号：A-024", "A-024"),
    ],
)
def test_full_batch_anchor_keeps_complete_token(text, value):
    found = extract_fields([_block("B1", text, 0, 40)], engine="rule-kie", label_bounds=(0, 0, 400, 300))
    batch = _by_key(found)["batch_no"][0]
    assert batch["value"] == value
    assert batch["value_raw"] == value
    names = [item for item in found if item["key"] == "material_name" and item["value_raw"] == text]
    assert names == []


def test_empty_batch_anchor_does_not_bind_phone_on_next_line():
    blocks = [
        _block("B1", "生产批号：", 0, 40),
        _block("B2", "电话：0311-84906855", 0, 74),
    ]
    found = extract_fields(blocks, engine="rule-kie", label_bounds=(0, 0, 400, 300))
    resolved = _resolved(found)
    assert resolved["batch_no"]["value"] is None
    assert resolved["batch_no"]["status"] == "NOT_FOUND"
    assert resolved["batch_no"]["reason"] == "VALUE_MISSING"
    assert resolved["batch_no"]["candidates"][0]["polygon_raw"] == blocks[0]["polygon_raw"]
    assert all("84906855" not in (item.get("value") or "") for item in found)
    assert all(item["key"] != "material_name" or "生产批号" not in (item.get("value_raw") or "") for item in found)
    background = [item for item in found if "84906855" in (item.get("value_raw") or "")]
    assert background
    assert background[0]["key"] != "batch_no"
    assert str(background[0]["role_basis"]).startswith("DIAGNOSTIC")


def test_split_batch_anchor_and_value_keep_both_blocks():
    blocks = [
        _block("B1", "生产批号：", 0, 40, w=120),
        _block("B2", "B20261207", 130, 40, w=140),
    ]
    found = extract_fields(blocks, engine="rule-kie", label_bounds=(0, 0, 400, 300))
    batch = _by_key(found)["batch_no"][0]
    assert batch["value"] == "B20261207"
    assert set(batch["block_ids"]) == {"B1", "B2"}


def test_shelf_life_and_manufacturer_stay_observations():
    blocks = [
        _block("B1", "保质期：12个月", 0, 10),
        _block("B2", "生产商：某公司", 0, 50),
        _block("B3", "有效期至：2027-03-01", 0, 90),
        _block("B4", "供应商：甲公司", 0, 130),
    ]
    found = extract_fields(blocks, engine="rule-kie", label_bounds=(0, 0, 400, 300))
    grouped = _by_key(found)
    assert grouped["shelf_life"][0]["role_basis"] == "OBSERVATION_SHELF_LIFE"
    assert grouped["manufacturer"][0]["role_basis"] == "OBSERVATION_MANUFACTURER"
    resolved = _resolved(found)
    assert resolved["expiry_date"]["value"] == "2027-03-01"
    assert resolved["supplier"]["value"] == "甲公司"
    assert "12个月" not in (resolved["expiry_date"]["value"] or "")
    assert resolved["supplier"]["value"] != "某公司"


def test_screenshot_sample_adopts_name_and_net_weight_only():
    blocks = [
        _block("B1", "品名：雪梨(干)", 0, 8, w=200),
        _block("B2", "净含量：7.5kg", 0, 48, w=200),
        _block("B3", "生产批号：", 0, 88, w=160),
    ]
    found = extract_fields(blocks, engine="rule-kie", label_bounds=(0, 0, 400, 360))
    resolved = _resolved(found)
    assert resolved["material_name"]["status"] == "RECOGNIZED"
    assert resolved["material_name"]["value"] == "雪梨(干)"
    assert resolved["net_weight"]["status"] == "RECOGNIZED"
    assert resolved["net_weight"]["value"] == "7.5kg"
    assert resolved["batch_no"]["value"] is None
    assert resolved["batch_no"]["reason"] == "VALUE_MISSING"
    adopted = [key for key in FIELD_KEYS if resolved[key]["status"] == "RECOGNIZED"]
    assert adopted == ["material_name", "net_weight"]


def test_second_layout_extracts_the_same_fields():
    blocks = [
        _block("B1", "供应商：乙公司", 0, 8),
        _block("B2", "净重：2kg", 0, 48),
        _block("B3", "批次号：ZX-9", 0, 88),
        _block("B4", "品名：枸杞", 0, 128),
        _block("B5", "生产日期：2026-01-02", 0, 168),
        _block("B6", "有效期至：2027-01-02", 0, 208),
    ]
    found = extract_fields(blocks, engine="rule-kie", label_bounds=(0, 0, 400, 360))
    resolved = _resolved(found)
    assert resolved["supplier"]["value"] == "乙公司"
    assert resolved["net_weight"]["value"] == "2kg"
    assert resolved["batch_no"]["value"] == "ZX-9"
    assert resolved["material_name"]["value"] == "枸杞"
    assert resolved["production_date"]["value"] == "2026-01-02"
    assert resolved["expiry_date"]["value"] == "2027-01-02"


def test_ambiguous_weight_fragment_is_not_adopted():
    found = extract_fields(
        [_block("B1", "净含量：7.5kg/500mL", 0, 10)],
        engine="rule-kie",
        label_bounds=(0, 0, 400, 200),
    )
    resolved = _resolved(found)
    assert resolved["net_weight"]["value"] is None
    assert resolved["net_weight"]["reason"] == "FORMAT_INVALID"


def test_uie_partial_success_keeps_passing_fields_for_one_vlm_gap():
    blocks = [
        _block("B1", "品名：雪梨(干)", 0, 8),
        _block("B2", "净含量：7.5kg", 0, 48),
        _block("B3", "批次号：B20261207", 0, 88),
    ]
    content_batch = "B20261207"

    class Ready:
        def extract(self, content, prompts, timeout_s=2.0):
            start = content.index(content_batch)
            return [{"key": "batch_no", "text": content_batch, "start": start, "end": start + len(content_batch), "probability": 0.93}]

    decision = {"requested_channel": "UIE", "reason_codes": [], "timings_ms": {}}
    fields = _extract_for_route(decision, blocks, (0, 0, 400, 300), type("E", (), {"uie": Ready()})(), 1000)
    by_key = _by_key(fields)
    assert decision["executed_channel"] == "UIE+VLM"
    assert by_key["batch_no"][0]["engine"] == "uie"
    assert "net_weight" not in by_key
    assert "material_name" not in by_key
    assert "net_weight" in decision["vlm_fields"]
    assert "material_name" in decision["vlm_fields"]
    assert "batch_no" not in decision["vlm_fields"]
    sources = {item["key"]: item for item in decision["field_sources"]}
    assert sources["batch_no"]["source"] == "UIE"
    assert sources["net_weight"]["source"] == "NONE"
    assert sources["net_weight"]["fallback_reason"] == "UIE_FIELD_MISSING"
    assert all(item.get("engine") != "rule-kie" for item in fields)


def test_uie_empty_low_score_and_bad_offset_request_vlm():
    blocks = [_block("B1", "净含量：7.5kg", 0, 10), _block("B2", "批次号：B20261207", 0, 50)]

    class Empty:
        def extract(self, content, prompts, timeout_s=2.0):
            return []

    empty = {"requested_channel": "UIE", "reason_codes": [], "timings_ms": {}}
    fields = _extract_for_route(empty, blocks, (0, 0, 400, 200), type("E", (), {"uie": Empty()})(), 1000)
    assert fields == []
    assert empty["vlm_reason"] == "UIE_EMPTY"
    assert set(empty["vlm_fields"]) == set(FIELD_KEYS)
    assert all(item["source"] == "NONE" and item["fallback_reason"] == "UIE_EMPTY" for item in empty["field_sources"])

    class Low:
        def extract(self, content, prompts, timeout_s=2.0):
            start = content.index("7.5kg")
            return [{"key": "net_weight", "text": "7.5kg", "start": start, "end": start + 5, "probability": 0.2}]

    low = {"requested_channel": "UIE", "reason_codes": [], "timings_ms": {}}
    fields = _extract_for_route(low, blocks, (0, 0, 400, 200), type("E", (), {"uie": Low()})(), 1000)
    assert not any(item["key"] == "net_weight" for item in fields)
    sources = {item["key"]: item for item in low["field_sources"]}
    assert sources["net_weight"]["source"] == "NONE"
    assert sources["net_weight"]["fallback_reason"] == "BELOW_THRESHOLD"
    assert "net_weight" in low["vlm_fields"]

    class BadOffset:
        def extract(self, content, prompts, timeout_s=2.0):
            return [{"key": "batch_no", "text": "B20261207", "start": 0, "end": 3, "probability": 0.95}]

    bad = {"requested_channel": "UIE", "reason_codes": [], "timings_ms": {}}
    fields = _extract_for_route(bad, blocks, (0, 0, 400, 200), type("E", (), {"uie": BadOffset()})(), 1000)
    assert not any(item.get("key") == "batch_no" for item in fields)
    sources = {item["key"]: item for item in bad["field_sources"]}
    assert sources["batch_no"]["source"] == "NONE"
    assert sources["batch_no"]["fallback_reason"] == "UIE_OFFSET_INVALID"
    assert "batch_no" in bad["vlm_fields"]


def test_uie_conflict_is_not_cleared_by_rule_or_same_order_value():
    blocks = [
        _block("B1", "批次号：00123", 0, 10),
        _block("B2", "批次号：00128", 0, 50),
        _block("B3", "品名：00123", 0, 90),
    ]

    class Conflict:
        def extract(self, content, prompts, timeout_s=2.0):
            first = content.index("00123")
            second = content.index("00128")
            return [
                {"key": "batch_no", "text": "00123", "start": first, "end": first + 5, "probability": 0.91},
                {"key": "batch_no", "text": "00128", "start": second, "end": second + 5, "probability": 0.92},
            ]

    decision = {"requested_channel": "UIE", "reason_codes": [], "timings_ms": {}}
    fields = _extract_for_route(decision, blocks, (0, 0, 400, 240), type("E", (), {"uie": Conflict()})(), 1000)
    batches = [item for item in fields if item["key"] == "batch_no"]
    assert {item["engine"] for item in batches} == {"uie"}
    assert {item["value"] for item in batches} == {"00123", "00128"}
    resolved = _resolved(fields)
    assert resolved["batch_no"]["status"] == "CONFLICT"
    assert resolved["batch_no"]["value"] is None
    assert resolved["material_name"]["status"] == "NOT_FOUND"
    assert "material_name" in decision["vlm_fields"]
    assert all(item.get("engine") != "rule-kie" for item in fields)


def test_reread_uses_ocr_score_not_rule_score():
    from mie.recognition import batch_reread_needed

    blocks = [_block("B1", "批次号：ACEFGH", 0, 10, confidence=0.62)]
    found = extract_fields(blocks, engine="rule-kie", label_bounds=(0, 0, 400, 200))
    batch = _by_key(found)["batch_no"][0]
    batch["engine_score"] = 0.99
    assert batch_reread_needed(blocks, found)

    batch["ocr_score"] = 0.97
    batch["value"] = "ACEFGH"
    batch["role_basis"] = "ANCHOR_SAME_LINE"
    assert batch_reread_needed(blocks, [batch]) == []

    empty = extract_fields([_block("B1", "生产批号：", 0, 10, confidence=0.99)], engine="rule-kie", label_bounds=(0, 0, 400, 200))
    needed = batch_reread_needed(empty, empty)
    assert needed and needed[0]["anchor_only"] is True


def test_batch_region_stays_inside_label():
    from mie.imaging.geometry import translate_matrix
    from mie.recognition import batch_region_in_roi

    roi_to_raw = translate_matrix(10, 20)
    polygon = [[10, 20], [40, 20], [40, 40], [10, 40]]
    box = batch_region_in_roi(polygon, roi_to_raw, 100, 80, anchor_only=False)
    assert box == (0, 0, 34, 24)
    phone = [[10, 48], [80, 48], [80, 64], [10, 64]]
    expanded = batch_region_in_roi(polygon, roi_to_raw, 100, 80, anchor_only=True, blockers=[phone])
    assert expanded is not None
    assert expanded[3] <= 30
    assert batch_region_in_roi([[-80, -80], [-60, -80], [-60, -60], [-80, -60]], roi_to_raw, 100, 80) is None


def test_fallback_order_and_label_quota():
    from mie.application import fallback_fields_of
    from mie.application.stages import choose_vlm_labels, vlm_targets

    assert fallback_fields_of({"required_supplier_fields": ["batch_no", "material_name"]}) == ["batch_no", "material_name"]
    resolved = [
        {"key": "material_name", "status": "RECOGNIZED"},
        {"key": "batch_no", "status": "CONFLICT"},
        {"key": "net_weight", "status": "NOT_FOUND", "reason": "VALUE_MISSING"},
    ]
    targets = vlm_targets(resolved, required=["material_name", "batch_no"], fallback_fields=list(FIELD_KEYS))
    assert targets[0] == "batch_no"
    assert "material_name" not in targets
    assert "net_weight" in targets
    chosen = choose_vlm_labels([
        {"label_id": "L2", "raw_image_id": "R", "targets": ["net_weight"], "missing_required": 0, "readable": 0.95},
        {"label_id": "L1", "raw_image_id": "R", "targets": ["batch_no"], "missing_required": 1, "readable": 0.4},
    ])
    selected = [item for item in chosen if item["selected"]]
    assert [item["label_id"] for item in selected] == ["L1"]
    assert [item["quota_reason"] for item in chosen if not item["selected"]] == ["VLM_IMAGE_QUOTA"]


def test_profile_freezes_six_fallback_fields(tmp_path):
    from mie.application import frozen_profile, validate_fallback_fields
    from mie.config import Settings

    settings = Settings(
        data_dir=tmp_path,
        db_path=tmp_path / "mie.sqlite",
        assets_dir=tmp_path / "assets",
        detector_onnx=tmp_path / "missing.onnx",
    )
    profile = frozen_profile("receiving_verification", settings)
    assert profile["business"]["recognition_fallback_fields"] == list(FIELD_KEYS)
    try:
        validate_fallback_fields(["material_name", "not_a_field"])
    except ValueError as exc:
        assert "not_a_field" in str(exc)
    else:
        raise AssertionError("unknown field should be rejected")


def test_vlm_rejects_mismatched_quote_and_keeps_unseen_value_unverified():
    from mie.adapters import _accept_vlm_fields

    spec = {
        "requested_fields": ["net_weight", "batch_no"],
        "image_width": 40,
        "image_height": 40,
        "ocr_blocks": [{
            "block_id": "B1",
            "text": "品名：雪梨",
            "polygon_roi": [[0, 0], [20, 0], [20, 12], [0, 12]],
        }],
        "candidates": [{"key": "material_name", "role_basis": "TITLE_CLUE"}],
    }
    accepted, notes = _accept_vlm_fields(
        [{"key": "net_weight", "value_raw": "7.5kg", "evidence_quote": "品名：雪梨", "polygon_roi": [[0, 0], [20, 0], [20, 12], [0, 12]], "role_basis": "VLM"}],
        spec,
    )
    assert accepted == []
    assert notes[0]["code"] == "VLM_QUOTE_MISMATCH"
    accepted, notes = _accept_vlm_fields(
        [{"key": "batch_no", "value_raw": "B20261207", "evidence_quote": "没有这行", "polygon_roi": [[1, 1], [8, 1], [8, 8], [1, 8]]}],
        spec,
    )
    assert accepted == []
    assert notes[0]["code"] == "VLM_UNVERIFIED_CLUE"
    accepted, notes = _accept_vlm_fields(
        [{"key": "batch_no", "value_raw": "雪梨", "evidence_quote": "品名：雪梨", "polygon_roi": [[30, 30], [52, 30], [52, 52], [30, 52]], "role_basis": "VLM"}],
        spec,
    )
    assert accepted == []
    assert any("超出" in note["message"] for note in notes)


def test_region_reread_does_not_promote_until_text_matches():
    import numpy as np

    from mie.application.stages import promote_vlm_clue

    roi = np.zeros((20, 30, 3), np.uint8)
    clue = {"key": "batch_no", "value_raw": "B20261207", "polygon_roi": [[1, 1], [12, 1], [12, 10], [1, 10]], "label_id": "L"}
    matrix = [1, 0, 0, 0, 1, 0, 0, 0, 1]

    class Blank:
        backend = "paddleocr"

        def read(self, image, sha, transform):
            assert image.shape[0] < 20
            return [{"text": "其他", "confidence": 0.9}], []

    assert promote_vlm_clue(roi, matrix, clue, Blank(), "sha") is None

    class Spray:
        backend = "paddleocr"

        def read(self, image, sha, transform):
            return [{"text": "喷码 B20261207", "confidence": 0.91}], []

    assert promote_vlm_clue(roi, matrix, clue, Spray(), "sha") is None

    class Hit:
        backend = "paddleocr"

        def read(self, image, sha, transform):
            return [{"text": "批号：B20261207", "confidence": 0.91}], []

    found = promote_vlm_clue(roi, matrix, clue, Hit(), "sha")
    assert found["value"] == "B20261207"
    assert found["engine"] == "PaddleOCR"
    assert found["role_basis"] == "ANCHOR_SAME_LINE"
    assert found["localize_source"] == "Qwen2.5-VL"
    assert found["provisional"] is False


def test_parseq_fixture_is_marked_and_ocr_fallback_uses_its_own_backend():
    import numpy as np

    from mie.adapters import FixtureCatalog, ParseqEngine

    catalog = FixtureCatalog()
    catalog.register("abc", {"parseq": {"batch_no": "B20261207", "score": 0.88}})
    engine = ParseqEngine(catalog, None)
    rows, notes = engine.read_lines("abc", [{"key": "batch_no", "label_id": "L", "line_id": 1}])
    assert rows[0]["text"] == "B20261207"
    assert rows[0]["backend"] == "fixture"
    assert notes[0]["code"] == "FIXTURE_PARSEQ"
    empty, notes = engine.read_lines("missing", [{"key": "batch_no"}])
    assert empty == []
    assert notes[0]["code"] == "PARSEQ_ENGINE_UNAVAILABLE"

    class Reader:
        backend = "paddleocr"

        def read(self, image, sha, transform):
            assert image.shape[1] == 8
            return [{"text": "ZX-9", "confidence": 0.84}], []

    engine.bind_ocr(Reader())
    image = np.zeros((6, 8, 3), np.uint8)
    rows, notes = engine.read_lines("missing", [{"key": "batch_no", "label_id": "L", "image": image}])
    assert rows[0]["text"] == "ZX-9"
    assert rows[0]["backend"] == "paddleocr"
    assert any(note["code"] == "OCR_REGION_REREAD" for note in notes)
