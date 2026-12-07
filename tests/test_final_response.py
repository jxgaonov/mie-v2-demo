from mie.application.project import _supplier_fields, present_response, slim_order, text_regions_of
from mie.domain.common import STAGE_CATALOG, STAGE_IDS
from mie.imaging.geometry import reading_quad


NAMES = [
    "收图",
    "图片质量",
    "标签检测",
    "标签裁剪",
    "OCR 识别",
    "字段抽取",
    "批次重读",
    "字段补读",
    "STK 读码",
    "PPR 读码",
    "订单核验",
    "结果合并",
]


def test_stage_catalog_is_the_only_display_order():
    assert [item["stage_id"] for item in STAGE_CATALOG] == STAGE_IDS
    assert [item["name"] for item in STAGE_CATALOG] == NAMES
    assert STAGE_IDS[-1] == "FINALIZE"


def test_reading_quad_orders_corners_and_rejects_a_degenerate_box():
    quad = reading_quad([[40, 20], [10, 50], [40, 50], [10, 20]])
    assert quad == [[10, 20], [40, 20], [40, 50], [10, 50]]
    assert reading_quad([[0, 0], [1, 0], [2, 0]]) is None
    assert reading_quad([[0, 0], [3, 0], [3, 0.2], [0, 0.2]]) is None


def test_adopted_text_box_is_kept_and_a_missing_box_stays_empty():
    line = [[12, 30], [80, 30], [80, 48], [12, 48]]
    field = {
        "candidates": [
            {
                "acceptance": "ACCEPTED",
                "spans": [{"block_id": "B1"}, {"block_id": "B2"}],
                "polygon_raw": [[0, 0], [400, 0], [400, 200], [0, 200]],
            }
        ]
    }
    blocks = {
        "B1": {"polygon_raw": line},
        "B2": {"polygon_raw": [[12, 52], [60, 52], [60, 70], [12, 70]]},
    }
    regions = text_regions_of(field, blocks, 640, 480)
    assert regions[0] == [[12, 30], [80, 30], [80, 48], [12, 48]]
    assert len(regions) == 2
    assert text_regions_of({"candidates": [{"acceptance": "ACCEPTED"}]}, {}, 640, 480) == []
    outside = {"candidates": [{"acceptance": "ACCEPTED", "polygon_raw": [[900, 900], [940, 900], [940, 930], [900, 930]]}]}
    assert text_regions_of(outside, {}, 100, 80) == []


def test_only_not_found_fields_are_collected_as_missing():
    recognized = {
        "status": "RECOGNIZED",
        "value": "佛手",
        "confidence": 0.91,
        "source": "UIE",
        "evidence_ids": ["E-0001"],
        "candidates": [{"acceptance": "ACCEPTED", "polygon_raw": [[8, 8], [40, 8], [40, 24], [8, 24]]}],
    }
    fields = {"material_name": recognized}
    for key in ("batch_no", "production_date", "expiry_date", "net_weight", "supplier"):
        fields[key] = {"status": "NOT_FOUND", "reason": "NOT_FOUND"}
    info, missing = _supplier_fields(fields, {}, 200, 120)
    assert [item["key"] for item in info] == ["material_name"]
    assert info[0]["value"] == "佛手"
    assert info[0]["text_regions"]
    assert info[0]["evidence_ids"] == ["E-0001"]
    assert missing == ["batch_no", "production_date", "expiry_date", "net_weight", "supplier"]
    fields["batch_no"] = {"status": "CONFLICT", "reason": "FIELD_CONFLICT"}
    fields["supplier"] = {"status": "NOT_FOUND", "reason": "BELOW_THRESHOLD"}
    info, missing = _supplier_fields(fields, {}, 200, 120)
    assert [item["key"] for item in info] == ["material_name", "batch_no", "supplier"]
    assert info[1]["warning"] == "批次读数冲突，需人工核对"
    assert info[2]["warning"] == "BELOW_THRESHOLD"
    assert missing == ["production_date", "expiry_date", "net_weight"]


def test_shared_order_reason_is_returned_once():
    shared = slim_order({
        "order_id": "O1",
        "order_line_id": "10",
        "snapshot_version": None,
        "material": {"status": "REVIEW", "reason": "ORDER_SNAPSHOT_UNAVAILABLE", "expected": None, "observed": ""},
        "batch": {"status": "REVIEW", "reason": "ORDER_SNAPSHOT_UNAVAILABLE", "expected": None},
    })
    assert shared["reason"] == "ORDER_SNAPSHOT_UNAVAILABLE"
    assert "reason" not in shared["material"]
    assert "reason" not in shared["batch"]
    assert "snapshot_version" not in shared
    assert "expected" not in shared["material"]

    separate = slim_order({
        "material": {"status": "REVIEW", "reason": "NO_BINDING_SIGNAL"},
        "batch": {"status": "SKIPPED", "reason": "MATERIAL_NOT_MATCHED"},
    })
    assert "reason" not in separate
    assert separate["material"]["reason"] == "NO_BINDING_SIGNAL"
    assert separate["batch"]["reason"] == "MATERIAL_NOT_MATCHED"


def test_old_result_gains_empty_regions_and_unknown_stages_only_on_read():
    stored = {
        "process_info": {"total_time_ms": 12, "timing_mode": "manual_stage_sum", "kie_channel": "UIE"},
        "supplier_label": [{"label_id": "L1", "label_info": [{"key": "supplier", "value": "甲"}]}],
    }
    shown = present_response(stored)
    assert len(shown["process_info"]["stages"]) == 12
    assert shown["process_info"]["stages"][0]["status"] == "UNKNOWN"
    assert shown["process_info"]["stages"][0]["elapsed_ms"] is None
    assert shown["supplier_label"][0]["label_info"][0]["text_regions"] == []
    assert "text_regions" not in stored["supplier_label"][0]["label_info"][0]
    assert "stages" not in stored["process_info"]
