from mie.application.project import _supplier_fields, current_task_view, present_response, project_response, slim_order, text_regions_of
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


def test_final_images_list_each_ready_crop_instead_of_the_source_sheet():
    """一张原图裁出供应商、STK、PPR 三张时，最终 images 应是这三张裁剪图。"""
    sheet = {"raw_image_id": "IMG-1", "image_index": 0, "width": 1600, "height": 1200}
    labels = [
        _crop("L-001", "supplier", [480, 320]),
        _crop("L-002", "stk", [240, 240]),
        _crop("L-003", "ppr", [200, 160]),
        _crop("L-004", "supplier", [90, 90], crop_status="UNAVAILABLE"),
    ]
    body = project_response(_task(), _Repo([sheet], {"CROP": {"labels": labels}}), run_mode="manual")
    images = body["images"]
    assert [item["label_id"] for item in images] == ["L-001", "L-002", "L-003"]
    assert [item["label-type"] for item in images] == ["supplier", "stk", "ppr"]
    assert [(item["width"], item["height"]) for item in images] == [(480, 320), (240, 240), (200, 160)]
    assert all(item["raw_image_id"] == "IMG-1" and item["image_index"] == 0 for item in images)
    assert body["supplier_label"][0]["label_id"] == "L-001"
    assert [item["source"] for item in body["tpx_label"]] == ["stk", "ppr"]


def test_manual_steps_keep_the_final_shape_and_add_one_timing_node():
    sheet = {"raw_image_id": "IMG-1", "image_index": 0, "width": 1600, "height": 1200}
    task = {
        "task_id": "T1",
        "status": "PROCESSING",
        "run_mode": "manual",
        "config": {},
        "profile_snapshot": {"business": {"required_supplier_fields": ["material_name"]}},
    }
    repo = _StepRepo([sheet])
    repo.finish("QUALITY", {"images": [{"raw_image_id": "IMG-1", "quality_status": "PASS"}]}, 40)
    quality = current_task_view(task, repo)
    assert quality["task_status"] == "PROCESSING"
    assert quality["verification_status"] is None
    assert quality["order_verification"] is None
    assert quality["supplier_label"] == []
    assert quality["tpx_label"] == []
    assert "raw_image_id" not in quality
    assert quality["images"] == [{
        "image_index": 0,
        "raw_image_id": "IMG-1",
        "label-type": None,
        "processing_status": "PROCESSING",
        "width": 1600,
        "height": 1200,
    }]
    assert [item["stage_id"] for item in quality["process_info"]["stages"]] == ["QUALITY"]
    assert quality["process_info"]["stages"][0]["elapsed_ms"] == 40
    assert quality["process_info"]["total_time_ms"] is None
    assert quality["process_info"]["timing_mode"] == "manual_stage_sum"

    repo.finish("DETECT", {"images": [{"candidates": [{"candidate_id": "C-DETECT"}]}]}, 15)
    detected = current_task_view(task, repo)
    assert [item["stage_id"] for item in detected["process_info"]["stages"]] == ["QUALITY", "DETECT"]
    assert detected["process_info"]["stages"][0]["elapsed_ms"] == 40
    assert detected["images"] == quality["images"]
    assert detected["supplier_label"] == []
    assert "C-DETECT" not in str(detected)

    repo.finish("CROP", {"labels": [_crop("L-001", "supplier", [480, 320])]}, 8)
    cropped = current_task_view(task, repo)
    assert [item["stage_id"] for item in cropped["process_info"]["stages"]] == ["QUALITY", "DETECT", "CROP"]
    assert cropped["images"][0]["label_id"] == "L-001"
    assert cropped["images"][0]["label-type"] == "supplier"
    assert (cropped["images"][0]["width"], cropped["images"][0]["height"]) == (480, 320)
    assert cropped["images"][0]["processing_status"] == "PROCESSING"
    assert cropped["supplier_label"] == []
    assert cropped["process_info"]["stages"][0]["elapsed_ms"] == 40

    repo.finish("VERIFY", {
        "resolved": {"L-001": [{
            "key": "material_name",
            "status": "RECOGNIZED",
            "value": "佛手",
            "confidence": 0.9,
            "source": "UIE",
            "candidates": [],
        }]},
        "verification": {
            "verification_status": "REVIEW",
            "order_verification": {"material": {"status": "REVIEW"}, "batch": {"status": "SKIPPED"}},
        },
        "codes": [],
    }, 12)
    verified = current_task_view(task, repo)
    assert [item["stage_id"] for item in verified["process_info"]["stages"]] == ["QUALITY", "DETECT", "CROP", "VERIFY"]
    assert verified["supplier_label"][0]["label_info"][0]["value"] == "佛手"
    assert verified["verification_status"] == "REVIEW"
    assert verified["images"][0]["label_id"] == "L-001"
    assert verified["images"][0]["processing_status"] == "COMPLETE"
    assert verified["process_info"]["total_time_ms"] is None
    assert verified["task_status"] == "PROCESSING"


def test_final_images_stay_the_source_sheets_when_nothing_was_cropped():
    sheet = {"raw_image_id": "IMG-1", "image_index": 0, "width": 1600, "height": 1200}
    body = project_response(_task(), _Repo([sheet], {"CROP": {"labels": []}}), run_mode="manual")
    assert body["images"] == [{
        "image_index": 0,
        "raw_image_id": "IMG-1",
        "label-type": None,
        "processing_status": "COMPLETE",
        "width": 1600,
        "height": 1200,
    }]


def _crop(label_id, role, size, crop_status="READY"):
    return {
        "raw_image_id": "IMG-1",
        "label_id": label_id,
        "role": role,
        "role_status": "CONFIRMED",
        "crop_status": crop_status,
        "roi_size_px": size,
    }


def _task():
    return {
        "task_id": "T1",
        "config": {},
        "profile_snapshot": {"business": {}},
    }


class _StepRepo:
    def __init__(self, images):
        self.images = images
        self.payloads = {}
        self.stages = {}

    def list_images(self, task_id):
        return self.images

    def latest_stage(self, task_id, stage_id):
        return self.stages.get(stage_id)

    def read_json(self, ref):
        return {"payload": self.payloads.get(ref) or {}}

    def list_stages(self, task_id):
        return list(self.stages.values())

    def latest_result(self, task_id):
        return None

    def finish(self, stage_id, payload, execution_ms, queue_ms=0):
        self.payloads[stage_id] = payload
        self.stages[stage_id] = {
            "stage_id": stage_id,
            "status": "COMPLETED",
            "output_ref": stage_id,
            "execution_ms": execution_ms,
            "queue_ms": queue_ms,
        }


class _Repo:
    def __init__(self, images, payloads):
        self.images = images
        self.payloads = payloads

    def list_images(self, task_id):
        return self.images

    def latest_stage(self, task_id, stage_id):
        if stage_id not in self.payloads:
            return None
        return {"output_ref": stage_id}

    def read_json(self, ref):
        return {"payload": self.payloads.get(ref) or {}}

    def list_stages(self, task_id):
        return []
