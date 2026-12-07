from __future__ import annotations

import base64
import io
import json
import sqlite3
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from mie.api.app import create_app
from mie.config import Settings
from mie.domain.common import STAGE_CATALOG
from mie.evidence import resolve_fields
from mie.imaging.geometry import apply_point, model_point_to_raw, translate_matrix
from mie.recognition import extract_fields
from mie.tools.annotations import export_samples, validate_samples
from mie.verification import bind_packages, verify


@pytest.fixture()
def client(tmp_path: Path):
    settings = Settings(
        data_dir=tmp_path,
        db_path=tmp_path / "mie.sqlite",
        assets_dir=tmp_path / "assets",
        detector_onnx=tmp_path / "missing.onnx",
        inline_runner=True,
    )
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


def test_model_point_maps_back_to_raw():
    raw = model_point_to_raw(200, 273.33, work_w=960, work_h=540, raw_w=1920, raw_h=1080, model_size=640)
    assert raw == pytest.approx((600, 400), abs=1.0)
    far = model_point_to_raw(466.67, 423.33, work_w=960, work_h=540, raw_w=1920, raw_h=1080, model_size=640)
    assert far == pytest.approx((1400, 850), abs=1.0)
    mapped = apply_point(translate_matrix(580, 380), 44, 63)
    assert mapped == pytest.approx((624, 443), abs=0.1)


def test_receive_is_only_stage_one(client: TestClient):
    payload = _two_images()
    first = client.post("/v1/tasks", json=payload)
    assert first.status_code == 201
    body = first.json()
    assert len(body["images"]) == 2
    assert [item["image_index"] for item in body["images"]] == [0, 1]
    stages = {item["stage_id"]: item["status"] for item in body["stages"]}
    assert stages["RECEIVE"] == "COMPLETED"
    assert stages["QUALITY"] == "READY"
    assert stages["DETECT"] == "BLOCKED"
    again = client.post("/v1/tasks", json=payload)
    assert again.status_code == 201
    assert again.json()["task_id"] != body["task_id"]
    again_stages = {item["stage_id"]: item["status"] for item in again.json()["stages"]}
    assert again_stages["RECEIVE"] == "COMPLETED"
    assert again_stages["QUALITY"] == "READY"
    assert again_stages["DETECT"] == "BLOCKED"


def test_legacy_digest_unique_still_accepts_repeat(tmp_path: Path):
    db_path = tmp_path / "mie.sqlite"
    legacy = sqlite3.connect(db_path)
    legacy.executescript(
        """
        CREATE TABLE tasks (
          task_id TEXT PRIMARY KEY,
          caller_id TEXT NOT NULL,
          req_digest TEXT NOT NULL,
          business_type TEXT NOT NULL,
          status TEXT NOT NULL,
          created_at TEXT NOT NULL,
          accepted_at TEXT NOT NULL,
          deadline_at TEXT,
          lease_until TEXT,
          run_attempt INTEGER NOT NULL DEFAULT 0,
          active_run TEXT,
          run_mode TEXT,
          profile_snapshot_json TEXT NOT NULL,
          order_snapshot_json TEXT,
          config_json TEXT NOT NULL,
          verification_status TEXT,
          meta_json TEXT NOT NULL DEFAULT '{}',
          UNIQUE (caller_id, req_digest)
        );
        """
    )
    legacy.commit()
    legacy.close()
    settings = Settings(
        data_dir=tmp_path,
        db_path=db_path,
        assets_dir=tmp_path / "assets",
        detector_onnx=tmp_path / "missing.onnx",
        inline_runner=True,
    )
    app = create_app(settings)
    with TestClient(app) as legacy_client:
        payload = _two_images()
        first = legacy_client.post("/v1/tasks", json=payload)
        second = legacy_client.post("/v1/tasks", json=payload)
    assert first.status_code == 201
    assert second.status_code == 201
    assert first.json()["task_id"] != second.json()["task_id"]


def test_same_task_id_rejects_different_bytes(client: TestClient):
    payload = _two_images()
    created = client.post("/v1/tasks", json=payload)
    task_id = created.json()["task_id"]
    payload["task_id"] = task_id
    payload["image_base64"] = [payload["image_base64"][0]]
    conflict = client.post("/v1/tasks", json=payload)
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "TASK_ID_CONFLICT"


def test_bad_image_and_limits(client: TestClient):
    bad = client.post("/v1/tasks", json=_task(["@@@"], order=False))
    assert bad.status_code == 400
    tiny = _png(8, 8)
    gif = base64.b64encode(b"GIF89a").decode()
    unsupported = client.post("/v1/tasks", json=_task([gif], order=False))
    assert unsupported.status_code == 415
    too_many = client.post("/v1/tasks", json=_task([tiny] * 5, order=False))
    assert too_many.status_code == 413


def test_appendix_run_all_without_model_does_not_invent_boxes(client: TestClient):
    payload = _two_images()
    created = client.post("/v1/tasks", json=payload)
    task_id = created.json()["task_id"]
    done = client.post(f"/v1/tasks/{task_id}/run-all")
    if done.status_code != 200:
        stages = client.get(f"/v1/tasks/{task_id}/stages").json()
        pytest.fail(json.dumps(stages, ensure_ascii=False)[:4000])
    body = done.json()
    assert body["task_status"] == "DONE"
    assert body["verification_status"] == "REVIEW"
    assert body["supplier_label"] == []
    assert body["tpx_label"] == []
    assert body["order_verification"]["material"]["status"] == "REVIEW"
    assert body["order_verification"]["batch"]["status"] == "SKIPPED"
    assert body["order_verification"]["reason"] == "NO_BINDING_SIGNAL"
    assert "reason" not in body["order_verification"]["material"]
    assert "reason" not in body["order_verification"]["batch"]
    assert [item["label-type"] for item in body["images"]] == [None, None]
    assert "kie_channel" not in body["process_info"]
    assert "channel_details" not in body["process_info"]
    assert "raw_image_id" not in body
    assert all(item.get("width") and item.get("height") for item in body["images"])
    stages = {item["stage_id"]: item for item in client.get(f"/v1/tasks/{task_id}/stages").json()["stages"]}
    assert stages["DETECT"]["status"] == "COMPLETED"
    assert [item["code"] for item in stages["DETECT"]["warnings"]] == ["DETECTOR_MODEL_MISSING", "DETECTOR_MODEL_MISSING"]
    assert stages["OCR"]["status"] == "SKIPPED"
    assert stages["OCR"]["reason"] == "NO_SUPPLIER_ROI"
    published = {item["stage_id"]: item for item in body["process_info"]["stages"]}
    assert list(published) == [item["stage_id"] for item in STAGE_CATALOG]
    assert published["OCR"]["elapsed_ms"] is None
    assert published["FINALIZE"]["status"] == "COMPLETED"
    assert published["FINALIZE"]["elapsed_ms"] is not None
    assert body["process_info"]["timing_mode"] == "run_all_wall_clock"
    saved = stages["FINALIZE"]["outputs"]["response"]["process_info"]
    assert body["process_info"]["total_time_ms"] == saved["total_time_ms"]
    again = client.get(f"/v1/tasks/{task_id}").json()
    assert again["process_info"]["total_time_ms"] == body["process_info"]["total_time_ms"]


def test_ocr_rerun_without_labels_does_not_call_engine(client: TestClient):
    payload = _two_images()
    task_id = client.post("/v1/tasks", json=payload).json()["task_id"]
    assert client.post(f"/v1/tasks/{task_id}/run-all").status_code == 200
    calls = client.app.state.engines.ocr.calls
    stages = {item["stage_id"]: item for item in client.get(f"/v1/tasks/{task_id}/stages").json()["stages"]}
    assert stages["OCR"]["status"] == "SKIPPED"
    assert stages["OCR"]["reason"] == "NO_SUPPLIER_ROI"
    stk_rev = stages["STK_CODES"]["stage_revision"]
    again = client.post(
        f"/v1/tasks/{task_id}/stages/OCR/execute",
        json={"expected_revision": stages["OCR"]["stage_revision"], "rerun": False},
    )
    assert again.status_code == 202
    assert client.app.state.engines.ocr.calls == calls
    rerun = client.post(
        f"/v1/tasks/{task_id}/stages/OCR/execute",
        json={"expected_revision": stages["OCR"]["stage_revision"], "rerun": True},
    )
    assert rerun.status_code == 202
    assert client.app.state.engines.ocr.calls == calls
    after = {item["stage_id"]: item for item in client.get(f"/v1/tasks/{task_id}/stages").json()["stages"]}
    assert after["STK_CODES"]["stage_revision"] == stk_rev
    assert after["STK_CODES"]["status"] == "SKIPPED"
    assert after["EXTRACT"]["status"] == "STALE"
    assert after["FINALIZE"]["status"] == "STALE"


def test_retake_does_not_call_detector(client: TestClient):
    payload = _task([_png(160, 120, color=128), _sharp_png()], order=True)
    task_id = client.post("/v1/tasks", json=payload).json()["task_id"]
    quality = client.post(f"/v1/tasks/{task_id}/stages/QUALITY/execute", json={})
    assert quality.status_code == 202
    stages = {item["stage_id"]: item for item in client.get(f"/v1/tasks/{task_id}/stages").json()["stages"]}
    images = stages["QUALITY"]["outputs"]["images"]
    assert images[0]["quality_status"] == "RETAKE"
    assert images[1]["quality_status"] in {"PASS", "PASS_WITH_WARNING"}
    assert images[0]["work_image"] is None
    assert images[0]["normalized_raw"]["ref"]
    assert images[0]["retake_hint"]
    assert images[0]["timings_ms"]["raw_load_ms"] is not None
    assert images[0]["timings_ms"]["work_encode_ms"] is None
    assert images[0]["timings_ms"]["work_file_branch"] == "skipped_retake"
    assert images[0]["diagnostics"]["source"] == "full"
    assert images[0]["diagnostics"]["metric_mode"] == "full"
    assert images[0]["metrics"]["width"] == 160
    assert images[1]["work_image"]["ref"]
    assert images[1]["timings_ms"]["work_file_branch"] == "written"
    wall = stages["QUALITY"]["outputs"]["timings_ms"]["wall"]
    assert wall["execution_ms"] == stages["QUALITY"]["execution_ms"]
    assert wall["publish_json_ms"] is not None
    assert wall["persist_status_ms"] is not None
    before = client.app.state.engines.detector.calls
    client.post(f"/v1/tasks/{task_id}/stages/DETECT/execute", json={})
    assert client.app.state.engines.detector.calls == before + 1
    detected = {item["stage_id"]: item for item in client.get(f"/v1/tasks/{task_id}/stages").json()["stages"]}
    detect_images = detected["DETECT"]["outputs"]["images"]
    assert detect_images[0]["skipped"] == "RETAKE"
    assert detect_images[0]["timings_ms"]["work_read_ms"] is None
    assert detect_images[0]["timings_ms"]["session_run_ms"] is None
    assert detect_images[1]["timings_ms"]["work_read_ms"] is not None
    assert detect_images[1]["timings_ms"]["skipped_reason"] == "DETECTOR_MODEL_MISSING"
    assert detect_images[1]["timings_ms"]["candidate_count"] == 0


def test_missing_dependency(client: TestClient):
    payload = _two_images()
    task_id = client.post("/v1/tasks", json=payload).json()["task_id"]
    denied = client.post(f"/v1/tasks/{task_id}/stages/OCR/execute", json={})
    assert denied.status_code == 409
    assert denied.json()["error"]["code"] == "STAGE_DEPENDENCY_MISSING"


def test_qr_only_skips_text(client: TestClient):
    payload = _two_images()
    payload["config"]["qr_only"] = True
    task_id = client.post("/v1/tasks", json=payload).json()["task_id"]
    body = client.post(f"/v1/tasks/{task_id}/run-all").json()
    assert "kie_channel" not in body["process_info"]
    assert body["supplier_label"] == []
    assert body["tpx_label"] == []
    assert body["verification_status"] == "REVIEW"


def test_review_is_idempotent_and_conflicts(client: TestClient):
    payload = _two_images()
    task_id = client.post("/v1/tasks", json=payload).json()["task_id"]
    client.post(f"/v1/tasks/{task_id}/run-all")
    trace = client.get(f"/v1/tasks/{task_id}/trace").json()
    revision = trace["result_revision"]
    review = {
        "idempotency_key": "rev-1",
        "based_on_result_revision": revision,
        "label_id": "L-001",
        "key": "batch_no",
        "outcome": "UNRESOLVED",
    }
    created = client.post(f"/v1/tasks/{task_id}/reviews", json=review)
    assert created.status_code == 201
    replay = client.post(f"/v1/tasks/{task_id}/reviews", json=review)
    assert replay.status_code == 200
    review["idempotency_key"] = "rev-2"
    review["based_on_result_revision"] = revision + 9
    conflict = client.post(f"/v1/tasks/{task_id}/reviews", json=review)
    assert conflict.status_code == 409


def _box(x, y, w=180, h=28):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def test_product_name_keeps_full_value_and_separates_score():
    blocks = [{
        "block_id": "B1",
        "text": "产品名称：佛手",
        "confidence": 0.99,
        "polygon_raw": _box(0, 10),
        "line_id": 1,
        "column_id": 0,
    }]
    found = extract_fields(blocks, engine="rule-kie", label_bounds=(0, 0, 400, 300))
    names = [item for item in found if item["key"] == "material_name"]
    assert len(names) == 1
    assert names[0]["value"] == "佛手"
    assert names[0]["value_raw"] == "佛手"
    assert names[0]["engine_score"] != 0.99
    assert names[0]["ocr_score"] == 0.99
    assert names[0]["spans"][0]["start"] > 0


def test_split_blocks_on_one_line_join_name_and_keep_sibling_field():
    blocks = [
        {"block_id": "B1", "text": "产品名称", "confidence": 0.91, "polygon_raw": _box(0, 10, 120), "line_id": 0, "column_id": 0},
        {"block_id": "B2", "text": "佛手", "confidence": 0.93, "polygon_raw": _box(130, 10, 80), "line_id": 4, "column_id": 0},
        {"block_id": "B3", "text": "订单号：00123 净重：10千克", "confidence": 0.96, "polygon_raw": _box(0, 80, 280), "line_id": 2, "column_id": 0},
        {"block_id": "B4", "text": "生产日期：2026 年 09 月 02 日", "confidence": 0.95, "polygon_raw": _box(0, 120, 280), "line_id": 3, "column_id": 0},
        {"block_id": "B5", "text": "保质期：24 个月", "confidence": 0.94, "polygon_raw": _box(0, 160, 200), "line_id": 5, "column_id": 0},
        {"block_id": "B6", "text": "散装称重：10 千克", "confidence": 0.94, "polygon_raw": _box(0, 200, 220), "line_id": 6, "column_id": 0},
        {"block_id": "B7", "text": "生产商：合肥一茶一花农业发展专业合作社", "confidence": 0.92, "polygon_raw": _box(0, 240, 360), "line_id": 7, "column_id": 0},
    ]
    found = extract_fields(blocks, engine="rule-kie", label_bounds=(0, 0, 400, 320))
    by_key = {}
    for item in found:
        by_key.setdefault(item["key"], []).append(item)
    assert by_key["material_name"][0]["value"] == "佛手"
    assert by_key["net_weight"][0]["value"] == "10kg"
    assert "batch_no" not in by_key
    assert by_key["production_date"][0]["value"] == "2026-09-02"
    assert "expiry_date" not in by_key
    assert by_key["shelf_life"][0]["role_basis"] == "OBSERVATION_SHELF_LIFE"
    assert by_key["weighing"][0]["value_raw"].startswith("10")
    assert "supplier" not in by_key
    assert "合作社" in by_key["manufacturer"][0]["value_raw"]


def test_same_class_nms_keeps_other_class():
    from mie.adapters import _nms

    boxes = [
        {"x1": 0, "y1": 0, "x2": 10, "y2": 10, "score": 0.9, "class_id": 0},
        {"x1": 1, "y1": 1, "x2": 11, "y2": 11, "score": 0.8, "class_id": 1},
    ]
    kept = _nms(boxes, 0.5)
    assert {item["class_id"] for item in kept} == {0, 1}


def test_vlm_request_sends_image_and_rejects_unquoted_field(monkeypatch):
    from mie.adapters import _accept_vlm_fields, _call_vlm_http
    from mie.config import Settings

    captured = {}
    model_body = {
        "fields": [{
            "key": "material_name",
            "value_raw": "佛手",
            "evidence_quote": "产品名称：佛手",
            "polygon_roi": [[1, 1], [8, 1], [8, 8], [1, 8]],
        }]
    }

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": json.dumps(model_body, ensure_ascii=False)}}]}

    def fake_post(url, payload, timeout):
        captured["url"] = url
        captured["payload"] = payload
        captured["timeout"] = timeout
        return Response()

    monkeypatch.setattr("mie.adapters._http_post", fake_post)
    settings = Settings(vlm_base_url="http://192.168.2.33:11434", vlm_model="qwen2.5vl:7b")
    fields, notes = _call_vlm_http(settings, {
        "image_base64": "abc",
        "image_width": 20,
        "image_height": 20,
        "requested_fields": ["material_name"],
        "expected": {"material_code": "M-1008"},
        "ocr_blocks": [{
            "block_id": "B1",
            "line_id": 0,
            "text": "产品名称：佛手",
            "polygon_roi": [[1, 1], [18, 1], [18, 8], [1, 8]],
        }],
        "max_inference_ms": 2000,
    })
    content = captured["payload"]["messages"][0]["content"]
    assert captured["payload"]["temperature"] == 0
    assert any(part.get("type") == "image_url" and "abc" in part["image_url"]["url"] for part in content)
    body = json.loads(content[0]["text"])
    assert body["prompt_version"] == "field-vlm-2026-12"
    assert list(body["field_definitions"]) == ["material_name"]
    assert body["ocr_blocks"][0]["line_id"] == 0
    assert len(body["response_schema"]["fields"][0]["polygon_roi"]) == 4
    assert "expected" not in body
    assert "M-1008" not in content[0]["text"]
    assert fields[0]["value_raw"] == "佛手"
    assert fields[0]["role_basis"] == "ANCHOR_SAME_LINE"
    assert notes == []
    rejected, reasons = _accept_vlm_fields(
        [{"key": "batch_no", "value_raw": "001", "evidence_quote": "不存在", "polygon_roi": [[0, 0], [1, 0], [1, 1]]}],
        {"requested_fields": ["material_name"], "ocr_blocks": [{"text": "佛手"}], "image_width": 10, "image_height": 10},
    )
    assert rejected == []
    assert reasons


def test_order_number_is_not_a_batch():
    blocks = [
        {"block_id": "B1", "text": "订单号：00123", "confidence": 0.95, "polygon_raw": [[0, 0], [10, 0], [10, 10], [0, 10]], "line_id": 0, "column_id": 0},
        {"block_id": "B2", "text": "LOT: 00128", "confidence": 0.96, "polygon_raw": [[0, 20], [10, 20], [10, 30], [0, 30]], "line_id": 1, "column_id": 0},
    ]
    found = extract_fields(blocks, engine="rule-kie", label_bounds=(0, 0, 100, 100))
    batches = [item["value"] for item in found if item["key"] == "batch_no"]
    assert batches == ["00128"]


def test_conflict_survives_expected_value():
    candidates = [
        {"key": "batch_no", "value": "00123", "value_raw": "00123", "engine": "PaddleOCR", "engine_score": 0.9, "evidence_ids": ["E1"], "role_basis": "LOT"},
        {"key": "batch_no", "value": "00128", "value_raw": "00128", "engine": "PARSeq", "engine_score": 0.9, "evidence_ids": ["E2"], "role_basis": "PARSEQ"},
    ]
    resolved = resolve_fields(candidates, required_keys=["batch_no"])
    assert resolved[0]["status"] == "CONFLICT"
    assert resolved[0]["value"] is None
    assert {item["acceptance"] for item in resolved[0]["candidates"]} == {"CONFLICT"}


def test_origin_fragment_does_not_clear_product_name():
    blocks = [
        {"block_id": "B0", "text": "地：四川", "confidence": 0.96, "polygon_raw": _box(0, 8, 120), "line_id": 0, "column_id": 0},
        {"block_id": "B1", "text": "产品名称：佛手", "confidence": 0.99, "polygon_raw": _box(0, 48, 180), "line_id": 1, "column_id": 0},
        {"block_id": "B2", "text": "生产日期：2026-09-02", "confidence": 0.95, "polygon_raw": _box(0, 140, 240), "line_id": 2, "column_id": 0},
        {"block_id": "B3", "text": "保质期：24个月", "confidence": 0.94, "polygon_raw": _box(0, 180, 180), "line_id": 3, "column_id": 0},
        {"block_id": "B4", "text": "散装称重：10千克", "confidence": 0.94, "polygon_raw": _box(0, 220, 200), "line_id": 4, "column_id": 0},
        {"block_id": "B5", "text": "生产商：合肥一茶一花农业发展专业合作社", "confidence": 0.92, "polygon_raw": _box(0, 260, 360), "line_id": 5, "column_id": 0},
    ]
    found = extract_fields(blocks, engine="rule-kie", label_bounds=(0, 0, 400, 400))
    by_key = {}
    for item in found:
        by_key.setdefault(item["key"], []).append(item)
    resolved = {item["key"]: item for item in resolve_fields(found, required_keys=["material_name", "batch_no", "production_date", "expiry_date", "net_weight", "supplier"])}
    assert resolved["material_name"]["status"] == "RECOGNIZED"
    assert resolved["material_name"]["value"] == "佛手"
    rejected = [item for item in resolved["material_name"]["candidates"] if item["acceptance"] == "REJECTED"]
    assert any(item["value_raw"] == "地：四川" and item["reason"] == "FIELD_PREFIX_REJECTED" for item in rejected)
    assert resolved["production_date"]["value"] == "2026-09-02"
    for key in ("batch_no", "expiry_date", "net_weight", "supplier"):
        assert resolved[key]["status"] == "NOT_FOUND"
        assert resolved[key]["value"] is None
    assert "origin" not in by_key
    assert by_key["shelf_life"][0]["role_basis"] == "OBSERVATION_SHELF_LIFE"
    assert by_key["weighing"][0]["value_raw"].startswith("10")
    assert "合作社" in by_key["manufacturer"][0]["value_raw"]


def test_confirmed_origin_is_observation_not_name():
    blocks = [
        {"block_id": "B1", "text": "产地：四川", "confidence": 0.95, "polygon_raw": _box(0, 10, 160), "line_id": 0, "column_id": 0},
        {"block_id": "B2", "text": "地址：成都市", "confidence": 0.94, "polygon_raw": _box(0, 50, 180), "line_id": 1, "column_id": 0},
        {"block_id": "B3", "text": "规格：500g", "confidence": 0.94, "polygon_raw": _box(0, 90, 160), "line_id": 2, "column_id": 0},
    ]
    found = extract_fields(blocks, engine="rule-kie", label_bounds=(0, 0, 400, 300))
    origins = [item for item in found if item["key"] == "origin"]
    assert len(origins) == 1
    assert origins[0]["value_raw"] == "四川"
    assert origins[0]["role_basis"] == "OBSERVATION_ORIGIN"
    assert origins[0]["spans"][0]["start"] > 0
    names = [item for item in found if item["key"] == "material_name"]
    assert names
    assert all(item["role_basis"] == "FIELD_PREFIX_REJECTED" and item["value"] is None for item in names)
    resolved = resolve_fields(found, required_keys=["material_name"])
    assert resolved[0]["status"] == "NOT_FOUND"
    assert resolved[0]["value"] is None


def test_two_explicit_names_still_conflict():
    blocks = [
        {"block_id": "B1", "text": "产品名称：佛手", "confidence": 0.97, "polygon_raw": _box(0, 10, 180), "line_id": 0, "column_id": 0},
        {"block_id": "B2", "text": "品名：陈皮", "confidence": 0.96, "polygon_raw": _box(0, 50, 160), "line_id": 1, "column_id": 0},
    ]
    found = extract_fields(blocks, engine="rule-kie", label_bounds=(0, 0, 400, 200))
    resolved = resolve_fields(found, required_keys=["material_name"])
    assert resolved[0]["status"] == "CONFLICT"
    assert resolved[0]["value"] is None
    assert resolved[0]["reason"] == "FIELD_CONFLICT"
    assert {item["value"] for item in resolved[0]["candidates"]} == {"佛手", "陈皮"}
    assert {item["acceptance"] for item in resolved[0]["candidates"]} == {"CONFLICT"}


def test_value_span_skips_separator_characters():
    same_line = [{
        "block_id": "B1",
        "text": "产品名称：佛手；",
        "confidence": 0.99,
        "polygon_raw": _box(0, 10, 180),
        "line_id": 0,
        "column_id": 0,
    }]
    found = extract_fields(same_line, engine="rule-kie", label_bounds=(0, 0, 400, 200))
    name = next(item for item in found if item["key"] == "material_name")
    assert name["value_raw"] == "佛手"
    assert name["spans"] == [{"block_id": "B1", "start": 5, "end": 7}]

    split = [
        {"block_id": "B1", "text": "产品名称", "confidence": 0.95, "polygon_raw": _box(0, 10, 120), "line_id": 0, "column_id": 0},
        {"block_id": "B2", "text": "：佛手", "confidence": 0.95, "polygon_raw": _box(0, 44, 80), "line_id": 1, "column_id": 0},
    ]
    found = extract_fields(split, engine="rule-kie", label_bounds=(0, 0, 400, 200))
    name = next(item for item in found if item["key"] == "material_name")
    assert name["role_basis"] == "ANCHOR_NEXT_LINE"
    assert name["value"] == "佛手"
    assert name["spans"] == [{"block_id": "B2", "start": 1, "end": 3}]


def test_candidate_acceptance_is_projected_per_evidence():
    from mie.application.stages import _evidence_from_candidate

    label = {"raw_image_id": "R1", "label_id": "L1"}
    rejected = _evidence_from_candidate("T1", label, {
        "evidence_ids": ["E9"],
        "value_raw": "地：四川",
        "engine": "rule-kie",
        "role_basis": "FIELD_PREFIX_REJECTED",
        "acceptance": "REJECTED",
        "reason": "FIELD_PREFIX_REJECTED",
        "block_ids": ["B0"],
    }, "RECOGNIZED")
    accepted = _evidence_from_candidate("T1", label, {
        "evidence_ids": ["E1"],
        "value_raw": "佛手",
        "engine": "rule-kie",
        "role_basis": "ANCHOR_SAME_LINE",
        "acceptance": "ACCEPTED",
        "block_ids": ["B1"],
    }, "RECOGNIZED")
    assert rejected["acceptance"] == "REJECTED"
    assert rejected["reason"] == "FIELD_PREFIX_REJECTED"
    assert accepted["acceptance"] == "ACCEPTED"
    assert accepted["reason"] is None


def test_material_mismatch_skips_batch():
    profile = {"material_name_map": {}, "tpx_entities": {"STK-1": {"material_code": "M-2009", "package_id": "PKG-1"}}, "package_binding_sources": ["TPX_ENTITY_MAP"]}
    labels = [{"label_id": "L1", "role": "stk", "role_status": "CONFIRMED", "raw_image_id": "A"}]
    codes = [{"label_id": "L1", "raw_image_id": "A", "payload": "STK-1", "accepted": True, "evidence_id": "E1"}]
    binding = bind_packages(labels, codes, profile)
    snapshot = {"order_id": "O", "order_line_id": "1", "snapshot_version": "1", "source": "TPX", "expected": {"material_code": "M-1008", "batch_mode": "COMPARE", "allowed_batch_nos": ["00123"]}}
    result = verify(snapshot, {}, binding, profile, identification_only=False)
    assert result["verification_status"] == "MISMATCH"
    assert result["batch"]["status"] == "SKIPPED"


def test_annotations_reject_bad_span_and_keep_group_together(tmp_path: Path):
    good = _sample("S1", "LOT: 00123", 5, 10, "00123", "supplier")
    bad = _sample("S2", "LOT: 00123", 0, 3, "00123", "supplier")
    unknown = _sample("S3", "LOT: 00123", 5, 10, "00123", "unknown")
    unknown["sample_id"] = "S3"
    unknown["group"]["capture_batch"] = "B17"
    good["group"]["capture_batch"] = "B17"
    path = tmp_path / "samples.jsonl"
    path.write_text("\n".join(json.dumps(item, ensure_ascii=False) for item in (good, bad, unknown)) + "\n", encoding="utf-8")
    errors = validate_samples(path)
    assert any(item["sample_id"] == "S2" and item["code"] == "SPAN_MISMATCH" for item in errors)
    clean = tmp_path / "clean.jsonl"
    third = _sample("S4", "LOT: 00123", 5, 10, "00123", "stk")
    third["group"] = dict(good["group"])
    clean.write_text("\n".join(json.dumps(item, ensure_ascii=False) for item in (good, third, unknown)) + "\n", encoding="utf-8")
    exported = export_samples(clean, "detect", tmp_path / "out")
    assert exported["ok"]
    splits = exported["manifest"]["splits"]
    assert splits["S1"] == splits["S4"]
    excluded = json.loads((tmp_path / "out" / "excluded.json").read_text(encoding="utf-8"))
    assert any(item["sample_id"] == "S3" and item["reason"] == "UNKNOWN_ROLE" for item in excluded)
    assert not (tmp_path / "out" / "train" / "S3.txt").exists()
    assert not (tmp_path / "out" / "val" / "S3.txt").exists()
    assert not (tmp_path / "out" / "test" / "S3.txt").exists()


def test_code_owner_uses_intersection_area():
    from mie.imaging.labels import code_owner

    box = {"candidate_id": "C1", "polygon_raw": [[0, 0], [100, 0], [100, 100], [0, 100]]}
    other = {"candidate_id": "C2", "polygon_raw": [[200, 200], [300, 200], [300, 300], [200, 300]]}
    clipped = [[10, 10], [90, 10], [90, 102], [10, 102]]
    bound = code_owner(clipped, [box, other], 0.95)
    assert bound["owner_status"] == "BOUND"
    assert bound["owner_candidate_id"] == "C1"
    assert bound["coverage"] > 0.95
    low = [[10, 10], [90, 10], [90, 120], [10, 120]]
    unbound = code_owner(low, [box], 0.95)
    assert unbound["owner_status"] == "UNBOUND"
    wide = {"candidate_id": "C2", "polygon_raw": [[0, 0], [120, 0], [120, 120], [0, 120]]}
    conflict = code_owner([[20, 20], [80, 20], [80, 80], [20, 80]], [box, wide], 0.95)
    assert conflict["owner_status"] == "CONFLICT"
    assert conflict["owner_candidate_id"] is None
    assert set(conflict["conflict_candidate_ids"]) == {"C1", "C2"}


def test_refine_boundary_keeps_outer_quad_and_rejects_weak_or_inner_edges():
    from mie.imaging.labels import refine_boundary

    profile = {
        "expand_ratio": 0.03,
        "expand_px_cap": 48,
        "quad_score_min": 0.35,
        "quad_area_ratio_min": 0.45,
        "quad_area_ratio_max": 2.0,
        "quad_overlap_min": 0.7,
    }
    sharp = np.full((600, 800, 3), 180, np.uint8)
    cv2.rectangle(sharp, (120, 120), (480, 380), (250, 250, 250), -1)
    cv2.rectangle(sharp, (120, 120), (480, 380), (20, 20, 20), 3)
    tight = refine_boundary(sharp, [[118, 118], [482, 118], [482, 382], [118, 382]], profile)
    assert tight["geometry_source"] == "CV_CONTOUR"
    assert tight["geometry_reason"] is None
    assert tight["edge_support"] >= 0.35

    faint = np.full((600, 800, 3), 230, np.uint8)
    cv2.rectangle(faint, (120, 120), (480, 380), (245, 245, 245), -1)
    weak = refine_boundary(faint, [[118, 118], [482, 118], [482, 382], [118, 382]], profile)
    assert weak["geometry_source"] == "SAFE_RECT"
    assert weak["geometry_reason"] in {"NO_CONTOUR", "LOW_EDGE_SUPPORT", "QUAD_REJECTED"}

    inner = np.full((400, 500, 3), 180, np.uint8)
    cv2.rectangle(inner, (180, 140), (260, 200), (20, 20, 20), -1)
    rejected = refine_boundary(inner, [[20, 20], [480, 20], [480, 380], [20, 380]], profile)
    assert rejected["geometry_source"] == "SAFE_RECT"
    assert rejected["geometry_reason"] in {"LOW_EDGE_SUPPORT", "QUAD_REJECTED", "NO_CONTOUR"}


def test_tpx_protocol_keeps_stk_prefixes_and_raw_payload():
    from mie.application.stages import resolve_image_codes
    from mie.imaging.labels import FORMAT_MISMATCH_TEXT, protocol_of

    protocols = {
        "stk": {"prefix": "STK", "min_length": 8, "max_length": 64},
        "ppr": {"prefix": "PPR", "min_length": 8, "max_length": 64},
    }
    colon = "STK:MAT-20261130-001234"
    dash = "STK-MAT-20261130-001234"
    plain = "STKMAT20261130001234"
    ppr = "PPR202611300009"
    assert protocol_of(colon, protocols) == ("stk", "VALID")
    assert protocol_of(dash, protocols) == ("stk", "VALID")
    assert protocol_of(plain, protocols) == ("stk", "VALID")
    assert protocol_of("STK/MAT-20261130-001234", protocols) == ("stk", "VALID")
    assert protocol_of(ppr, protocols) == ("ppr", "VALID")
    assert protocol_of("PPR:20261130-0009", protocols) == ("ppr", "VALID")
    assert protocol_of("PPR-20261130-0009", protocols) == ("ppr", "VALID")
    assert protocol_of("STK", protocols) == ("stk", "INVALID")
    legacy = {"stk": {"prefix": "STK-", "min_length": 8, "max_length": 64}, "ppr": {"prefix": "PPR-", "min_length": 8, "max_length": 64}}
    assert protocol_of(colon, legacy) == ("stk", "VALID")
    assert protocol_of(plain, legacy) == ("stk", "VALID")
    assert protocol_of(ppr, legacy) == ("ppr", "VALID")

    geometry = {"code_cover_min": 0.95, "code_retry_enabled": True, "code_retry_max_per_image": 1, "code_retry_reserve_ms": 500}
    box = [[100, 100], [400, 100], [400, 320], [100, 320]]
    quad = [[140, 140], [200, 140], [200, 200], [140, 200]]

    def reader(cand, enhance):
        assert enhance is False
        return [{"symbology": "QR", "payload": colon, "quad_raw": quad, "source": "test"}], box, 1

    observations, decided = resolve_image_codes(
        [{"candidate_id": "C1", "role_hint": "tpx", "polygon_raw": box}],
        reader,
        geometry,
        protocols,
        class_names=["supplier", "tpx"],
        protocol_version="fixture",
        raw_image_id="RAW",
        image_index=0,
        sha256="abc",
        remaining_ms=lambda: 5000,
    )
    assert decided[0]["role"] == "stk"
    assert decided[0]["role_status"] == "CONFIRMED"
    assert observations[0]["payload"] == colon
    assert observations[0]["payload_raw"] == colon
    assert observations[0]["protocol_status"] == "VALID"

    def mismatched(cand, enhance):
        assert enhance is False
        return [{"symbology": "QR", "payload": "STK", "quad_raw": quad, "source": "test"}], box, 1

    bad_obs, bad = resolve_image_codes(
        [{"candidate_id": "C2", "role_hint": "tpx", "polygon_raw": box}],
        mismatched,
        geometry,
        protocols,
        class_names=["supplier", "tpx"],
        protocol_version="fixture",
        raw_image_id="RAW",
        image_index=1,
        sha256="abc",
        remaining_ms=lambda: 5000,
    )
    assert bad[0]["role"] == "stk"
    assert bad[0]["role_status"] == "FORMAT_MISMATCH"
    assert "PROTOCOL_FORMAT_MISMATCH" in bad[0]["role_evidence"]
    assert bad[0]["code_attempts"]["retry"]["executed"] is False
    assert bad[0]["code_attempts"]["retry"]["reason"] == "FORMAT"
    assert bad_obs[0]["owner_status"] == "BOUND"
    assert bad_obs[0]["payload_raw"] == "STK"
    assert FORMAT_MISMATCH_TEXT == "已扫码并归属，码格式不符合配置"


def test_retry_recovers_tpx_and_stops_on_conflict_or_budget():
    from mie.adapters import merge_codes
    from mie.application.stages import resolve_image_codes

    protocols = {
        "stk": {"prefix": "STK-", "min_length": 8, "max_length": 64},
        "ppr": {"prefix": "PPR-", "min_length": 8, "max_length": 64},
    }
    geometry = {"code_cover_min": 0.95, "code_retry_enabled": True, "code_retry_max_per_image": 1, "code_retry_reserve_ms": 500}
    box = [[100, 100], [400, 100], [400, 320], [100, 320]]
    code = {"symbology": "QR", "payload": "STK-00001234", "quad_raw": [[140, 140], [200, 140], [200, 200], [140, 200]], "source": "test"}
    calls = []

    def reader(cand, enhance):
        calls.append((cand["candidate_id"], enhance))
        if enhance and cand["candidate_id"] == "C1":
            return [dict(code)], box, 3
        return [], box, 2

    observations, decided = resolve_image_codes(
        [{"candidate_id": "C1", "role_hint": "tpx", "polygon_raw": box}],
        reader,
        geometry,
        protocols,
        class_names=["supplier", "tpx"],
        protocol_version="fixture",
        raw_image_id="RAW",
        image_index=0,
        sha256="abc",
        remaining_ms=lambda: 5000,
    )
    assert decided[0]["role"] == "stk"
    assert decided[0]["role_status"] == "CONFIRMED"
    assert decided[0]["code_attempts"]["retry"]["executed"] is True
    assert observations[0]["owner_status"] == "BOUND"
    assert observations[0]["read_pass"] == "retry"
    assert observations[0]["raw_image_id"] == "RAW"

    calls.clear()
    _, skipped = resolve_image_codes(
        [{"candidate_id": "C1", "role_hint": "tpx", "polygon_raw": box}],
        reader,
        geometry,
        protocols,
        class_names=["supplier", "tpx"],
        protocol_version="fixture",
        raw_image_id="RAW",
        image_index=0,
        sha256="abc",
        remaining_ms=lambda: 100,
    )
    assert skipped[0]["role_status"] == "UNCERTAIN"
    assert skipped[0]["code_attempts"]["retry"]["reason"] == "BUDGET"
    assert all(not enhance for _, enhance in calls)

    inside = {"symbology": "QR", "payload": "STK-00001234", "quad_raw": [[20, 20], [80, 20], [80, 80], [20, 80]], "source": "test"}
    seen = []

    def conflicting(cand, enhance):
        seen.append((cand["candidate_id"], enhance))
        return [dict(inside)], box, 1

    conflict_obs, conflicted = resolve_image_codes(
        [
            {"candidate_id": "A", "role_hint": "tpx", "polygon_raw": [[0, 0], [100, 0], [100, 100], [0, 100]]},
            {"candidate_id": "B", "role_hint": "tpx", "polygon_raw": [[0, 0], [120, 0], [120, 120], [0, 120]]},
        ],
        conflicting,
        {**geometry, "code_retry_max_per_image": 2},
        protocols,
        class_names=["supplier", "tpx"],
        protocol_version="fixture",
        raw_image_id="RAW",
        image_index=1,
        sha256="abc",
        remaining_ms=lambda: 5000,
    )
    assert conflict_obs[0]["owner_status"] == "CONFLICT"
    assert {item["role_status"] for item in conflicted} == {"UNCERTAIN"}
    assert all(not enhance for _, enhance in seen)
    assert all(item["code_attempts"]["retry"]["reason"] == "CONFLICT" for item in conflicted)

    supplier_calls = []

    def supplier_reader(cand, enhance):
        supplier_calls.append(enhance)
        return [dict(code)], box, 1

    _, supplier = resolve_image_codes(
        [{"candidate_id": "S", "role_hint": "supplier", "polygon_raw": box}],
        supplier_reader,
        geometry,
        protocols,
        class_names=["supplier", "tpx"],
        protocol_version="fixture",
        raw_image_id="RAW",
        image_index=2,
        sha256="abc",
        remaining_ms=lambda: 5000,
    )
    assert supplier[0]["role_status"] == "UNCERTAIN"
    assert "CODE_ROLE_CONFLICT" in supplier[0]["role_evidence"]
    assert supplier_calls == [False]

    _, stk = resolve_image_codes(
        [{"candidate_id": "K", "role_hint": "stk", "polygon_raw": box}],
        lambda cand, enhance: ([], box, 1),
        geometry,
        protocols,
        class_names=["supplier", "stk", "ppr"],
        protocol_version="fixture",
        raw_image_id="RAW",
        image_index=3,
        sha256="abc",
        remaining_ms=lambda: 5000,
    )
    assert stk[0]["role"] == "stk"
    assert stk[0]["role_status"] == "UNCONFIRMED_RETRY"
    assert stk[0]["code_attempts"]["retry"]["executed"] is True

    near = {"payload": "STK-00001234", "quad_raw": [[0, 0], [10, 0], [10, 10], [0, 10]]}
    far = {"payload": "STK-00001234", "quad_raw": [[100, 100], [110, 100], [110, 110], [100, 110]]}
    assert len(merge_codes([near, dict(near), far])) == 2


def test_detector_manifest_must_match_onnx(tmp_path: Path):
    onnx = Path(__file__).resolve().parents[1] / "models" / "best.onnx"
    if not onnx.is_file():
        pytest.skip("没有随仓库提供的 best.onnx")
    pytest.importorskip("onnxruntime")
    from mie.adapters import Detector, FixtureCatalog

    good = Path(__file__).resolve().parents[1] / "models" / "best.manifest.json"
    matched = Detector(Settings(detector_onnx=onnx, detector_manifest=good, engine_mode="auto"), FixtureCatalog())
    assert matched.fault is None
    assert matched.backend == "onnx"
    assert matched.model["classes"] == ["supplier_label", "txp_label"]
    assert matched.model["roles"] == ["supplier", "tpx"]
    assert matched.model["class_order_verified"] is True

    swapped = tmp_path / "swapped.json"
    body = json.loads(good.read_text(encoding="utf-8"))
    body["classes"] = ["txp_label", "supplier_label"]
    swapped.write_text(json.dumps(body), encoding="utf-8")
    wrong = Detector(Settings(detector_onnx=onnx, detector_manifest=swapped, engine_mode="auto"), FixtureCatalog())
    assert wrong.fault["code"] == "DETECTOR_MANIFEST_MISMATCH"

    missing = tmp_path / "absent.json"
    absent = Detector(Settings(detector_onnx=onnx, detector_manifest=missing, engine_mode="auto"), FixtureCatalog())
    assert absent.fault["code"] == "DETECTOR_MANIFEST_INVALID"


def test_mismatched_detector_does_not_produce_verification(tmp_path: Path):
    onnx = Path(__file__).resolve().parents[1] / "models" / "best.onnx"
    if not onnx.is_file():
        pytest.skip("没有随仓库提供的 best.onnx")
    pytest.importorskip("onnxruntime")
    manifest = tmp_path / "three.json"
    manifest.write_text(json.dumps({
        "classes": ["supplier", "stk", "ppr"],
        "input_size": 640,
        "box_format": "cxcywh",
        "embedded_nms": False,
    }), encoding="utf-8")
    settings = Settings(
        data_dir=tmp_path / "data",
        db_path=tmp_path / "data" / "mie.sqlite",
        assets_dir=tmp_path / "data" / "assets",
        detector_onnx=onnx,
        detector_manifest=manifest,
        inline_runner=True,
    )
    app = create_app(settings)
    with TestClient(app) as mismatched:
        task_id = mismatched.post("/v1/tasks", json=_two_images()).json()["task_id"]
        done = mismatched.post(f"/v1/tasks/{task_id}/run-all")
        body = mismatched.get(f"/v1/tasks/{task_id}").json()
        stages = {item["stage_id"]: item for item in mismatched.get(f"/v1/tasks/{task_id}/stages").json()["stages"]}
    assert done.status_code == 202
    assert stages["DETECT"]["status"] == "FAILED"
    assert stages["DETECT"]["reason"] == "DETECTOR_MANIFEST_MISMATCH"
    assert stages["FINALIZE"]["status"] != "COMPLETED"
    assert body["verification_status"] is None
    assert body["supplier_label"] == []
    assert body["tpx_label"] == []
    assert stages["DETECT"]["outputs"]["images"] == []


def test_gpu_slot_is_single():
    from mie.adapters import GpuScheduler
    import threading

    gpu = GpuScheduler(1)
    current = {"n": 0, "max": 0}
    lock = threading.Lock()

    def work():
        ticket = gpu.acquire(0, 2)
        assert ticket is not None
        with lock:
            current["n"] += 1
            current["max"] = max(current["max"], current["n"])
        threading.Event().wait(0.05)
        with lock:
            current["n"] -= 1
        gpu.release(ticket)

    threads = [threading.Thread(target=work) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(3)
    assert current["max"] == 1


def _two_images() -> dict:
    return _task([_sharp_png(), _sharp_png()], order=True)


def _task(images: list[str], order: bool) -> dict:
    body = {
        "image_base64": images,
        "config": {"business_type": "material_preparation_verification", "enable_vlm_fallback": False, "qr_only": False},
    }
    if order:
        body["order_context"] = {"order_id": "ORD-260201", "order_line_id": "10"}
    return body


def _png(width: int, height: int, color: int = 180) -> str:
    image = Image.new("RGB", (width, height), (color, color, color))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _sharp_png() -> str:
    image = np.full((180, 240, 3), 170, np.uint8)
    cv2.rectangle(image, (20, 20), (200, 150), (20, 20, 20), 2)
    for y in range(30, 140, 4):
        cv2.line(image, (30, y), (190, y), (15, 15, 15), 1)
    ok, buf = cv2.imencode(".png", image)
    assert ok
    return base64.b64encode(buf.tobytes()).decode()


def _sample(sample_id: str, text: str, start: int, end: int, value: str, role: str) -> dict:
    return {
        "schema_version": 1,
        "sample_id": sample_id,
        "image": {"ref": f"{sample_id}.jpg", "sha256": "a" * 64, "width": 400, "height": 300, "space": "exif_normalized_raw"},
        "group": {"capture_batch": "B1", "material": "M", "supplier": "S"},
        "review_status": "APPROVED",
        "instances": [{
            "instance_id": "L1",
            "role": role,
            "role_basis": ["LOT_ANCHOR"],
            "visible_regions": [{"outer": [[10, 10], [200, 10], [200, 180], [10, 180]], "holes": []}],
            "occluded_regions": [],
            "ambiguous_regions": [],
            "blocks": [{"block_id": "B1", "text": text, "polygon_raw": [[20, 40], [180, 40], [180, 70], [20, 70]], "readability": "READABLE"}],
            "fields": [{"key": "batch_no", "value_raw": value, "visibility": "VISIBLE", "role_basis": "LOT_ANCHOR_SAME_LINE", "spans": [{"block_id": "B1", "start": start, "end": end}]}],
        }],
        "codes": [],
    }
