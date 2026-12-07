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
    assert {note["code"] for note in notes} >= {"VLM_ROLE_MISMATCH", "VLM_FIELD_REJECTED"}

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
    assert notes[0]["code"] == "VLM_PREFIX_UNRECOGNIZED"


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


def test_spaced_prefix_and_value_box_still_bind_the_same_line():
    blocks = [
        _block("B1", "品   名：佛手", (10, 10, 140, 20), 0),
        _block("B2", "批   号：", (10, 40, 70, 20), 1),
        _block("B3", "2026082601", (90, 40, 110, 20), 1),
        _block("B4", "净   重：25 kg", (10, 70, 140, 20), 2),
    ]
    spec = _spec(ocr_blocks=blocks, requested_fields=["material_name", "batch_no", "net_weight"])
    accepted, notes = _accept_vlm_fields([
        _field("material_name", "佛手", "品   名：佛手", (10, 10, 140, 20)),
        _field("batch_no", "2026082601", "2026082601", (90, 40, 110, 20)),
        _field("net_weight", "25 kg", "净   重：25 kg", (10, 70, 140, 20)),
    ], spec)
    assert notes == []
    by_key = {item["key"]: item for item in accepted}
    assert by_key["material_name"]["role_basis"] == "ANCHOR_SAME_LINE"
    assert by_key["batch_no"]["block_ids"] == ["B2", "B3"]
    assert by_key["net_weight"]["value_raw"] == "25 kg"


def test_weight_token_is_not_cut_out_of_a_longer_mass():
    spec = _spec(
        requested_fields=["net_weight"],
        ocr_blocks=[_block("B1", "净重：12 kg", (10, 40, 120, 20))],
    )
    accepted, notes = _accept_vlm_fields(
        [_field("net_weight", "2 kg", "净重：12 kg", (10, 40, 120, 20))],
        spec,
    )
    assert accepted == []
    assert notes[0]["code"] == "VLM_QUOTE_MISMATCH"


def test_far_prefix_is_not_the_same_line_and_producer_is_not_supplier():
    wide = _spec(
        requested_fields=["production_date", "supplier"],
        image_width=360,
        ocr_blocks=[
            _block("B1", "生产日期：", (10, 40, 70, 20), 1),
            _block("B2", "2026-08-26", (180, 40, 80, 20), 1),
            _block("B3", "生产者：甲公司", (10, 80, 140, 20), 2),
        ],
    )
    accepted, notes = _accept_vlm_fields([
        _field("production_date", "2026-08-26", "生产日期：2026-08-26", (180, 40, 80, 20)),
        _field("supplier", "甲公司", "生产者：甲公司", (10, 80, 140, 20)),
    ], wide)
    assert accepted == []
    assert {note["code"] for note in notes} == {"VLM_LINE_BIND_FAILED", "VLM_ROLE_MISMATCH"}
    assert notes[0]["detail"]["value_raw"]


def test_leading_space_on_the_next_line_keeps_the_date_role():
    spec = _spec(
        requested_fields=["production_date"],
        ocr_blocks=[_block("B1", "品名：佛手\n 生产日期：2026-08-26", (10, 10, 220, 48))],
    )
    accepted, notes = _accept_vlm_fields(
        [_field("production_date", "2026-08-26", "生产日期：2026-08-26", (10, 10, 220, 48))],
        spec,
    )
    assert notes == []
    assert accepted[0]["role_basis"] == "ANCHOR_SAME_LINE"


def test_timeout_falls_back_to_strong_ocr_without_touching_a_good_uie_field():
    from mie.application.stages import stage_verify

    name = {
        "block_id": "B1",
        "text": "品名：佛手",
        "confidence": 0.96,
        "polygon_raw": [[10, 10], [150, 10], [150, 30], [10, 30]],
        "line_id": 0,
    }
    date = {
        "block_id": "B2",
        "text": "生产日期：2026-08-26",
        "confidence": 0.95,
        "polygon_raw": [[10, 40], [220, 40], [220, 60], [10, 60]],
        "line_id": 1,
    }
    weak = {
        "block_id": "B3",
        "text": "批号：ABC",
        "confidence": 0.4,
        "polygon_raw": [[10, 70], [120, 70], [120, 90], [10, 90]],
        "line_id": 2,
    }
    label = {
        "label_id": "L1",
        "raw_image_id": "R1",
        "role": "supplier",
        "crop_status": "READY",
        "polygon_raw": [[0, 0], [400, 0], [400, 300], [0, 300]],
    }
    store = {
        "CROP": {"payload": {"labels": [label]}},
        "OCR": {"payload": {"documents": [{"label_id": "L1", "blocks": [name, date, weak]}]}},
        "EXTRACT": {"payload": {"labels": [{"label_id": "L1", "candidates": [{
            "key": "material_name",
            "value_raw": "佛手",
            "value": "佛手",
            "engine": "uie",
            "engine_score": 0.91,
            "ocr_score": 0.96,
            "role_basis": "UIE_SPAN",
            "polygon_raw": name["polygon_raw"],
            "block_ids": ["B1"],
            "evidence_ids": ["E-UIE"],
        }]}]}},
        "FIELD_VLM": {"payload": {"observations": [{
            "label_id": "L1",
            "trigger": "UIE_LOW_SCORE",
            "selected": True,
            "outcome": "VLM_TIMEOUT",
            "dispatch_state": "TIMED_OUT",
            "requested_fields": ["production_date", "batch_no"],
            "eligible_fields": [],
            "adopted_fields": [],
        }]}},
    }

    class Repo:
        def __init__(self):
            self.n = 0

        def latest_stage(self, task_id, stage_id):
            if stage_id in store:
                return {"output_ref": stage_id, "stage_revision": 1}
            return None

        def read_json(self, ref):
            return store.get(ref) or {}

        def next_counter(self, task_id, kind):
            self.n += 1
            return self.n

    task = {
        "task_id": "T",
        "config": {},
        "profile_snapshot": {
            "server": {"ocr_strong_fallback": True},
            "business": {"required_supplier_fields": ["material_name", "batch_no"]},
        },
    }
    done = stage_verify(task, Repo(), None, None, 1000)
    resolved = {item["key"]: item for item in done["payload"]["resolved"]["L1"]}
    assert resolved["material_name"]["status"] == "RECOGNIZED"
    assert resolved["material_name"]["source"] == "uie"
    assert resolved["production_date"]["status"] == "RECOGNIZED"
    assert resolved["production_date"]["source"] == "PaddleOCR"
    assert resolved["production_date"]["value"] == "2026-08-26"
    assert resolved["batch_no"]["status"] != "RECOGNIZED"
    evidence = next(item for item in done["payload"]["evidence"] if item.get("key") == "production_date" and item.get("acceptance") == "ACCEPTED")
    assert evidence["ocr_strong"] is True
    assert evidence["fallback_trigger"] == "VLM_TIMEOUT"


def test_queue_timeout_does_not_start_the_model_or_keep_the_quota(tmp_path):
    from mie.adapters import GpuScheduler, VlmCallError, VlmScheduler
    from mie.persistence import Database, Repository

    db = Database(tmp_path / "mie.sqlite")
    db.migrate()
    repo = Repository(db, tmp_path / "assets", tmp_path / "tasks")
    settings = Settings(commit_reserve_ms=0, vlm_hard_limit_ms=2000, vlm_queue_max_pending=4, gpu_max_running=1)
    gpu = GpuScheduler(1)
    held = gpu.acquire(0, 1)
    sched = VlmScheduler(repo, gpu, settings)
    calls = {"n": 0}

    def runner():
        calls["n"] += 1
        return ([], [])

    spec = {
        "task_id": "T",
        "raw_image_id": "R",
        "run_attempt": 1,
        "purpose": "FIELD_EVIDENCE",
        "stage_id": "FIELD_VLM",
        "stage_revision": 1,
        "label_id": "L",
        "deadline_perf": time.perf_counter() + 0.12,
    }
    timed = sched.submit(spec, runner)
    assert timed["state"] == "TIMED_OUT"
    assert timed["reason"] == "VLM_QUEUE_TIMEOUT"
    assert timed["value"] is None
    assert timed["attempts"] == 0
    assert timed["total_wait_ms"] >= 50
    assert calls["n"] == 0
    gpu.release(held)
    spec["deadline_perf"] = time.perf_counter() + 1
    done = sched.submit(spec, runner)
    assert done["state"] == "DONE"
    assert calls["n"] == 1

    def fail():
        raise VlmCallError("VLM_CONNECT_FAILED", "refused", phase="connect")

    spec["raw_image_id"] = "R2"
    spec["deadline_perf"] = time.perf_counter() + 1
    failed = sched.submit(spec, fail)
    assert failed["state"] == "FAILED"
    assert failed["reason"] == "VLM_CONNECT_FAILED"
    assert failed["value"] is None


def test_late_vlm_result_does_not_replace_the_timeout(tmp_path):
    from mie.adapters import GpuScheduler, VlmScheduler
    from mie.persistence import Database, Repository

    db = Database(tmp_path / "mie.sqlite")
    db.migrate()
    repo = Repository(db, tmp_path / "assets", tmp_path / "tasks")
    settings = Settings(commit_reserve_ms=0, vlm_hard_limit_ms=2000, gpu_max_running=1)
    sched = VlmScheduler(repo, GpuScheduler(1), settings)

    def slow():
        time.sleep(0.35)
        return ([{"key": "batch_no", "value_raw": "001"}], [])

    receipt = sched.submit(
        {
            "task_id": "T",
            "raw_image_id": "R",
            "run_attempt": 1,
            "purpose": "FIELD_EVIDENCE",
            "stage_id": "FIELD_VLM",
            "stage_revision": 1,
            "deadline_perf": time.perf_counter() + 0.08,
        },
        slow,
    )
    assert receipt["reason"] == "VLM_TIMEOUT"
    assert receipt["value"] is None
    time.sleep(0.45)
    row = repo.list_dispatches("T")["vlm"][0]
    assert row["state"] == "TIMED_OUT"
    assert int(row["model_started"] or 0) == 1


def test_http_failures_keep_their_own_reasons(monkeypatch):
    import httpx

    from mie.adapters import VlmCallError, _call_vlm_http

    def connect(url, payload, timeout):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr("mie.adapters._http_post", connect)
    settings = Settings(vlm_base_url="http://127.0.0.1:9", vlm_model="qwen2.5vl:7b")
    try:
        _call_vlm_http(settings, {"image_base64": "abc", "max_inference_ms": 200, "requested_fields": ["batch_no"]})
    except VlmCallError as exc:
        assert exc.code == "VLM_CONNECT_FAILED"
    else:
        raise AssertionError("connection failure should not look like an empty result")

    request = httpx.Request("POST", "http://127.0.0.1/v1/chat/completions")
    response = httpx.Response(404, request=request)

    def missing(url, payload, timeout):
        raise httpx.HTTPStatusError("missing", request=request, response=response)

    monkeypatch.setattr("mie.adapters._http_post", missing)
    try:
        _call_vlm_http(settings, {"image_base64": "abc", "max_inference_ms": 200, "requested_fields": ["batch_no"]})
    except VlmCallError as exc:
        assert exc.code == "VLM_MODEL_MISSING"
        assert exc.http_status == 404
    else:
        raise AssertionError("404 should stay a model failure")


def test_slow_vlm_inside_the_stage_budget_is_not_a_two_second_timeout(tmp_path, monkeypatch):
    """阶段预算还够时，超过 2 秒才返回的补读不能显示成「补证超时 · TIMED_OUT」。"""
    import httpx

    from mie.adapters import FixtureCatalog, GpuScheduler, VlmEngine, VlmScheduler
    from mie.application.stages import stage_field_vlm
    from mie.persistence import Database, Repository

    db = Database(tmp_path / "mie.sqlite")
    db.migrate()
    store = Repository(db, tmp_path / "assets", tmp_path / "tasks")
    settings = Settings(
        commit_reserve_ms=0,
        vlm_hard_limit_ms=2000,
        vlm_base_url="http://127.0.0.1:9",
        vlm_model="qwen2.5vl:7b",
        gpu_max_running=1,
    )
    seen = {}

    def post(url, payload, timeout, cancel=None):
        seen["timeout"] = timeout
        if timeout is not None and timeout <= 2.05:
            raise httpx.TimeoutException("read timed out")
        request = httpx.Request("POST", url)
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": '{"fields": []}'}}]},
            request=request,
        )

    monkeypatch.setattr("mie.adapters._post_vlm", post)
    monkeypatch.setattr(
        "mie.application.stages.load_bgr",
        lambda path: np.zeros((8, 8, 3), dtype=np.uint8),
    )
    label = {
        "label_id": "L1",
        "raw_image_id": "R1",
        "role": "supplier",
        "crop_status": "READY",
        "quality_status": "PASS",
        "polygon_raw": [[0, 0], [40, 0], [40, 20], [0, 20]],
        "sha256": "abc",
        "roi_ref": "roi",
    }
    route = {"entry": "VLM", "vlm_fields": ["batch_no"], "vlm_reason": "GATE_FAILED"}

    class StageRepo:
        def latest_stage(self, task_id, stage_id):
            if stage_id in {"EXTRACT", "OCR", "CROP"}:
                return {"stage_revision": 1, "output_ref": stage_id}
            return {"stage_revision": 1}

        def read_json(self, ref):
            if ref == "EXTRACT":
                return {"payload": {"labels": [{"label_id": "L1", "raw_image_id": "R1", "route": route, "candidates": []}]}}
            if ref == "OCR":
                return {"payload": {"documents": [{"label_id": "L1", "blocks": [{"block_id": "B1", "text": "批号", "confidence": 0.9}]}]}}
            if ref == "CROP":
                return {"payload": {"labels": [label]}}
            return {}

        def asset_path(self, ref, suffix):
            return "roi.png"

        def next_counter(self, task_id, kind):
            return 1

    engines = type("E", (), {
        "vlm": VlmEngine(settings, FixtureCatalog()),
        "vlm_sched": VlmScheduler(store, GpuScheduler(1), settings),
    })()
    task = {
        "task_id": "T",
        "config": {"enable_vlm_fallback": True},
        "run_attempt": 1,
        "profile_snapshot": {
            "server": {"enable_vlm_fallback_server": True},
            "business": {"required_supplier_fields": ["batch_no"], "recognition_fallback_fields": ["batch_no"]},
        },
    }
    done = stage_field_vlm(task, StageRepo(), engines, settings, 8000)
    plan = next(item for item in done["payload"]["observations"] if item.get("selected"))
    assert seen.get("timeout", 0) > 2.05, seen
    assert plan["dispatch_state"] == "DONE", plan
    assert plan["outcome"] != "VLM_TIMEOUT", plan


def test_comparison_record_marks_held_out_metrics_pending():
    record = comparison_record()
    assert set(record["groups"]) == {"A", "B", "C"}
    assert record["groups"]["A"]["acceptance"] == "legacy"
    assert record["groups"]["B"]["prompt_version"] == CURRENT_VERSION
    assert record["groups"]["C"]["acceptance"] == "strict"
    assert record["held_out"] == "待测"
    assert record["groups"]["C"]["metrics"]["correct_reads"]["status"] == "待测"
    assert record["groups"]["C"]["metrics"]["false_auto_pass"]["count"] is None
