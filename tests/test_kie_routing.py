"""文字分流：三道门、UIE 缺口一次补证、主流程不经过批次重读。"""

from __future__ import annotations

from mie.adapters.uie import UieUnavailable
from mie.application.project import channel_detail, kie_channel_of
from mie.application.stages import _extract_for_route, stage_extract, stage_field_vlm, stage_parseq
from mie.domain.common import FIELD_KEYS, RUN_ORDER, STAGE_IDS, STAGE_PREREQUISITES
from mie.recognition import decide_admission


def _block(text, confidence=0.96, block_id="B1"):
    return {
        "block_id": block_id,
        "text": text,
        "confidence": confidence,
        "polygon_raw": [[0, 0], [80, 0], [80, 16], [0, 16]],
        "line_id": 0,
        "column_id": 0,
    }


def _layout_ok():
    return {"status": "OK", "scores": {"a": 0.95, "c": 0.95}}


def _admit(blocks, **overrides):
    payload = {
        "layout_result": _layout_ok(),
        "thresholds": {"a": 0.5, "c": 0.5},
        "quality_status": "PASS",
        "crop_status": "READY",
        "occluded_ratio": 0.0,
    }
    payload.update(overrides)
    return decide_admission(blocks, **payload)


def test_three_gates_are_independent_and_exact_floor_passes():
    blocks = [_block("批次号：B20261207", 0.75)]
    opened = _admit(blocks)
    assert opened["entry"] == "UIE"
    assert [item["status"] for item in opened["gates"]] == ["PASS", "PASS", "PASS"]

    low_ocr = _admit([_block("批次号：B20261207", 0.749)])
    assert low_ocr["entry"] == "VLM"
    by_id = {item["gate_id"]: item for item in low_ocr["gates"]}
    assert by_id["ocr"]["status"] == "FAIL"
    assert by_id["ocr"]["reason"] == "LOW_CONFIDENCE"
    assert by_id["layout"]["status"] == "PASS"
    assert by_id["occlusion"]["status"] == "PASS"

    closed = _admit(blocks, layout_result={"status": "SKIPPED", "reason": "LAYOUT_MODE_OFF"})
    assert closed["entry"] == "VLM"
    assert closed["gates"][0]["reason"] == "LAYOUT_MODE_OFF"
    assert closed["gates"][1]["status"] == "PASS"

    occluded = _admit(blocks, occluded_ratio=0.45)
    assert occluded["entry"] == "VLM"
    assert occluded["gates"][2]["reason"] == "LARGE_OCCLUSION"
    assert _admit(blocks, occluded_ratio=0.449)["entry"] == "UIE"


def test_passing_uie_keeps_the_field_and_exact_score_is_enough():
    blocks = [_block("批次号：B20261207")]

    class Ready:
        def __init__(self, probability):
            self.probability = probability
            self.calls = 0

        def available(self):
            return True

        def extract(self, content, prompts, timeout_s=2.0):
            self.calls += 1
            start = content.index("B20261207")
            return [{"key": "batch_no", "text": "B20261207", "start": start, "end": start + 9, "probability": self.probability}]

    engine = Ready(0.75)
    decision = {"entry": "UIE", "requested_channel": "UIE", "targets": ["batch_no"], "reason_codes": [], "timings_ms": {}}
    fields = _extract_for_route(decision, blocks, (0, 0, 80, 16), type("E", (), {"uie": engine})(), 1000)
    assert engine.calls == 1
    assert decision["executed_channel"] == "UIE"
    assert decision["vlm_fields"] == []
    assert decision["vlm_reason"] is None
    assert fields[0]["engine"] == "uie"
    assert fields[0]["value"] == "B20261207"

    low = Ready(0.749)
    gap = {"entry": "UIE", "requested_channel": "UIE", "targets": ["batch_no", "net_weight"], "reason_codes": [], "timings_ms": {}}
    _extract_for_route(gap, blocks, (0, 0, 80, 16), type("E", (), {"uie": low})(), 1000)
    assert gap["vlm_fields"] == ["batch_no", "net_weight"]
    assert gap["vlm_reason"] == "UIE_GAP"
    assert {item["key"]: item["reason"] for item in gap["uie_scores"] if item["key"] in gap["vlm_fields"]}["batch_no"] == "BELOW_THRESHOLD"


def test_several_low_scores_share_one_reason():
    blocks = [_block("批次号：B20261207")]

    class Low:
        def available(self):
            return True

        def extract(self, content, prompts, timeout_s=2.0):
            batch = content.index("B20261207")
            return [
                {"key": "batch_no", "text": "B20261207", "start": batch, "end": batch + 9, "probability": 0.68},
                {"key": "batch_no", "text": "B20261207", "start": batch, "end": batch + 9, "probability": 0.62},
            ]

    decision = {"entry": "UIE", "requested_channel": "UIE", "targets": ["batch_no"], "reason_codes": [], "timings_ms": {}}
    fields = _extract_for_route(decision, blocks, (0, 0, 80, 16), type("E", (), {"uie": Low()})(), 1000)
    assert fields == []
    assert decision["vlm_fields"] == ["batch_no"]
    assert decision["vlm_reason"] == "UIE_LOW_SCORE"


def test_uie_failures_stay_distinct_and_do_not_fill_from_rules():
    blocks = [_block("批次号：B20261207")]

    def run(exc):
        class Boom:
            def available(self):
                return True

            def extract(self, content, prompts, timeout_s=2.0):
                raise exc

        decision = {"entry": "UIE", "requested_channel": "UIE", "targets": ["batch_no", "net_weight"], "reason_codes": [], "timings_ms": {}}
        fields = _extract_for_route(decision, blocks, (0, 0, 80, 16), type("E", (), {"uie": Boom()})(), 1000)
        return decision, fields

    missing, fields = run(UieUnavailable("UIE_ENGINE_UNAVAILABLE"))
    assert missing["vlm_reason"] == "UIE_ENGINE_UNAVAILABLE"
    timeout, _ = run(TimeoutError("timed out"))
    assert timeout["vlm_reason"] == "UIE_TIMEOUT"
    invalid, _ = run(ValueError("not json"))
    assert invalid["vlm_reason"] == "UIE_RESPONSE_INVALID"
    assert fields == []
    assert missing["vlm_fields"] == ["batch_no", "net_weight"]
    assert all(item["source"] == "NONE" for item in missing["field_sources"])


def test_missing_score_is_not_a_low_score():
    blocks = [_block("批次号：B20261207")]

    class Unscored:
        def available(self):
            return True

        def extract(self, content, prompts, timeout_s=2.0):
            start = content.index("B20261207")
            return [{"key": "batch_no", "text": "B20261207", "start": start, "end": start + 9, "probability": None}]

    decision = {"entry": "UIE", "requested_channel": "UIE", "targets": ["batch_no"], "reason_codes": [], "timings_ms": {}}
    _extract_for_route(decision, blocks, (0, 0, 80, 16), type("E", (), {"uie": Unscored()})(), 1000)
    assert decision["uie_scores"][0]["reason"] == "UIE_SCORE_MISSING"
    assert decision["vlm_reason"] == "UIE_SCORE_MISSING"


def test_closed_gate_skips_uie_and_open_gate_keeps_only_uie_fields():
    calls = {"uie": 0}

    class Uie:
        def available(self):
            return True

        def extract(self, content, prompts, timeout_s=2.0):
            calls["uie"] += 1
            start = content.index("B20261207")
            return [{"key": "batch_no", "text": "B20261207", "start": start, "end": start + 9, "probability": 0.96}]

    class Layout:
        def predict(self, *args, **kwargs):
            return {"status": "OK", "scores": {"a": 0.95, "c": 0.92}, "timings_ms": {}}

    engines = type("E", (), {"uie": Uie(), "layout": Layout()})()
    blocked = stage_extract(_snapshot("off"), _repo([_block("批次号：B20261207", 0.2)]), engines, None, 1000)
    route = blocked["payload"]["labels"][0]["route"]
    assert route["entry"] == "VLM"
    assert route["vlm_reason"] == "GATE_FAILED"
    assert "LOW_CONFIDENCE" in route["reason_codes"]
    assert blocked["payload"]["labels"][0]["candidates"] == []
    assert calls["uie"] == 0

    opened = stage_extract(_snapshot("shadow"), _repo([_block("批次号：B20261207", 0.96)]), engines, None, 1000)
    route = opened["payload"]["labels"][0]["route"]
    assert calls["uie"] == 1
    assert route["entry"] == "UIE"
    assert route["gates"][0]["status"] == "PASS"
    assert "batch_no" not in route["vlm_fields"]
    assert "net_weight" in route["vlm_fields"]
    assert opened["payload"]["labels"][0]["candidates"][0]["engine"] == "uie"


def test_vlm_stage_uses_the_route_and_keeps_receipts():
    route = {
        "entry": "UIE",
        "vlm_fields": ["batch_no", "net_weight"],
        "vlm_reason": "UIE_LOW_SCORE",
    }
    seen = {}

    class Vlm:
        def complete(self, payload):
            seen["fields"] = list(payload["requested_fields"])
            return [], []

    class Sched:
        def __init__(self):
            self.calls = 0

        def submit(self, spec, runner):
            self.calls += 1
            return {"state": "DONE", "reason": None, "queue_ms": 4, "inference_ms": 11, "value": runner()}

    sched = Sched()
    engines = type("E", (), {"vlm": Vlm(), "vlm_sched": sched})()
    done = stage_field_vlm(_vlm_task(True), _vlm_repo(route), engines, type("S", (), {"vlm_hard_limit_ms": 2000})(), 1000)
    assert sched.calls == 1
    assert seen["fields"] == ["batch_no", "net_weight"]
    plan = next(item for item in done["payload"]["observations"] if item.get("trigger") == "UIE_LOW_SCORE")
    assert plan["outcome"] == "VLM_EMPTY"
    assert plan["dispatch_state"] == "DONE"
    assert done["status"] == "COMPLETED"
    assert done["reason"] == "VLM_EMPTY"

    idle = stage_field_vlm(
        _vlm_task(True),
        _vlm_repo({"entry": "UIE", "vlm_fields": [], "vlm_reason": None}),
        engines,
        type("S", (), {"vlm_hard_limit_ms": 2000})(),
        1000,
    )
    assert idle["status"] == "SKIPPED"
    assert idle["reason"] == "VLM_NOT_NEEDED"
    assert sched.calls == 1

    class Timeout:
        def submit(self, spec, runner):
            return {"state": "TIMED_OUT", "reason": "VLM_TIMEOUT", "queue_ms": 8, "inference_ms": 2000, "value": None}

    timed = stage_field_vlm(
        _vlm_task(True),
        _vlm_repo({"entry": "VLM", "vlm_fields": ["material_name"], "vlm_reason": "GATE_FAILED"}),
        type("E", (), {"vlm": Vlm(), "vlm_sched": Timeout()})(),
        type("S", (), {"vlm_hard_limit_ms": 2000})(),
        1000,
    )
    assert timed["status"] == "COMPLETED"
    assert timed["reason"] == "VLM_TIMEOUT"
    assert timed["payload"]["observations"][0]["outcome"] == "VLM_TIMEOUT"

    disabled = stage_field_vlm(
        _vlm_task(False),
        _vlm_repo({"entry": "VLM", "vlm_fields": ["material_name"], "vlm_reason": "GATE_FAILED"}),
        engines,
        type("S", (), {"vlm_hard_limit_ms": 2000})(),
        1000,
    )
    assert disabled["status"] == "SKIPPED"
    assert disabled["reason"] == "VLM_DISABLED"
    assert disabled["payload"]["observations"][0]["requested_fields"] == ["material_name"]
    assert disabled["payload"]["observations"][0]["outcome"] == "VLM_DISABLED"


def test_parseq_is_out_of_the_main_route_until_the_diagnostic_switch():
    task = {"task_id": "T", "config": {}, "profile_snapshot": {"server": {"enable_parseq": True}}}
    skipped = stage_parseq(task, None, None, None, 1000)
    assert skipped["status"] == "SKIPPED"
    assert skipped["reason"] == "PARSEQ_NOT_IN_ROUTE"
    assert skipped["payload"]["applicable"] is False

    class Empty:
        def latest_stage(self, task_id, stage_id):
            return None

    diagnostic = dict(task)
    diagnostic["config"] = {"parseq_diagnostic": True}
    reached = stage_parseq(diagnostic, Empty(), None, None, 1000)
    assert reached["reason"] == "NO_ELIGIBLE_LINES"


def test_run_order_reaches_vlm_before_parseq():
    assert STAGE_PREREQUISITES["FIELD_VLM"] == ["EXTRACT"]
    assert RUN_ORDER.index("FIELD_VLM") < RUN_ORDER.index("PARSEQ")
    assert STAGE_IDS.index("PARSEQ") < STAGE_IDS.index("FIELD_VLM")


def test_channel_summary_keeps_each_path_and_adopted_vlm_fields():
    uie = channel_detail(
        {"label_id": "L1", "raw_image_id": "R1"},
        {"entry": "UIE", "executed_channel": "UIE", "requested_channel": "UIE", "base_channel": "UIE", "vlm_fields": [], "gates": [{"gate_id": "ocr", "status": "PASS"}]},
        {"status": "SKIPPED", "reason": "VLM_NOT_NEEDED"},
        [{"label_id": "L1", "trigger": "NONE", "outcome": "VLM_NOT_NEEDED"}],
        [],
    )
    direct = channel_detail(
        {"label_id": "L2", "raw_image_id": "R1"},
        {"entry": "VLM", "vlm_fields": ["batch_no"], "vlm_reason": "GATE_FAILED", "executed_channel": "VLM", "requested_channel": "VLM", "base_channel": "VLM"},
        {"status": "COMPLETED", "reason": "VLM_TIMEOUT"},
        [{"label_id": "L2", "trigger": "GATE_FAILED", "outcome": "VLM_TIMEOUT", "dispatch_state": "TIMED_OUT", "requested_fields": ["batch_no"]}],
        [],
    )
    mixed = channel_detail(
        {"label_id": "L3", "raw_image_id": "R2"},
        {"entry": "UIE", "vlm_fields": ["net_weight"], "vlm_reason": "UIE_LOW_SCORE", "executed_channel": "UIE+VLM"},
        {"status": "COMPLETED"},
        [{"label_id": "L3", "trigger": "UIE_LOW_SCORE", "outcome": "ACCEPTED", "returned_fields": ["net_weight"], "dispatch_state": "DONE"}],
        [{"label_id": "L3", "key": "net_weight", "acceptance": "ACCEPTED", "vlm_origin": True, "source": "Qwen2.5-VL"}],
    )
    assert uie["path"] == "UIE"
    assert uie["field_vlm_status"] == "VLM_NOT_NEEDED"
    assert direct["path"] == "VLM"
    assert direct["field_vlm_status"] == "VLM_TIMEOUT"
    assert direct["resolved_by_vlm"] == []
    assert mixed["path"] == "UIE+VLM"
    assert mixed["resolved_by_vlm"] == ["net_weight"]
    assert kie_channel_of([uie["path"]]) == "UIE"
    assert kie_channel_of([direct["path"]]) == "VLM"
    assert kie_channel_of([uie["path"], mixed["path"]]) == "UIE+VLM"
    assert kie_channel_of([direct["path"], uie["path"]]) == "MIXED"
    assert kie_channel_of([uie["path"]], qr_only=True) == "SKIPPED"
    missing = channel_detail({"label_id": "L4", "raw_image_id": "R4"}, {}, None, [], [])
    assert missing["field_vlm_status"] == "无执行记录"


def _snapshot(mode):
    return {
        "task_id": "T",
        "config": {},
        "profile_snapshot": {
            "layout": {"mode": mode, "available": True, "thresholds": {"a": 0.5, "c": 0.5}, "release_id": "rel", "max_ms": 500},
            "business": {"recognition_fallback_fields": list(FIELD_KEYS), "required_supplier_fields": ["material_name", "batch_no"]},
            "geometry_profile": {"version": 1},
        },
    }


def _repo(blocks):
    label = {
        "label_id": "L1",
        "raw_image_id": "R1",
        "role": "supplier",
        "crop_status": "READY",
        "quality_status": "PASS",
        "polygon_raw": [[0, 0], [400, 0], [400, 300], [0, 300]],
        "sha256": "abc",
    }

    class Repo:
        def __init__(self):
            self.n = 0

        def latest_stage(self, task_id, stage_id):
            if stage_id == "OCR":
                return {"stage_revision": 1, "output_ref": "OCR"}
            if stage_id == "CROP":
                return {"stage_revision": 1, "output_ref": "CROP"}
            return {"stage_revision": 1}

        def read_json(self, ref):
            if ref == "OCR":
                return {"payload": {"documents": [{"label_id": "L1", "blocks": blocks}]}}
            if ref == "CROP":
                return {"payload": {"labels": [label]}}
            return {}

        def next_counter(self, task_id, kind):
            self.n += 1
            return self.n

    return Repo()


def _vlm_task(enabled):
    return {
        "task_id": "T",
        "config": {"enable_vlm_fallback": enabled},
        "run_attempt": 1,
        "profile_snapshot": {
            "server": {"enable_vlm_fallback_server": True},
            "business": {"required_supplier_fields": ["material_name", "batch_no"], "recognition_fallback_fields": list(FIELD_KEYS)},
        },
    }


def _vlm_repo(route):
    label = {
        "label_id": "L1",
        "raw_image_id": "R1",
        "role": "supplier",
        "crop_status": "READY",
        "quality_status": "PASS",
        "polygon_raw": [[0, 0], [40, 0], [40, 20], [0, 20]],
        "sha256": "abc",
    }

    class Repo:
        def latest_stage(self, task_id, stage_id):
            if stage_id in {"EXTRACT", "OCR", "CROP"}:
                return {"stage_revision": 1, "output_ref": stage_id}
            return {"stage_revision": 1}

        def read_json(self, ref):
            if ref == "EXTRACT":
                return {"payload": {"labels": [{"label_id": "L1", "raw_image_id": "R1", "route": route, "candidates": []}]}}
            if ref == "OCR":
                return {"payload": {"documents": [{"label_id": "L1", "blocks": [_block("品名：雪梨")]}]}}
            if ref == "CROP":
                return {"payload": {"labels": [label]}}
            return {}

        def next_counter(self, task_id, kind):
            return 1

    return Repo()
