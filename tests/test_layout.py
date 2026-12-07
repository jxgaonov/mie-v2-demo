from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from mie.application import frozen_profile
from mie.application.stages import _extract_for_route
from mie.config import Settings
from mie.recognition import build_checks, candidates_from_uie, decide_route, serialize_ocr
from mie.recognition.layout import forward, init_weights, rasterize, sha256_file
from mie.tools.dataset import replay_ocr
from mie.tools.layout_train import fit_release, verify_release


def test_rasterize_letterboxes_and_keeps_low_confidence_polygons():
    image = np.zeros((20, 30, 3), np.uint8)
    image[:] = (255, 255, 255)
    label, ocr = rasterize(image, [[[2, 2], [12, 2], [12, 10], [2, 10]]])
    assert label.shape == (1, 1, 128, 256)
    assert ocr.shape == label.shape
    assert label.dtype == np.float32
    assert float(label[0, 0, 0, 0]) == 0
    assert float(label.max()) > 0.9
    assert float(ocr.max()) == 1
    assert float(ocr.sum()) > 0


def test_forward_matches_contract_shape():
    label = np.zeros((1, 1, 128, 256), np.float32)
    ocr = np.zeros_like(label)
    logit_a, logit_c = forward(label, ocr, init_weights(1))
    assert logit_a.shape == (1, 1)
    assert logit_c.shape == (1, 1)
    assert np.isfinite(logit_a).all() and np.isfinite(logit_c).all()


def test_gates_skip_layout_and_shadow_does_not_request_uie():
    blocks = [{"block_id": "B1", "text": "批次号", "confidence": 0.2, "polygon_raw": [[0, 0], [4, 0], [4, 4], [0, 4]]}]
    checks = build_checks(
        blocks,
        quality_status="PASS",
        crop_status="READY",
        occluded_ratio=0,
        uie_requires_code=False,
        code_ready=None,
        layout_result={"status": "OK", "scores": {"a": 0.99, "c": 0.99}},
        thresholds={"a": 0.5, "c": 0.5},
    )
    assert [item["status"] for item in checks if item["check_id"] in {"A", "C"}] == ["SKIPPED", "SKIPPED"]
    assert checks[0]["reason"] == "LOW_CONFIDENCE"
    assert checks[0]["observed"] is None
    high = [{"block_id": "B1", "text": "批次号", "confidence": 0.95, "polygon_raw": [[0, 0], [4, 0], [4, 4], [0, 4]]}]
    passed = build_checks(
        high,
        quality_status="PASS",
        crop_status="READY",
        occluded_ratio=0,
        uie_requires_code=False,
        code_ready=None,
        layout_result={"status": "OK", "scores": {"a": 0.99, "c": 0.99}},
        thresholds={"a": 0.5, "c": 0.5},
    )
    shadow = decide_route(passed, mode="shadow")
    enforce = decide_route(passed, mode="enforce")
    assert shadow["requested_channel"] == "RULE"
    assert enforce["requested_channel"] == "UIE"
    low_c = build_checks(
        high,
        quality_status="PASS",
        crop_status="READY",
        occluded_ratio=0,
        uie_requires_code=False,
        code_ready=None,
        layout_result={"status": "OK", "scores": {"a": 0.99, "c": 0.2}},
        thresholds={"a": 0.5, "c": 0.5},
    )
    assert low_c[0]["status"] == "PASS"
    assert low_c[2]["status"] == "FAIL"
    assert low_c[2]["reason"] == "LAYOUT_STRUCTURE_LOW"


def test_uie_uses_returned_span_and_falls_back_when_unavailable():
    blocks = [
        {"block_id": "B1", "text": "批次号：00123", "polygon_raw": [[0, 0], [10, 0], [10, 8], [0, 8]], "confidence": 0.9, "line_id": 0},
        {"block_id": "B2", "text": "订单号：00123", "polygon_raw": [[0, 20], [10, 20], [10, 28], [0, 28]], "confidence": 0.9, "line_id": 1},
    ]
    content, char_map = serialize_ocr(blocks)
    start = content.index("00123")
    found = candidates_from_uie(
        content,
        char_map,
        [{"key": "batch_no", "text": "00123", "start": start, "end": start + 5, "probability": 0.91}],
        blocks,
    )
    assert found[0]["block_ids"] == ["B1"]
    assert found[0]["engine"] == "uie"

    class Ready:
        def extract(self, content, prompts, timeout_s=2.0):
            return [{"key": "batch_no", "text": "00123", "start": start, "end": start + 5, "probability": 0.91}]

    from mie.adapters.uie import UieUnavailable

    class Down:
        def extract(self, content, prompts, timeout_s=2.0):
            raise UieUnavailable("UIE_ENGINE_UNAVAILABLE")

    fresh = {"requested_channel": "UIE", "reason_codes": [], "timings_ms": {}}
    ruled = _extract_for_route(fresh, blocks, (0, 0, 10, 30), type("E", (), {"uie": Down()})(), 1000)
    assert fresh["executed_channel"] == "UIE_FAILED"
    assert fresh["base_channel"] == "UIE"
    assert fresh["vlm_reason"] == "UIE_ENGINE_UNAVAILABLE"
    assert ruled == []
    accepted = {"requested_channel": "UIE", "reason_codes": [], "timings_ms": {}}
    fields = _extract_for_route(accepted, blocks, (0, 0, 10, 30), type("E", (), {"uie": Ready()})(), 1000)
    assert accepted["executed_channel"] == "UIE+VLM"
    assert fields[0]["block_ids"] == ["B1"]
    assert "batch_no" not in accepted["vlm_fields"]


def test_mode_off_snapshot_does_not_require_model(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("MIE_LAYOUT_MODE", raising=False)
    settings = Settings(
        data_dir=tmp_path,
        db_path=tmp_path / "mie.sqlite",
        assets_dir=tmp_path / "assets",
        detector_onnx=tmp_path / "missing.onnx",
        layout_mode="off",
        layout_model=tmp_path / "absent.onnx",
        layout_manifest=tmp_path / "absent.json",
    )
    profile = frozen_profile("material_preparation_verification", settings)
    assert "templates" not in profile
    assert profile["layout"]["reason"] == "LAYOUT_MODE_OFF"
    assert profile["layout"]["available"] is False


def test_geometry_profile_path_comes_from_settings(tmp_path: Path, monkeypatch):
    source = json.loads(Path("mie/resources/geometry_profile.json").read_text(encoding="utf-8"))
    source["version"] = "geometry-from-env"
    path = tmp_path / "geometry.json"
    path.write_text(json.dumps(source), encoding="utf-8")
    monkeypatch.setenv("MIE_GEOMETRY_PROFILE", str(path))
    image = tmp_path / "shot.png"
    cv2.imwrite(str(image), np.full((80, 120, 3), 240, np.uint8))
    sample = {
        "sample_id": "R",
        "review_status": "APPROVED",
        "image": {"path": "shot.png", "width": 120, "height": 80, "sha256": "ab" * 32},
        "instances": [{
            "instance_id": "G1",
            "role": "supplier",
            "template_id": "OLD",
            "baseline_eligible": True,
            "visible_regions": [{"outer": [[10, 10], [80, 10], [80, 60], [10, 60]]}],
            "occluded_regions": [],
            "ambiguous_regions": [],
            "anchors": [],
        }],
    }
    rows = replay_ocr([sample], tmp_path, reader=lambda roi, _a, _b: ([], []), ocr_signature="ocr-test")
    assert rows[0]["geometry_profile_version"] == "geometry-from-env"


def test_fit_refuses_enforce_without_negatives_and_verifies_bundle(tmp_path: Path):
    images = tmp_path / "images"
    images.mkdir()
    _write_sheet(images / "pos.png", 255)
    _write_sheet(images / "neg.png", 0)
    records = []
    for index in range(4):
        records.append(_record(f"P{index}", "pos.png", "train", 1, 1))
    records.append(_record("N0", "neg.png", "val", 1, 1))
    dataset = tmp_path / "set"
    dataset.mkdir()
    (dataset / "records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    refused = fit_release(
        dataset,
        tmp_path / "refused",
        images,
        max_false_admit=0.2,
        min_coverage=0.5,
        min_samples=2,
        steps=5,
    )
    assert refused["manifest"]["enforce_allowed"] is False
    assert verify_release(tmp_path / "refused")["ok"]

    both = list(records)
    both.append(_record("N1", "neg.png", "train", 0, 0))
    both.append(_record("N2", "neg.png", "val", 0, 0))
    both.append(_record("P4", "pos.png", "val", 1, 1))
    richer = tmp_path / "rich"
    richer.mkdir()
    (richer / "records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in both), encoding="utf-8")
    fitted = fit_release(
        richer,
        tmp_path / "release",
        images,
        max_false_admit=1.0,
        min_coverage=0.0,
        min_samples=2,
        steps=8,
    )
    checked = verify_release(tmp_path / "release")
    assert checked["ok"]
    manifest = json.loads((tmp_path / "release" / "layout.manifest.json").read_text(encoding="utf-8"))
    if manifest["enforce_allowed"]:
        assert 0 < manifest["thresholds"]["a"] < 1
        assert 0 < manifest["thresholds"]["c"] < 1


def _write_sheet(path: Path, color: int) -> None:
    cv2.imwrite(str(path), np.full((80, 120, 3), color, np.uint8))


def _record(sample_id: str, image: str, split: str, support: int, structure: int) -> dict:
    return {
        "sample_id": sample_id,
        "instance_id": "G1",
        "group_id": 1,
        "split": split,
        "image_path": image,
        "layout_support": support,
        "structure_complete": structure,
        "polygon_raw": [[8, 8], [100, 8], [100, 64], [8, 64]],
        "ocr_signature": "ocr-test",
        "geometry_profile_version": "geometry-demo-1",
        "blocks": [{"text": "批次号", "confidence": 0.9, "polygon_roi": [[4, 4], [30, 4], [30, 16], [4, 16]]}],
    }


def test_onnx_export_matches_npz_and_publishes_onnx_manifest(tmp_path: Path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    images = tmp_path / "images"
    images.mkdir()
    _write_sheet(images / "pos.png", 255)
    _write_sheet(images / "neg.png", 0)
    records = [_record(f"P{index}", "pos.png", "train", 1, 1) for index in range(4)]
    records.append(_record("P4", "pos.png", "val", 1, 1))
    records.append(_record("N0", "neg.png", "val", 0, 0))
    records.append(_record("N1", "neg.png", "train", 0, 0))
    dataset = tmp_path / "set"
    dataset.mkdir()
    (dataset / "records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    fitted = fit_release(
        dataset,
        tmp_path / "release",
        images,
        max_false_admit=1.0,
        min_coverage=0.0,
        min_samples=2,
        steps=5,
        onnx=True,
    )
    assert fitted["report"]["onnx_exported"] is True
    manifest = json.loads((tmp_path / "release" / "layout.manifest.json").read_text(encoding="utf-8"))
    assert manifest["model_file"] == "layout.onnx"
    model = tmp_path / "release" / "layout.onnx"
    assert model.is_file() and (tmp_path / "release" / "layout.npz").is_file()
    assert sha256_file(model) == manifest["model_sha256"]
    checked = verify_release(tmp_path / "release")
    assert checked["ok"] and checked["onnx_compared"] is True
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    assert {item.name for item in session.get_inputs()} == {"label_image", "ocr_map"}
    assert {item.name for item in session.get_outputs()} == {"layout_supported_logit", "structure_complete_logit"}


