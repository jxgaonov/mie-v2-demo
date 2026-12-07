from __future__ import annotations

import base64

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from mie.api.app import create_app
from mie.application.stages import stage_crop
from mie.config import Settings
from mie.imaging.geometry import scale_matrix, work_size_for
from mie.imaging.labels import (
    build_visible_mask,
    mask_regions,
    occlusion_sets,
    polygon_bounds,
    rasterize_visible_mask,
    warp_safe_roi,
)
from mie.imaging.quality import inspect_image, project_defect_polygon


GEOMETRY = {
    "max_canvas_side": 1600,
    "affine_tilt_deg": 5.0,
    "mapping_error_px": 2.0,
    "neutral_bgr": [114, 114, 114],
    "min_safe_pixels": 64,
}


def test_local_mask_matches_full_raster_including_fractional_vertices():
    polygon = [[10.6, 10.4], [100.6, 10.2], [100.4, 80.6], [10.2, 80.4]]
    hole = [[40.2, 30.6], [70.4, 30.2], [70.6, 55.4], [40.8, 55.2]]
    full = build_visible_mask(120, 90, polygon, [hole], [])
    local = rasterize_visible_mask(120, 90, polygon, [hole], [])
    assert local is not None
    left, top = local["origin"]
    height, width = local["mask"].shape[:2]
    assert np.array_equal(full[top : top + height, left : left + width], local["mask"])
    assert int(local["mask"][int(round(45 - top)), int(round(50 - left))]) == 0
    assert int(local["mask"][int(round(20 - top)), int(round(20 - left))]) == 255
    local_bounds = sorted(tuple(round(v, 1) for v in polygon_bounds(item["outer"])) for item in mask_regions(local["mask"], local["origin"]))
    full_bounds = sorted(tuple(round(v, 1) for v in polygon_bounds(item["outer"])) for item in mask_regions(full))
    assert local_bounds == full_bounds


def test_horizontal_slice_matches_masked_pixels_and_historical_matrix():
    image = np.full((800, 1000, 3), 30, np.uint8)
    cv2.rectangle(image, (100, 80), (540, 380), (20, 180, 40), -1)
    cv2.putText(image, "LOT", (140, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (240, 240, 240), 2)
    polygon = [[100, 80], [540, 80], [540, 380], [100, 380]]
    full = build_visible_mask(1000, 800, polygon, [], [])
    warped = warp_safe_roi(image, polygon, full, GEOMETRY)
    assert warped["crop_status"] == "READY"
    assert warped["geometry_method"] == "SLICE"
    assert warped["raw_to_roi"] == pytest.approx(scale_matrix(1, 1, -100, -80))
    neutral = np.array([114, 114, 114], np.uint8)
    expected = image[80:380, 100:540].copy()
    expected[full[80:380, 100:540] == 0] = neutral
    assert warped["roi_size_px"] == [440, 300]
    assert np.array_equal(warped["image"], expected)
    assert np.array_equal(warped["mask"], full[80:380, 100:540])


def test_rotated_and_scaled_windows_match_full_image_warp():
    image = np.full((900, 1200, 3), 40, np.uint8)
    polygon = [[180, 140], [760, 210], [700, 560], [120, 490]]
    full = build_visible_mask(1200, 900, polygon, [], [])
    warped = warp_safe_roi(image, polygon, full, GEOMETRY)
    legacy = _legacy_warp(image, polygon, full, GEOMETRY)
    assert warped["crop_status"] == "READY"
    assert warped["geometry_method"] == "AFFINE"
    assert warped["raw_to_roi"] == pytest.approx(legacy["raw_to_roi"])
    assert warped["roi_to_raw"] == pytest.approx(legacy["roi_to_raw"])
    assert np.array_equal(warped["mask"], legacy["mask"])
    assert int(np.abs(warped["image"].astype(int) - legacy["image"].astype(int)).max()) <= 1
    neutral = np.array(GEOMETRY["neutral_bgr"], np.uint8)
    assert np.all(warped["image"][warped["mask"] == 0] == neutral)

    wide = np.full((900, 2200, 3), 50, np.uint8)
    wide_poly = [[40, 30], [2100, 30], [2100, 420], [40, 420]]
    wide_mask = build_visible_mask(2200, 900, wide_poly, [], [])
    scaled = warp_safe_roi(wide, wide_poly, wide_mask, GEOMETRY)
    scaled_legacy = _legacy_warp(wide, wide_poly, wide_mask, GEOMETRY)
    assert scaled["geometry_method"] == "SLICE"
    assert scaled["roi_size_px"][0] <= 1600
    assert np.array_equal(scaled["image"], scaled_legacy["image"])
    assert np.array_equal(scaled["mask"], scaled_legacy["mask"])


def test_overlap_hole_and_partial_frame_keep_raw_coordinates():
    image = np.full((400, 500, 3), 70, np.uint8)
    first = [[40, 40], [220, 40], [220, 200], [40, 200]]
    second = [[180, 80], [360, 80], [360, 240], [180, 240]]
    labels = [
        {"candidate_id": "A", "polygon_raw": first},
        {"candidate_id": "B", "polygon_raw": second},
    ]
    extra = occlusion_sets(labels)["A"]
    local = rasterize_visible_mask(500, 400, first, extra["occluders"], extra["ambiguous"])
    assert local is not None
    overlap_x = int(round(200 - local["origin"][0]))
    overlap_y = int(round(100 - local["origin"][1]))
    assert int(local["mask"][overlap_y, overlap_x]) == 0
    warped = warp_safe_roi(image, first, local["mask"], GEOMETRY, mask_origin=local["origin"])
    assert warped["crop_status"] == "READY"
    neutral = np.array(GEOMETRY["neutral_bgr"], np.uint8)
    assert np.all(warped["image"][warped["mask"] == 0] == neutral)
    regions = mask_regions(local["mask"], local["origin"])
    assert regions
    assert min(point[0] for point in regions[0]["outer"]) >= 30

    partial = [[-30, 20], [120, 20], [120, 160], [-30, 160]]
    partial_mask = build_visible_mask(500, 400, partial, [], [])
    cropped = warp_safe_roi(image, partial, partial_mask, GEOMETRY)
    assert cropped["crop_status"] in {"READY", "UNAVAILABLE"}
    if cropped["crop_status"] == "READY":
        assert cropped["image"].shape[1] == cropped["roi_size_px"][0]
        assert np.all(cropped["image"][cropped["mask"] == 0] == neutral)


def test_empty_candidates_do_not_decode_the_raw_image(monkeypatch):
    calls = []
    monkeypatch.setattr("mie.application.stages.load_bgr", lambda path: calls.append(path) or np.zeros((4, 4, 3), np.uint8))

    class Repo:
        def latest_stage(self, task_id, stage_id):
            return {"output_ref": stage_id}

        def read_json(self, ref):
            if ref == "DETECT":
                return {"payload": {"images": [
                    {"raw_image_id": "A", "candidates": [], "skipped": "RETAKE"},
                    {"raw_image_id": "B", "candidates": []},
                ]}}
            return {"payload": {"images": []}}

        def list_images(self, task_id):
            return []

    task = {
        "task_id": "T",
        "caller_id": "demo",
        "profile_snapshot": {"geometry_profile": GEOMETRY, "business": {"protocols": {}}},
    }
    result = stage_crop(task, Repo(), None, None, 1000)
    assert result["status"] == "COMPLETED"
    assert calls == []
    rows = result["payload"]["timings_ms"]["images"]
    assert [item["skip_reason"] for item in rows] == ["RETAKE", "NO_CANDIDATES"]
    assert rows[0]["raw_load_ms"] is None
    assert result["payload"]["labels"] == []


def test_tiered_quality_confirms_retake_and_keeps_raw_size():
    profile = {
        "version": "quality-test",
        "metric_mode": "tiered",
        "metric_size": 960,
        "focus_roi": [0.1, 0.1, 0.9, 0.9],
        "blur_floor": 12.0,
        "bright_clip_fraction": 0.45,
        "dark_clip_fraction": 0.45,
        "glare_region_limit": 0.28,
        "retake_evidence_rules": ["SEVERE_BLUR", "SEVERE_EXPOSURE", "REQUIRED_REGION_OUT_OF_FRAME"],
        "tiered": {"calibrated": False, "min_long_side": 960, "min_short_side": 64, "confirm_retake_full": True},
    }
    sharp = _pattern(1400, 900)
    work_w, work_h, matrix = work_size_for(1400, 900, 960)
    work = cv2.resize(sharp, (work_w, work_h), interpolation=cv2.INTER_AREA)
    timings = {}
    passed = inspect_image(sharp, profile, work_bgr=work, work_to_raw=matrix, timings=timings)
    assert passed["quality_status"] in {"PASS", "PASS_WITH_WARNING"}
    assert passed["metrics"]["width"] == 1400
    assert passed["metrics"]["height"] == 900
    assert passed["diagnostics"]["compute_size"] == [work_w, work_h]
    assert passed["diagnostics"]["source"] == "work"
    assert passed["diagnostics"]["recompute_reason"] is None
    assert timings["focus_ms"] is not None
    assert timings["full_focus_ms"] is None

    flat = np.full(sharp.shape, 128, np.uint8)
    flat_work = cv2.resize(flat, (work_w, work_h), interpolation=cv2.INTER_AREA)
    flat_timings = {}
    rejected = inspect_image(flat, profile, work_bgr=flat_work, work_to_raw=matrix, timings=flat_timings)
    assert rejected["quality_status"] == "RETAKE"
    assert rejected["diagnostics"]["source"] == "full"
    assert rejected["diagnostics"]["recompute_reason"] == "PROPOSED_RETAKE"
    assert rejected["metrics"]["width"] == 1400
    assert rejected["metrics"]["height"] == 900
    assert flat_timings["full_focus_ms"] is not None
    assert all(0 <= point[0] <= 1399 and 0 <= point[1] <= 899 for defect in rejected["defects"] for point in defect["polygon_raw"])

    small = inspect_image(np.full((180, 240, 3), 128, np.uint8), profile, recompute_reason="LOW_RESOLUTION")
    assert small["diagnostics"]["source"] == "full"
    assert small["diagnostics"]["recompute_reason"] == "LOW_RESOLUTION"
    narrow = inspect_image(np.full((20, 2000, 3), 128, np.uint8), profile, recompute_reason="NARROW")
    assert narrow["diagnostics"]["recompute_reason"] == "NARROW"
    historical = inspect_image(sharp, {**profile, "metric_mode": "full"})
    assert historical["diagnostics"]["metric_mode"] == "full"
    assert historical["diagnostics"]["source"] == "full"
    assert historical["diagnostics"]["recompute_reason"] is None


def test_defect_polygon_projects_back_to_raw_edges():
    matrix = [2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0]
    full = project_defect_polygon([[0, 0], [959, 0], [959, 719], [0, 719]], matrix, 1920, 1440, 960, 720)
    assert full[0] == [0, 0]
    assert full[2][0] == 1919
    assert full[2][1] == 1439
    box = project_defect_polygon([[10, 20], [30, 20], [30, 40], [10, 40]], matrix, 100, 80, 960, 720)
    assert box[0][0] >= 0 and box[2][0] <= 99
    assert box[2][1] <= 79


def test_repeated_work_image_records_existing_file_branch(tmp_path):
    settings = Settings(
        data_dir=tmp_path,
        db_path=tmp_path / "mie.sqlite",
        assets_dir=tmp_path / "assets",
        detector_onnx=tmp_path / "missing.onnx",
        inline_runner=True,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        first = client.post("/v1/tasks", json={"image_base64": [_sharp_png()], "config": {"business_type": "material_preparation_verification", "enable_vlm_fallback": False}}).json()
        client.post(f"/v1/tasks/{first['task_id']}/stages/QUALITY/execute", json={})
        second = client.post("/v1/tasks", json={"image_base64": [_sharp_png()], "config": {"business_type": "material_preparation_verification", "enable_vlm_fallback": False}}).json()
        client.post(f"/v1/tasks/{second['task_id']}/stages/QUALITY/execute", json={})
        stages = {item["stage_id"]: item for item in client.get(f"/v1/tasks/{second['task_id']}/stages").json()["stages"]}
        image = stages["QUALITY"]["outputs"]["images"][0]
        assert image["timings_ms"]["work_file_branch"] == "exists"
        assert image["timings_ms"]["work_hash_ms"] is not None
        assert image["timings_ms"]["work_sqlite_ms"] is not None


def _pattern(width: int, height: int) -> np.ndarray:
    image = np.full((height, width, 3), 180, np.uint8)
    for y in range(40, height - 40, 6):
        cv2.line(image, (30, y), (width - 30, y), (15, 15, 15), 1)
    cv2.rectangle(image, (80, 80), (width - 80, height - 80), (10, 10, 10), 4)
    return image


def _sharp_png() -> str:
    ok, buf = cv2.imencode(".png", _pattern(240, 180))
    assert ok
    return base64.b64encode(buf.tobytes()).decode()


def _legacy_warp(raw_bgr, polygon, visible_mask, profile):
    from mie.imaging.geometry import invert_homography
    from mie.imaging.labels import _affine_from_quad, _quad_supported, _tilt_degrees

    height, width = raw_bgr.shape[:2]
    x1, y1, x2, y2 = polygon_bounds(polygon)
    left, top, right, bottom = int(np.floor(min(x1, x2))), int(np.floor(min(y1, y2))), int(np.ceil(max(x1, x2))), int(np.ceil(max(y1, y2)))
    left, top = max(0, left), max(0, top)
    right, bottom = min(width, right), min(height, bottom)
    roi_w, roi_h = right - left, bottom - top
    side_limit = int(profile.get("max_canvas_side", 1600))
    scale = min(1.0, side_limit / max(roi_w, roi_h))
    out_w = max(1, int(round(roi_w * scale)))
    out_h = max(1, int(round(roi_h * scale)))
    neutral = tuple(int(v) for v in profile.get("neutral_bgr", [114, 114, 114]))
    matrix = scale_matrix(scale, scale, -left * scale, -top * scale)
    if _tilt_degrees(polygon) >= float(profile.get("affine_tilt_deg", 5.0)) and _quad_supported(polygon):
        matrix, out_w, out_h = _affine_from_quad(polygon, side_limit)
    source = raw_bgr.copy()
    source[visible_mask == 0] = neutral
    safe = cv2.warpPerspective(source, np.array(matrix, np.float64).reshape(3, 3), (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=neutral)
    mask = cv2.warpPerspective(visible_mask, np.array(matrix, np.float64).reshape(3, 3), (out_w, out_h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    safe[mask == 0] = neutral
    return {"image": safe, "mask": mask, "raw_to_roi": matrix, "roi_to_raw": invert_homography(matrix)}
