from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import Any

import cv2

from mie.application import fallback_fields_of
from mie.domain.common import FIELD_KEYS, elapsed_ms, freeze, new_id, warning
from mie.evidence import resolve_fields
from mie.imaging.decode import load_bgr
from mie.imaging.geometry import (
    apply_polygon,
    coverage,
    invert_affine,
    order_polygons,
    point_in_polygon,
    polygon_area,
    polygon_bounds,
    work_size_for,
)
from mie.adapters import _ocr_read, canonicalize_ocr_blocks, merge_codes
from mie.imaging.labels import (
    assign_roles,
    canonical_class_names,
    FORMAT_MISMATCH_TEXT,
    code_owner,
    code_retry_decision,
    mask_regions,
    merge_supplier_fragments,
    occlusion_sets,
    rasterize_visible_mask,
    protocol_of,
    refine_boundary,
    remap_code_owner_candidates,
    search_window,
    supplier_full_image_fallback_allowed,
    warp_safe_roi,
    warp_supplier_full_image,
)
from mie.imaging.quality import inspect_image, tiered_eligibility, tiered_work_first
from mie.adapters.uie import UieUnavailable
from mie.verification import bind_packages, verify
from mie.adapters.vlm_prompt import LEGACY_VERSION
from mie.recognition import (
    _find_anchors,
    accept_batch_text,
    batch_region_in_roi,
    batch_reread_needed,
    material_stitch_reread_needed,
    candidates_from_uie,
    decide_admission,
    extract_fields,
    finish_field_route,
    finish_vlm_entry,
    fold_width,
    mentions_role,
    normalize_value,
    rebuild_expiry,
    rules_scope,
    select_uie_prompts,
)
from mie.recognition.cold_start import route_is_cold_start, supplement_provisional_ocr

def run_stage(stage_id: str, task: dict, repo, engines, settings, budget_ms: int) -> dict:
    started = time.perf_counter()
    profile = task["profile_snapshot"]
    handlers = {
        "QUALITY": stage_quality,
        "DETECT": stage_detect,
        "CROP": stage_crop,
        "OCR": stage_ocr,
        "EXTRACT": stage_extract,
        "PARSEQ": stage_parseq,
        "FIELD_VLM": stage_field_vlm,
        "STK_CODES": stage_codes,
        "PPR_CODES": stage_codes,
        "FINALIZE": stage_finalize,
    }
    handler = handlers[stage_id]
    if stage_id in {"STK_CODES", "PPR_CODES"}:
        result = handler(task, repo, engines, settings, budget_ms, "stk" if stage_id == "STK_CODES" else "ppr")
    else:
        result = handler(task, repo, engines, settings, budget_ms)
    elapsed = int((time.perf_counter() - started) * 1000)
    result.setdefault("queue_ms", 0)
    result["execution_ms"] = elapsed
    result["event_id"] = new_id()
    result["run_attempt"] = task.get("run_attempt") or 0
    payload_body = dict(result.get("payload") or {})
    stage_timings = dict(payload_body.get("timings_ms") or {})
    wall = {
        "queue_ms": result.get("queue_ms") or 0,
        "execution_ms": elapsed,
        "publish_json_ms": None,
        "persist_status_ms": None,
    }
    stage_timings["wall"] = wall
    payload_body["timings_ms"] = stage_timings
    result["payload"] = payload_body
    payload = {
        "scope": {"task_id": task["task_id"], "run_attempt": task.get("run_attempt") or 0},
        "stage": stage_id,
        "status": "SKIPPED" if result["status"] == "SKIPPED" else result["status"],
        "timings_ms": dict(wall),
        "warnings": result.get("warnings") or [],
        "payload": payload_body,
    }
    publish_started = time.perf_counter()
    ref = repo.write_json(task["task_id"], f"{stage_id}-{result['event_id']}.json", payload)
    repo.annotate_stage_timing(ref, {"publish_json_ms": elapsed_ms(publish_started)})
    result["output_ref"] = ref
    result["dispatches"] = [_public_dispatch(item) for item in result.get("dispatches") or []]
    return result


_QUALITY_PARTS = (
    "raw_load_ms",
    "grayscale_ms",
    "focus_ms",
    "exposure_ms",
    "glare_ms",
    "out_of_frame_ms",
    "full_grayscale_ms",
    "full_focus_ms",
    "full_exposure_ms",
    "full_glare_ms",
    "full_out_of_frame_ms",
    "work_resize_ms",
    "work_encode_ms",
    "work_hash_ms",
    "work_file_ms",
    "work_sqlite_ms",
    "quality_update_ms",
)

_CROP_CANDIDATE_PARTS = (
    "code_read_ms",
    "code_retry_ms",
    "boundary_refine_ms",
    "mask_build_ms",
    "crop_warp_ms",
    "visible_regions_ms",
    "roi_encode_ms",
    "roi_hash_ms",
    "roi_file_ms",
    "roi_sqlite_ms",
    "mask_encode_ms",
    "mask_hash_ms",
    "mask_file_ms",
    "mask_sqlite_ms",
)


def _quality_timings() -> dict:
    timings = {key: None for key in _QUALITY_PARTS}
    timings["raw_size"] = None
    timings["work_size"] = None
    timings["work_file_branch"] = None
    timings["unclassified_ms"] = None
    return timings


def _detect_skip_timings(reason: str) -> dict:
    return {
        "work_read_ms": None,
        "work_read_branch": None,
        "preprocess_ms": None,
        "inference_lock_wait_ms": None,
        "session_run_ms": None,
        "postprocess_ms": None,
        "provider": None,
        "intra_op_threads": None,
        "input_size": None,
        "candidate_count": 0,
        "skipped_reason": reason,
    }


def _crop_image_timing(raw_image_id: str, **fields) -> dict:
    row = {
        "raw_image_id": raw_image_id,
        "raw_load_ms": None,
        "code_assign_ms": None,
        "occlusion_ms": None,
        "scan_backend": None,
        "candidate_count": 0,
        "skip_reason": None,
        "unclassified_ms": None,
    }
    row.update(fields)
    return row


def _copy_asset_timings(target: dict, stored: dict, prefix: str) -> None:
    target[f"{prefix}_encode_ms"] = stored.get("encode_ms")
    target[f"{prefix}_hash_ms"] = stored.get("hash_ms")
    target[f"{prefix}_file_ms"] = stored.get("file_ms")
    target[f"{prefix}_sqlite_ms"] = stored.get("sqlite_ms")
    target[f"{prefix}_file_branch"] = stored.get("file_branch")


def _blank_asset_timings(target: dict) -> None:
    for prefix in ("roi", "mask"):
        target[f"{prefix}_encode_ms"] = None
        target[f"{prefix}_hash_ms"] = None
        target[f"{prefix}_file_ms"] = None
        target[f"{prefix}_sqlite_ms"] = None
        target[f"{prefix}_file_branch"] = None


def _blank_crop_timings(target: dict) -> None:
    for key in ("boundary_refine_ms", "mask_build_ms", "crop_warp_ms", "visible_regions_ms", "crop_method"):
        target[key] = None
    _blank_asset_timings(target)


def _sum_ms(values) -> float:
    total = 0.0
    for value in values:
        if isinstance(value, (int, float)):
            total += float(value)
    return total


def _unclassified(span_ms: float, timings: dict, keys) -> float:
    return round(max(0.0, float(span_ms) - _sum_ms(timings.get(key) for key in keys)), 3)


def _crop_unclassified(span_ms: float, raw_load_ms, code_assign_ms, occlusion_ms, decided: list[dict]) -> float:
    accounted = _sum_ms((raw_load_ms, code_assign_ms, occlusion_ms))
    for cand in decided:
        accounted += _sum_ms((cand.get("timings_ms") or {}).get(key) for key in _CROP_CANDIDATE_PARTS)
    return round(max(0.0, float(span_ms) - accounted), 3)


def _window_size(window) -> list[int] | None:
    if not window or len(window) != 4 or any(isinstance(value, (list, tuple, dict)) for value in window):
        return None
    try:
        left, top, right, bottom = (int(value) for value in window)
    except (TypeError, ValueError):
        return None
    return [right - left, bottom - top]


def _remember_work_image(engines, task_id: str, asset_id: str, image) -> None:
    cache = getattr(engines, "work_images", None)
    if cache is not None:
        cache.put(task_id, asset_id, image)


def _load_work_image(repo, engines, task_id: str, asset_id: str):
    cache = getattr(engines, "work_images", None)
    if cache is not None:
        cached = cache.get(task_id, asset_id)
        if cached is not None:
            return cached, "cache"
    return load_bgr(repo.asset_path(asset_id, ".png")), "file"


def _code_backend(engines) -> str | None:
    reader = getattr(engines, "codes", None)
    backend = getattr(reader, "backend", None)
    return backend if isinstance(backend, str) else None


def stage_quality(task, repo, engines, settings, budget_ms: int) -> dict:
    profile = task["profile_snapshot"]["quality_profile"]
    images = []
    warnings = []
    metric_size = int(profile.get("metric_size") or settings.work_long_side)
    for image in repo.list_images(task["task_id"]):
        span = time.perf_counter()
        timings = _quality_timings()
        timings["raw_size"] = [image["width"], image["height"]]
        loaded = time.perf_counter()
        bgr = load_bgr(repo.asset_path(image["normalized_ref"], ".png"))
        timings["raw_load_ms"] = elapsed_ms(loaded)
        work_w, work_h, matrix = work_size_for(image["width"], image["height"], metric_size)
        work = None
        if tiered_work_first(profile, image["width"], image["height"]):
            resized = time.perf_counter()
            work = cv2.resize(bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
            timings["work_resize_ms"] = elapsed_ms(resized)
            timings["work_size"] = [work_w, work_h]
            inspected = inspect_image(bgr, profile, work_bgr=work, work_to_raw=matrix, timings=timings)
        else:
            reason = None
            if str(profile.get("metric_mode") or "full").strip().lower() == "tiered":
                _eligible, reason = tiered_eligibility(image["width"], image["height"], profile)
            inspected = inspect_image(bgr, profile, timings=timings, recompute_reason=reason)
            if inspected["quality_status"] == "RETAKE":
                timings["work_resize_ms"] = None
                timings["work_size"] = None
            else:
                resized = time.perf_counter()
                work = cv2.resize(bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
                timings["work_resize_ms"] = elapsed_ms(resized)
                timings["work_size"] = [work_w, work_h]
        work_image = None
        if inspected["quality_status"] == "RETAKE" or work is None:
            timings["work_encode_ms"] = None
            timings["work_hash_ms"] = None
            timings["work_file_ms"] = None
            timings["work_sqlite_ms"] = None
            timings["work_file_branch"] = "skipped_retake" if inspected["quality_status"] == "RETAKE" else "skipped"
        else:
            stored = {}
            work_ref = repo.store_image(work, task["caller_id"], stored)
            _remember_work_image(engines, task["task_id"], work_ref, work)
            _copy_asset_timings(timings, stored, "work")
            work_image = {"ref": work_ref, "size": [work_w, work_h], "work_to_raw": matrix}
        updated = time.perf_counter()
        repo.update_image_quality(image["raw_image_id"], inspected["quality_status"])
        timings["quality_update_ms"] = elapsed_ms(updated)
        timings["unclassified_ms"] = _unclassified(elapsed_ms(span), timings, _QUALITY_PARTS)
        images.append({
            "raw_image_id": image["raw_image_id"],
            "image_index": image["image_index"],
            "sha256": image["sha256"],
            "quality_status": inspected["quality_status"],
            "metrics": inspected["metrics"],
            "defects": inspected["defects"],
            "retake_hint": inspected["retake_hint"],
            "retake_codes": inspected["retake_codes"],
            "diagnostics": inspected.get("diagnostics"),
            "work_image": work_image,
            "normalized_raw": {"ref": image["normalized_ref"], "size": [image["width"], image["height"]]},
            "timings_ms": timings,
        })
        if inspected["quality_status"] == "RETAKE":
            warnings.append(warning("RETAKE", inspected["retake_hint"] or "需重拍", raw_image_id=image["raw_image_id"]))
    return {"status": "COMPLETED", "warnings": warnings, "reason": None, "payload": {"images": images}}


def stage_detect(task, repo, engines, settings, budget_ms: int) -> dict:
    fault = getattr(engines.detector, "fault", None)
    model = engines.detector.model_public() if hasattr(engines.detector, "model_public") else {}
    if fault:
        return {
            "status": "FAILED",
            "reason": fault["code"],
            "warnings": [warning(fault["code"], fault["message"])],
            "payload": {"images": [], "model": model},
        }
    quality = _payload(repo, task["task_id"], "QUALITY")
    usable = [item for item in quality.get("images") or [] if item["quality_status"] != "RETAKE"]
    if not usable:
        return {"status": "SKIPPED", "reason": "ALL_IMAGES_RETAKE", "warnings": [], "payload": {"images": [], "model": model}}
    class_names = _class_names(engines)
    outputs = []
    warnings = []
    for item in quality.get("images") or []:
        if item["quality_status"] == "RETAKE":
            outputs.append({
                "raw_image_id": item["raw_image_id"],
                "candidates": [],
                "skipped": "RETAKE",
                "timings_ms": _detect_skip_timings("RETAKE"),
            })
            continue
        work_image = item.get("work_image") or {}
        if not work_image.get("ref"):
            warnings.append(warning("NO_WORK_IMAGE", "质量通过但没有工作图", raw_image_id=item["raw_image_id"]))
            outputs.append({
                "raw_image_id": item["raw_image_id"],
                "candidates": [],
                "skipped": "NO_WORK_IMAGE",
                "timings_ms": _detect_skip_timings("NO_WORK_IMAGE"),
            })
            continue
        loaded = time.perf_counter()
        work, work_branch = _load_work_image(repo, engines, task["task_id"], work_image["ref"])
        work_read_ms = elapsed_ms(loaded)
        raw_w, raw_h = item["normalized_raw"]["size"]
        found, notes, detect_timings = engines.detector.detect(work, (raw_w, raw_h), item["sha256"])
        detect_timings["work_read_ms"] = work_read_ms
        detect_timings["work_read_branch"] = work_branch
        fatal = next((note for note in notes if note.get("code") in _DETECTOR_FATAL), None)
        if fatal:
            return {
                "status": "FAILED",
                "reason": fatal["code"],
                "warnings": notes,
                "payload": {"images": [], "model": model, "timings_ms": {"images": [{**detect_timings, "raw_image_id": item["raw_image_id"]}]}},
            }
        warnings.extend(notes)
        if len(found) > settings.detect_max_candidates:
            warnings.append(warning("CANDIDATE_LIMIT_REACHED", "候选超过上限，未评估的角色不进入归属", raw_image_id=item["raw_image_id"]))
            found = found[: settings.detect_max_candidates]
        ordered = order_polygons(found)
        candidates = []
        for index, cand in enumerate(ordered, start=1):
            polygon = [[float(p[0]), float(p[1])] for p in cand["polygon_raw"]]
            candidates.append({
                "candidate_id": f"C-{item['image_index']}-{index}",
                "role_hint": cand.get("role_hint") or "unknown",
                "score": float(cand.get("score") or 0),
                "polygon_raw": polygon,
                "polygon_work": cand.get("polygon_work"),
                "geometry_quality": "MODEL_BOX",
                "class_name": cand.get("class_name") or cand.get("role_hint"),
                "class_id": cand.get("class_id"),
                "stack_order": cand.get("stack_order"),
                "sha256": item["sha256"],
            })
        detect_timings["candidate_count"] = len(candidates)
        outputs.append({
            "raw_image_id": item["raw_image_id"],
            "image_index": item["image_index"],
            "sha256": item["sha256"],
            "candidates": candidates,
            "class_names": class_names,
            "timings_ms": detect_timings,
        })
    return {"status": "COMPLETED", "warnings": warnings, "reason": None, "payload": {"images": outputs, "model": model}}


def stage_crop(task, repo, engines, settings, budget_ms: int) -> dict:
    detected = _payload(repo, task["task_id"], "DETECT")
    if not detected.get("images"):
        return {"status": "SKIPPED", "reason": "ALL_IMAGES_RETAKE", "warnings": [], "payload": {"labels": [], "observations": []}}
    quality = {item["raw_image_id"]: item for item in _payload(repo, task["task_id"], "QUALITY").get("images") or []}
    images = {item["raw_image_id"]: item for item in repo.list_images(task["task_id"])}
    geometry = task["profile_snapshot"]["geometry_profile"]
    protocols = task["profile_snapshot"]["business"].get("protocols") or {}
    protocol_version = task["profile_snapshot"]["business"].get("protocol_version")
    labels = []
    observations = []
    pending = []
    image_timings = []
    scan_backend = _code_backend(engines)
    stage_started = time.perf_counter()
    for image_result in detected.get("images") or []:
        candidates = image_result.get("candidates") or []
        skip_reason = image_result.get("skipped") or (None if candidates else "NO_CANDIDATES")
        if skip_reason in {"RETAKE", "NO_WORK_IMAGE"}:
            image_timings.append(_crop_image_timing(image_result["raw_image_id"], skip_reason=skip_reason))
            continue
        span = time.perf_counter()
        raw_image = images[image_result["raw_image_id"]]
        loaded = time.perf_counter()
        bgr = load_bgr(repo.asset_path(raw_image["normalized_ref"], ".png"))
        raw_load_ms = elapsed_ms(loaded)
        sha = image_result.get("sha256") or raw_image["sha256"]
        business = task["profile_snapshot"]["business"]
        quality_status = quality.get(raw_image["raw_image_id"], {}).get("quality_status")

        if skip_reason == "NO_CANDIDATES":
            class_names = []
            decided = []
            image_codes = []
            code_assign_ms = 0.0
            masks = {}
            occlusion_ms = 0.0
        else:
            class_names = canonical_class_names(image_result.get("class_names") or _class_names(engines))

            def read_window(cand, enhance, _bgr=bgr, _sha=sha, _image=raw_image):
                window = search_window(cand["polygon_raw"], _image["width"], _image["height"], geometry)
                if window is None:
                    return [], None, None
                started = time.perf_counter()
                reads = engines.codes.read(_bgr, _sha, window, enhance=enhance)
                for read in reads:
                    read["read_pass"] = "retry" if enhance else "first"
                return reads, window, elapsed_ms(started)

            resolved = time.perf_counter()
            image_codes, decided = resolve_image_codes(
                candidates,
                read_window,
                geometry,
                protocols,
                class_names=class_names,
                protocol_version=protocol_version,
                raw_image_id=raw_image["raw_image_id"],
                image_index=raw_image["image_index"],
                sha256=sha,
                remaining_ms=lambda: budget_ms - (time.perf_counter() - stage_started) * 1000,
            )
            resolve_span = elapsed_ms(resolved)
            read_total = _sum_ms(
                value
                for cand in decided
                for value in ((cand.get("timings_ms") or {}).get("code_read_ms"), (cand.get("timings_ms") or {}).get("code_retry_ms"))
            )
            code_assign_ms = round(max(0.0, resolve_span - read_total), 3)
            decided, supplier_remap = merge_supplier_fragments(
                decided,
                image_codes,
                geometry,
                image_height=int(raw_image["height"]),
            )
            remap_code_owner_candidates(image_codes, supplier_remap)
            occluded = time.perf_counter()
            masks = occlusion_sets(decided)
            occlusion_ms = elapsed_ms(occluded)
        observations.extend(image_codes)
        for cand in decided:
            cand_timings = dict(cand.get("timings_ms") or {})
            cand_timings["scan_backend"] = scan_backend
            cand["timings_ms"] = cand_timings
            cand["raw_image_id"] = raw_image["raw_image_id"]
            cand["image_index"] = raw_image["image_index"]
            cand["sha256"] = raw_image["sha256"]
            cand["quality_status"] = quality.get(raw_image["raw_image_id"], {}).get("quality_status")
            if cand["role_status"] not in {"CONFIRMED", "UNCONFIRMED_RETRY"}:
                _blank_crop_timings(cand_timings)
                pending.append(cand)
                continue
            refined_at = time.perf_counter()
            refined = refine_boundary(bgr, cand["polygon_raw"], geometry)
            boundary_ms = elapsed_ms(refined_at)
            polygon = refined.get("polygon_raw") or cand["polygon_raw"]
            extra = masks.get(cand["candidate_id"]) or {"occluders": [], "ambiguous": []}
            local = None
            regions_ms = None
            if refined.get("geometry_reason") == "WINDOW_EMPTY":
                mask_ms = None
                warped = {"crop_status": "UNAVAILABLE", "reason": "WINDOW_EMPTY"}
                warp_ms = None
            else:
                built = time.perf_counter()
                local = rasterize_visible_mask(
                    raw_image["width"],
                    raw_image["height"],
                    polygon,
                    extra["occluders"],
                    extra["ambiguous"],
                )
                mask_ms = elapsed_ms(built)
                warped_at = time.perf_counter()
                if local is None:
                    warped = {"crop_status": "UNAVAILABLE", "reason": "WINDOW_EMPTY"}
                else:
                    warped = warp_safe_roi(bgr, polygon, local["mask"], geometry, mask_origin=local["origin"])
                warp_ms = elapsed_ms(warped_at)
            visible = []
            if local is not None:
                traced = time.perf_counter()
                visible = mask_regions(local["mask"], local["origin"])
                regions_ms = elapsed_ms(traced)
            supplier_crop_fallback = False
            supplier_crop_fallback_reason = None
            if warped.get("crop_status") != "READY" and cand.get("role") == "supplier":
                if supplier_full_image_fallback_allowed(decided, task["profile_snapshot"]["business"]):
                    supplier_crop_fallback_reason = warped.get("reason") or refined.get("geometry_reason") or "WINDOW_EMPTY"
                    fb_started = time.perf_counter()
                    fb = warp_supplier_full_image(bgr, int(raw_image["width"]), int(raw_image["height"]), geometry)
                    cand_timings["crop_full_image_fallback_ms"] = elapsed_ms(fb_started)
                    if fb.get("crop_status") == "READY":
                        supplier_crop_fallback = True
                        warped = fb
                        polygon = fb["polygon_raw"]
                        visible = fb.get("visible_regions") or []
                        refined = {
                            **refined,
                            "geometry_source": fb.get("geometry_source") or "FULL_IMAGE",
                            "geometry_reason": fb.get("geometry_reason") or "SUPPLIER_CROP_FALLBACK",
                        }
            cand_timings.update({
                "boundary_refine_ms": boundary_ms,
                "mask_build_ms": mask_ms,
                "crop_warp_ms": warp_ms,
                "visible_regions_ms": regions_ms,
                "crop_method": warped.get("geometry_method"),
            })
            role_evidence = list(cand.get("role_evidence") or [])
            if supplier_crop_fallback and "FULL_IMAGE_FALLBACK" not in role_evidence:
                role_evidence.append("FULL_IMAGE_FALLBACK")
            label = {
                **cand,
                "role_evidence": role_evidence,
                "polygon_raw": polygon,
                "geometry_source": refined.get("geometry_source") or "SAFE_RECT",
                "geometry_reason": refined.get("geometry_reason"),
                "edge_support": refined.get("edge_support"),
                "geometry_method": warped.get("geometry_method"),
                "crop_status": warped.get("crop_status"),
                "crop_reason": warped.get("reason"),
                "mapping_error_px": warped.get("mapping_error_px"),
                "visible_regions": visible,
                "occluded_regions": [{"outer": region, "holes": []} for region in extra["occluders"]],
                "ambiguous_regions": [{"outer": region, "holes": []} for region in extra["ambiguous"]],
                "timings_ms": cand_timings,
            }
            if supplier_crop_fallback:
                label["supplier_crop_fallback"] = True
                label["supplier_crop_fallback_reason"] = supplier_crop_fallback_reason
            if warped.get("crop_status") == "READY":
                roi_stored = {}
                mask_stored = {}
                label["roi_ref"] = repo.store_image(warped["image"], task["caller_id"], roi_stored)
                label["safe_mask_ref"] = repo.store_image(warped["mask"], task["caller_id"], mask_stored)
                label["roi_size_px"] = warped["roi_size_px"]
                label["raw_to_roi"] = warped["raw_to_roi"]
                label["roi_to_raw"] = warped["roi_to_raw"]
                _copy_asset_timings(cand_timings, roi_stored, "roi")
                _copy_asset_timings(cand_timings, mask_stored, "mask")
            else:
                _blank_asset_timings(cand_timings)
            pending.append(label)
        _append_supplier_full_image_if_needed(
            pending,
            bgr=bgr,
            raw_image=raw_image,
            decided=decided,
            geometry=geometry,
            business=business,
            quality_status=quality_status,
            task=task,
            repo=repo,
            scan_backend=scan_backend,
        )
        image_timings.append(_crop_image_timing(
            raw_image["raw_image_id"],
            raw_load_ms=raw_load_ms,
            code_assign_ms=code_assign_ms,
            occlusion_ms=occlusion_ms,
            scan_backend=scan_backend,
            candidate_count=len(candidates),
            unclassified_ms=_crop_unclassified(elapsed_ms(span), raw_load_ms, code_assign_ms, occlusion_ms, decided),
        ))
    confirmed = [item for item in pending if item.get("role_status") in {"CONFIRMED", "UNCONFIRMED_RETRY"} and item.get("raw_image_id")]
    confirmed = sorted(confirmed, key=lambda item: (item["image_index"], polygon_bounds(item["polygon_raw"])[1], polygon_bounds(item["polygon_raw"])[0], item["candidate_id"]))
    for item in confirmed:
        item["label_id"] = f"L-{repo.next_counter(task['task_id'], 'label'):03d}"
        labels.append(item)
    unassigned = [item for item in pending if not item.get("label_id")]
    for code in observations:
        owner = next((item for item in labels if item["candidate_id"] == code.get("owner_candidate_id")), None)
        code["owner_label_id"] = owner["label_id"] if owner else None
    warnings = _crop_warnings(labels, unassigned)
    return {
        "status": "COMPLETED",
        "warnings": warnings,
        "reason": None,
        "payload": {
            "labels": labels,
            "observations": observations,
            "unassigned": unassigned,
            "timings_ms": {"images": image_timings},
        },
    }


def resolve_image_codes(
    candidates: list[dict],
    read_window,
    geometry: dict,
    protocols: dict,
    *,
    class_names: list[str],
    protocol_version: str | None,
    raw_image_id: str,
    image_index: int,
    sha256: str,
    remaining_ms,
) -> tuple[list[dict], list[dict]]:
    """先按原检测框读码，再对缺证据的有码类提示做有限补读，最后判定角色。"""
    cover_min = float(geometry.get("code_cover_min", 0.95))
    retry_enabled = bool(geometry.get("code_retry_enabled", True))
    max_retries = int(geometry.get("code_retry_max_per_image", 2))
    reserve = float(geometry.get("code_retry_reserve_ms", 800))
    working = [dict(item) for item in candidates]
    collected = []
    windows = {}
    read_ms = {}
    window_size = {}
    first_count = {}
    decoded_first = {}
    for cand in working:
        reads, window, elapsed = read_window(cand, False)
        cid = cand["candidate_id"]
        windows[cid] = window
        read_ms[cid] = elapsed
        window_size[cid] = _window_size(window)
        first_count[cid] = None if window is None else len(reads)
        decoded_first[cid] = bool(reads)
        collected.extend(_stamp_pass(reads, "first"))
    first_obs = _decorate_codes(merge_codes(collected), working, cover_min, protocols, protocol_version, raw_image_id, image_index, sha256)
    retry_ms = {}
    retry_count = {}
    retry_decoded = {}
    retry_reason = {}
    retry_reads = []
    used = 0
    for cand in working:
        cid = cand["candidate_id"]
        decision = code_retry_decision(cand, first_obs)
        if decision:
            retry_reason[cid] = decision
            continue
        if not retry_enabled:
            retry_reason[cid] = "DISABLED"
            continue
        if windows.get(cid) is None:
            retry_reason[cid] = "NO_WINDOW"
            continue
        if used >= max_retries:
            retry_reason[cid] = "IMAGE_LIMIT"
            continue
        if remaining_ms() < reserve:
            retry_reason[cid] = "BUDGET"
            continue
        reads, _, elapsed = read_window(cand, True)
        used += 1
        retry_ms[cid] = elapsed
        retry_count[cid] = len(reads)
        retry_decoded[cid] = bool(reads)
        retry_reason[cid] = None
        retry_reads.extend(_stamp_pass(reads, "retry"))
    observations = _decorate_codes(
        merge_codes([*collected, *retry_reads]),
        working,
        cover_min,
        protocols,
        protocol_version,
        raw_image_id,
        image_index,
        sha256,
    )
    for cand in working:
        cid = cand["candidate_id"]
        cand["code_attempts"] = {
            "first": {
                "executed": windows.get(cid) is not None,
                "decoded": bool(decoded_first.get(cid)),
                "elapsed_ms": read_ms.get(cid) if windows.get(cid) is not None else None,
                **_attempt_view(first_obs, cid),
            },
            "retry": {
                "executed": cid in retry_ms,
                "decoded": bool(retry_decoded.get(cid)),
                "reason": retry_reason.get(cid),
                "elapsed_ms": retry_ms.get(cid) if cid in retry_ms else None,
                **(_attempt_view(observations, cid) if cid in retry_ms else {}),
            },
        }
        cand["timings_ms"] = {
            "code_read_ms": read_ms.get(cid) if windows.get(cid) is not None else None,
            "code_retry_ms": retry_ms.get(cid) if cid in retry_ms else None,
            "window_size": window_size.get(cid),
            "first_reads": first_count.get(cid) if windows.get(cid) is not None else None,
            "retry_reads": retry_count.get(cid) if cid in retry_ms else None,
            "retry_skip_reason": retry_reason.get(cid),
            "boundary_refine_ms": None,
            "mask_build_ms": None,
            "crop_warp_ms": None,
            "visible_regions_ms": None,
            "crop_method": None,
        }
    decided = assign_roles(working, observations, class_names=class_names)
    for code in observations:
        owner_id = code.get("owner_candidate_id")
        match = next((item for item in decided if item["candidate_id"] == owner_id), None)
        code["owner_role"] = match.get("role") if match else None
    for index, code in enumerate(observations, start=1):
        code["code_id"] = f"CODE-{image_index}-{index}"
    return observations, decided


def _stamp_pass(reads: list[dict], read_pass: str) -> list[dict]:
    stamped = []
    for read in reads:
        item = dict(read)
        item["read_pass"] = read_pass
        stamped.append(item)
    return stamped


def _decorate_codes(reads, candidates, cover_min, protocols, protocol_version, raw_image_id, image_index, sha256) -> list[dict]:
    image_codes = []
    for read in reads:
        owner = code_owner(read["quad_raw"], candidates, cover_min)
        role, protocol_status = protocol_of(read["payload"], protocols)
        image_codes.append({
            "raw_image_id": raw_image_id,
            "image_index": image_index,
            "sha256": sha256,
            "symbology": read.get("symbology"),
            "payload": read["payload"],
            "payload_raw": read["payload"],
            "quad_raw": read["quad_raw"],
            "source": read.get("source"),
            "read_pass": read.get("read_pass") or "first",
            "owner_candidate_id": owner["owner_candidate_id"],
            "owner_status": owner["owner_status"],
            "coverage": owner["coverage"],
            "conflict_candidate_ids": owner.get("conflict_candidate_ids") or [],
            "protocol_role": role,
            "protocol_status": "VALID" if protocol_status == "VALID" else protocol_status,
            "protocol_version": protocol_version,
        })
    return image_codes


def _attempt_view(codes: list[dict], candidate_id: str) -> dict:
    related = []
    for code in codes:
        if code.get("owner_candidate_id") == candidate_id or candidate_id in (code.get("conflict_candidate_ids") or []):
            related.append(code)
    if not related:
        return {"owner_status": None, "protocol_status": None, "protocol_role": None}
    if any(code.get("owner_status") == "CONFLICT" for code in related):
        return {"owner_status": "CONFLICT", "protocol_status": None, "protocol_role": None}
    bound = [code for code in related if code.get("owner_status") == "BOUND"]
    roles = {code.get("protocol_role") for code in bound if code.get("protocol_status") == "VALID" and code.get("protocol_role")}
    return {
        "owner_status": "BOUND" if bound else "UNBOUND",
        "protocol_status": bound[0].get("protocol_status") if len(bound) == 1 else None,
        "protocol_role": next(iter(roles)) if len(roles) == 1 else None,
    }


_CROP_FAIL_TEXT = {
    "WINDOW_EMPTY": "窗口为空",
    "NO_SAFE_REGION": "有效区域不足",
    "MAPPING_ERROR": "坐标映射无效",
    "NO_CONTOUR": "没有找到外轮廓",
    "LOW_EDGE_SUPPORT": "边缘支撑不足",
    "QUAD_REJECTED": "轮廓未通过几何检查",
    "NO_SUPPLIER_ROI": "未得到可用供应商标签",
}


def _image_has_ready_supplier(pending: list[dict], raw_image_id: str) -> bool:
    return any(
        item.get("raw_image_id") == raw_image_id
        and item.get("role") == "supplier"
        and item.get("crop_status") == "READY"
        for item in pending
    )


def _append_supplier_full_image_if_needed(
    pending: list[dict],
    *,
    bgr,
    raw_image: dict,
    decided: list[dict],
    geometry: dict,
    business: dict,
    quality_status: str | None,
    task: dict,
    repo,
    scan_backend: str,
) -> None:
    raw_image_id = raw_image["raw_image_id"]
    if _image_has_ready_supplier(pending, raw_image_id):
        return
    if quality_status == "RETAKE":
        return
    if not supplier_full_image_fallback_allowed(decided, business):
        return
    fb_started = time.perf_counter()
    fb = warp_supplier_full_image(bgr, int(raw_image["width"]), int(raw_image["height"]), geometry)
    fb_ms = elapsed_ms(fb_started)
    if fb.get("crop_status") != "READY":
        return
    cand_timings = {
        "scan_backend": scan_backend,
        "crop_full_image_fallback_ms": fb_ms,
        "boundary_refine_ms": None,
        "mask_build_ms": None,
        "crop_warp_ms": fb_ms,
        "visible_regions_ms": None,
        "crop_method": fb.get("geometry_method"),
    }
    label = {
        "candidate_id": f"C-{raw_image['image_index']}-supplier-full",
        "role": "supplier",
        "role_hint": "supplier",
        "role_status": "CONFIRMED",
        "role_evidence": ["FULL_IMAGE_FALLBACK", "NO_SUPPLIER_ROI"],
        "score": 1.0,
        "polygon_raw": fb["polygon_raw"],
        "geometry_quality": "FULL_IMAGE",
        "class_name": "supplier_full_image",
        "raw_image_id": raw_image_id,
        "image_index": raw_image["image_index"],
        "sha256": raw_image["sha256"],
        "quality_status": quality_status,
        "geometry_source": fb.get("geometry_source") or "FULL_IMAGE",
        "geometry_reason": fb.get("geometry_reason") or "SUPPLIER_CROP_FALLBACK",
        "geometry_method": fb.get("geometry_method"),
        "crop_status": "READY",
        "crop_reason": None,
        "mapping_error_px": fb.get("mapping_error_px"),
        "visible_regions": fb.get("visible_regions") or [],
        "occluded_regions": [],
        "ambiguous_regions": [],
        "supplier_crop_fallback": True,
        "supplier_full_image_synthetic": True,
        "supplier_crop_fallback_reason": "NO_SUPPLIER_ROI",
        "timings_ms": cand_timings,
    }
    roi_stored = {}
    mask_stored = {}
    label["roi_ref"] = repo.store_image(fb["image"], task["caller_id"], roi_stored)
    label["safe_mask_ref"] = repo.store_image(fb["mask"], task["caller_id"], mask_stored)
    label["roi_size_px"] = fb["roi_size_px"]
    label["raw_to_roi"] = fb["raw_to_roi"]
    label["roi_to_raw"] = fb["roi_to_raw"]
    _copy_asset_timings(cand_timings, roi_stored, "roi")
    _copy_asset_timings(cand_timings, mask_stored, "mask")
    pending.append(label)


def _crop_warnings(labels: list[dict], unassigned: list[dict]) -> list[dict]:
    warnings = []
    for item in unassigned:
        evidence = set(item.get("role_evidence") or [])
        format_mismatch = item.get("role_status") == "FORMAT_MISMATCH" or (
            "PROTOCOL_FORMAT_MISMATCH" in evidence and not evidence & {"CODE_ROLE_CONFLICT", "HINT_PROTOCOL_CONFLICT"}
        )
        warnings.append(warning(
            "CODE_PROTOCOL_INVALID" if format_mismatch else "LABEL_ROLE_UNCERTAIN",
            FORMAT_MISMATCH_TEXT if format_mismatch else _role_warning_text(item),
            raw_image_id=item.get("raw_image_id"),
            candidate_id=item.get("candidate_id"),
        ))
    for item in labels:
        if item.get("supplier_crop_fallback") and item.get("crop_status") == "READY":
            prior = item.get("supplier_crop_fallback_reason") or "UNKNOWN"
            detail = _CROP_FAIL_TEXT.get(prior, prior)
            if item.get("supplier_full_image_synthetic"):
                text = f"未得到可用供应商标签（{detail}），已改用整图识别"
            else:
                text = f"供应商标签裁剪失败（{detail}），已改用整图识别"
            warnings.append(warning(
                "SUPPLIER_FULL_IMAGE_FALLBACK",
                text,
                raw_image_id=item.get("raw_image_id"),
                candidate_id=item.get("candidate_id"),
                label_id=item.get("label_id"),
            ))
        elif item.get("crop_status") != "READY":
            reason = item.get("crop_reason") or item.get("geometry_reason") or "WINDOW_EMPTY"
            detail = _CROP_FAIL_TEXT.get(reason, reason)
            warnings.append(warning(
                reason,
                f"无法生成标签图：{detail}",
                raw_image_id=item.get("raw_image_id"),
                candidate_id=item.get("candidate_id"),
                label_id=item.get("label_id"),
            ))
        elif item.get("geometry_reason") and not item.get("supplier_crop_fallback"):
            warnings.append(warning(
                item["geometry_reason"],
                "沿边拟合未通过，已用检测框裁剪",
                raw_image_id=item.get("raw_image_id"),
                candidate_id=item.get("candidate_id"),
                label_id=item.get("label_id"),
            ))
        if item.get("role_status") == "UNCONFIRMED_RETRY":
            warnings.append(warning(
                "CODE_UNCONFIRMED",
                _retry_status_text(item),
                raw_image_id=item.get("raw_image_id"),
                candidate_id=item.get("candidate_id"),
                label_id=item.get("label_id"),
            ))
    return warnings


def _role_warning_text(item: dict) -> str:
    evidence = set(item.get("role_evidence") or [])
    if evidence & {"CODE_ROLE_CONFLICT", "HINT_PROTOCOL_CONFLICT"}:
        text = "角色未确认 · 类别与有效码冲突"
    elif "PROTOCOL_FORMAT_MISMATCH" in evidence or item.get("role_status") == "FORMAT_MISMATCH":
        return FORMAT_MISMATCH_TEXT
    else:
        text = "角色未确认 · 未找到可归属的有效码"
    return _append_retry(text, item)


def _retry_status_text(item: dict) -> str:
    return _append_retry("有码类提示，尚无有效码", item)


def _append_retry(text: str, item: dict) -> str:
    retry = ((item.get("code_attempts") or {}).get("retry") or {})
    if retry.get("executed"):
        return f"{text}，已补读"
    if retry.get("reason") == "BUDGET":
        return f"{text}，补读因时间预算跳过"
    return text


def stage_ocr(task, repo, engines, settings, budget_ms: int) -> dict:
    if task["config"].get("qr_only"):
        return {"status": "SKIPPED", "reason": "QR_ONLY", "warnings": [], "payload": {"documents": []}, "dispatches": []}
    labels_load_started = time.perf_counter()
    labels = [item for item in _labels(repo, task["task_id"]) if item.get("role") == "supplier" and item.get("crop_status") == "READY"]
    labels_load_ms = elapsed_ms(labels_load_started)
    if not labels:
        return {"status": "SKIPPED", "reason": "NO_SUPPLIER_ROI", "warnings": [], "payload": {"documents": []}, "dispatches": []}
    documents = []
    dispatches = []
    warnings = []
    per_label_timings: list[dict] = []
    use_http = getattr(engines.ocr, "backend", "") == "paddleocr-http"
    for label in labels:
        spec = _ocr_spec(task, repo, "OCR", "FIRST_READ", label, budget_ms, settings)
        roi_path = repo.asset_path(label["roi_ref"], ".png")

        def runner(label=label, roi_path=roi_path, spec=spec, use_http=use_http):
            roi_read_started = time.perf_counter()
            roi_png_bytes = None
            roi_bgr = None
            if use_http:
                try:
                    roi_png_bytes = Path(roi_path).read_bytes()
                except OSError as exc:
                    read_ms = elapsed_ms(roi_read_started)
                    return {
                        "blocks": [],
                        "notes": [warning("OCR_ENGINE_ERROR", f"无法读取安全 ROI: {exc}", label_id=label["label_id"])],
                        "timings_ms": {"roi_read_ms": read_ms},
                    }
            else:
                roi_bgr = load_bgr(roi_path)
            roi_read_ms = elapsed_ms(roi_read_started)
            blocks, notes, read_timings = engines.ocr.read(
                roi_bgr,
                label["sha256"],
                label.get("roi_to_raw"),
                roi_png_bytes=roi_png_bytes,
                request_id=spec.get("request_id"),
            )
            timings_ms = dict(read_timings or {})
            timings_ms["roi_read_ms"] = roi_read_ms
            return {"blocks": blocks, "notes": notes, "timings_ms": timings_ms}

        receipt = engines.ocr_sched.submit(spec, runner)
        dispatches.append(receipt)
        value = receipt.get("value") or {}
        notes = value.get("notes") or []
        warnings.extend(notes)
        if receipt.get("reason"):
            warnings.append(warning(receipt["reason"], "OCR 首读未完成", raw_image_id=label["raw_image_id"], label_id=label["label_id"]))
        classify_started = time.perf_counter()
        ocr_revision = _revision(repo, task["task_id"], "OCR")
        normalized_blocks = canonicalize_ocr_blocks(
            value.get("blocks") or [],
            label_id=label["label_id"],
            stage_revision=ocr_revision,
        )
        kept, excluded = _partition_blocks(normalized_blocks, label)
        classify_ms = elapsed_ms(classify_started)
        per_label_timings.append({
            "label_id": label["label_id"],
            "raw_image_id": label["raw_image_id"],
            "input_ref": label.get("roi_ref"),
            "request_id": receipt.get("request_id"),
            "classify_ms": classify_ms,
            "dispatch": receipt.get("timings_ms"),
            "read": (value.get("timings_ms") or {}),
        })
        diag = bool(task["config"].get("field_diagnostic"))
        if diag:
            for item in excluded:
                reason = item.get("exclude_reason") or "UNKNOWN"
                item["loss_layer"] = "MIE_GEOMETRY_FILTER" if reason != "MISSING_POLYGON" else "OCR_NO_POLYGON"
                item["loss_reason"] = "MIE 坐标筛掉" if reason in {"OUTSIDE_VISIBLE", "OCCLUDED_OR_AMBIGUOUS"} else reason
        documents.append({
            "label_id": label["label_id"],
            "raw_image_id": label["raw_image_id"],
            "sha256": label["sha256"],
            "blocks": kept,
            "excluded_blocks": excluded,
            "ocr_signature": _ocr_signature(task, engines),
            "roi_version": label.get("roi_ref"),
            "geometry_version": (task.get("profile_snapshot") or {}).get("geometry_profile", {}).get("version"),
            **({"ocr_diagnostic": per_label_timings[-1]} if diag else {}),
        })
    queue_ms = sum(int(item.get("scheduler_wait_ms") or item.get("queue_ms") or 0) for item in dispatches)
    return {
        "status": "COMPLETED",
        "warnings": warnings,
        "reason": None,
        "queue_ms": queue_ms,
        "payload": {
            "documents": documents,
            "timings_ms": {
                "labels_load_ms": labels_load_ms,
                "labels": per_label_timings,
            },
        },
        "dispatches": dispatches,
    }


def stage_extract(task, repo, engines, settings, budget_ms: int) -> dict:
    if task["config"].get("qr_only"):
        return {"status": "SKIPPED", "reason": "QR_ONLY", "warnings": [], "payload": {"labels": []}}
    load_started = time.perf_counter()
    documents = {item["label_id"]: item for item in _payload(repo, task["task_id"], "OCR").get("documents") or []}
    labels = [item for item in _labels(repo, task["task_id"]) if item.get("role") == "supplier"]
    input_load_ms = elapsed_ms(load_started)
    if not labels:
        return {
            "status": "SKIPPED",
            "reason": "NO_SUPPLIER_ROI",
            "warnings": [],
            "payload": {"labels": [], "timings_ms": {"input_load_ms": input_load_ms, "id_alloc_ms": None}},
        }
    snapshot = task["profile_snapshot"]
    layout_info = snapshot.get("layout")
    legacy = layout_info is None and "templates" in snapshot
    business = snapshot["business"]
    geometry_version = (snapshot.get("geometry_profile") or {}).get("version")
    mode = "off" if legacy else (layout_info or {}).get("mode") or "off"
    outputs = []
    pending_ids: list[dict] = []
    with rules_scope(_task_rules(task)):
        for label in labels:
            label_started = time.perf_counter()
            doc = documents.get(label["label_id"]) or {"blocks": []}
            blocks = doc.get("blocks") or []
            bounds = polygon_bounds(label["polygon_raw"])
            occluded_ratio = _occluded_ratio(label)
            layout_result = _layout_for_label(
                label, blocks, doc, repo, engines, layout_info, legacy, mode, geometry_version, budget_ms
            )
            admission_started = time.perf_counter()
            decision = decide_admission(
                blocks,
                layout_result=layout_result,
                thresholds=(layout_info or {}).get("thresholds"),
                quality_status=label.get("quality_status"),
                crop_status=label.get("crop_status"),
                occluded_ratio=occluded_ratio,
            )
            decision["layout_release_id"] = (layout_info or {}).get("release_id")
            route_timings = dict(layout_result.get("timings_ms") or _blank_timings())
            route_timings["admission_ms"] = elapsed_ms(admission_started)
            decision["timings_ms"] = route_timings
            decision["targets"] = fallback_fields_of(business)
            candidates = _extract_for_route(decision, blocks, bounds, engines, budget_ms)
            for cand in candidates:
                pending_ids.append(cand)
                cand["label_id"] = label["label_id"]
            route_timings["unclassified_ms"] = _extract_route_unclassified(
                int((time.perf_counter() - label_started) * 1000),
                route_timings,
            )
            outputs.append({
                "label_id": label["label_id"],
                "raw_image_id": label["raw_image_id"],
                "route": decision,
                "candidates": candidates,
            })
    field_count = len(pending_ids)
    evidence_count = sum(1 for cand in pending_ids if not cand.get("evidence_ids"))
    id_alloc_ms = None
    if field_count or evidence_count:
        alloc_started = time.perf_counter()
        reserved = repo.reserve_counters(
            task["task_id"],
            {"field": field_count, "evidence": evidence_count},
        )
        field_next = int(reserved.get("field", 0))
        evidence_next = int(reserved.get("evidence", 0))
        for cand in pending_ids:
            cand["field_candidate_id"] = f"FC-{field_next}"
            field_next += 1
            if not cand.get("evidence_ids"):
                cand["evidence_ids"] = [f"E-{evidence_next:04d}"]
                evidence_next += 1
        id_alloc_ms = elapsed_ms(alloc_started)
    return {
        "status": "COMPLETED",
        "warnings": [],
        "reason": None,
        "payload": {
            "labels": outputs,
            "timings_ms": {"input_load_ms": input_load_ms, "id_alloc_ms": id_alloc_ms},
        },
    }


def stage_parseq(task, repo, engines, settings, budget_ms: int) -> dict:
    if task["config"].get("qr_only"):
        return {"status": "SKIPPED", "reason": "QR_ONLY", "warnings": [], "payload": {"reads": [], "applicable": False}, "dispatches": []}
    if not task["profile_snapshot"]["server"].get("enable_parseq", True):
        return {"status": "SKIPPED", "reason": "PARSEQ_DISABLED", "warnings": [], "payload": {"reads": [], "applicable": False}, "dispatches": []}
    stage_started = time.perf_counter()
    deadline = stage_started + max(0, budget_ms) / 1000
    extracted = _payload(repo, task["task_id"], "EXTRACT")
    labels = {item["label_id"]: item for item in _labels(repo, task["task_id"])}
    documents = {item["label_id"]: item for item in _payload(repo, task["task_id"], "OCR").get("documents") or []}
    grouped: dict[str, list[dict]] = {}
    for item in extracted.get("labels") or []:
        label = labels.get(item["label_id"])
        blocks = (documents.get(item["label_id"]) or {}).get("blocks") or []
        needed = batch_reread_needed(blocks, item.get("candidates") or [])
        needed.extend(material_stitch_reread_needed(blocks, item.get("candidates") or []))
        for line in needed:
            line = dict(line)
            line["label_id"] = item["label_id"]
            line["raw_image_id"] = item["raw_image_id"]
            line["sha256"] = label.get("sha256") if label else None
            line["ocr_stage_revision"] = (documents.get(item["label_id"]) or {}).get("stage_revision")
            grouped.setdefault(item["label_id"], []).append(line)
    if not grouped:
        return {"status": "SKIPPED", "reason": "NO_ELIGIBLE_LINES", "warnings": [], "payload": {"reads": []}, "dispatches": []}
    reads = []
    dispatches = []
    warnings = []
    revision = _revision(repo, task["task_id"], "PARSEQ")
    for label_id, lines in grouped.items():
        raw_image_id = lines[0]["raw_image_id"]
        sha = lines[0].get("sha256")
        label = labels.get(label_id)
        prepared = _attach_reread_crops(repo, label, lines, (documents.get(label_id) or {}).get("blocks") or [])

        def runner(sha=sha, prepared=prepared):
            return engines.parseq.read_lines(sha, prepared)

        remaining_ms = max(0, int((deadline - time.perf_counter()) * 1000))
        ocr_rev = lines[0].get("ocr_stage_revision") or "0"
        receipt = engines.ocr_sched.submit(
            {
                "dispatch_key": f"{task['task_id']}:{revision}:{label_id}:{ocr_rev}:BATCH_REREAD",
                "kind": "BATCH_REREAD",
                "task_id": task["task_id"],
                "raw_image_id": raw_image_id,
                "label_id": label_id,
                "stage_id": "PARSEQ",
                "stage_revision": revision,
                "run_attempt": task.get("run_attempt") or 0,
                "device": "cpu",
                "remaining_ms": remaining_ms,
                "deadline_perf": deadline,
                "manual": True,
            },
            runner,
        )
        dispatches.append(receipt)
        value, notes = receipt.get("value") or ([], [])
        warnings.extend(notes or [])
        if receipt.get("reason") and not value:
            warnings.append(warning(receipt["reason"], "批次重读未执行", raw_image_id=raw_image_id, label_id=label_id))
            continue
        for line in value or []:
            raw = line.get("text") or ""
            backend = line.get("backend") or "unavailable"
            if not raw:
                warnings.append(warning(line.get("reason") or "PARSEQ_EMPTY", "批次重读没有返回文字", raw_image_id=raw_image_id, label_id=line.get("label_id")))
                continue
            field_key = line.get("key") or "batch_no"
            if field_key == "material_name":
                from mie.recognition.spatial import material_name_from_region_reread

                polished = material_name_from_region_reread(raw, find_anchors=_find_anchors)
                if not polished:
                    warnings.append(
                        warning(
                            "FORMAT_INVALID",
                            "品名局部重读结果不可用",
                            raw_image_id=raw_image_id,
                            label_id=line.get("label_id"),
                        )
                    )
                    continue
                raw = polished
            elif not accept_batch_text(raw):
                warnings.append(warning("FORMAT_INVALID", "批次重读结果不符合批次格式", raw_image_id=raw_image_id, label_id=line.get("label_id")))
                continue
            engine_name = "PARSeq" if backend in {"fixture", "parseq-http"} else "PaddleOCR"
            score = line.get("engine_score")
            reads.append({
                "label_id": line["label_id"],
                "raw_image_id": raw_image_id,
                "line_id": line.get("line_id"),
                "text": raw,
                "engine_score": score,
                "ocr_score": score,
                "polygon_raw": line.get("polygon_raw"),
                "source_block_ids": line.get("source_block_ids") or [],
                "key": field_key,
                "value_raw": raw,
                "value": normalize_value(field_key, raw),
                "engine": engine_name,
                "backend": backend,
                "role_basis": "PARSEQ_REREAD" if engine_name == "PARSeq" else "OCR_REGION_REREAD",
                "field_candidate_id": f"FC-{repo.next_counter(task['task_id'], 'field')}",
                "evidence_ids": [f"E-{repo.next_counter(task['task_id'], 'evidence'):04d}"],
                "block_ids": line.get("source_block_ids") or [],
            })
    return {"status": "COMPLETED", "warnings": warnings, "reason": None, "payload": {"reads": reads}, "dispatches": dispatches, "queue_ms": sum(int(item.get("queue_ms") or 0) for item in dispatches)}


def stage_field_vlm(task, repo, engines, settings, budget_ms: int) -> dict:
    started = time.perf_counter()
    deadline = started + max(0, budget_ms) / 1000
    server = (task.get("profile_snapshot") or {}).get("server") or {}
    prompt_version = server["prompt_version"] if "prompt_version" in server else None
    if task["config"].get("qr_only"):
        return {"status": "SKIPPED", "reason": "QR_ONLY", "warnings": [], "payload": {"observations": []}, "dispatches": []}
    server_on = task["profile_snapshot"]["server"].get("enable_vlm_fallback_server", True)
    request_on = bool(task["config"].get("enable_vlm_fallback"))
    extracted = {item["label_id"]: item for item in (_payload(repo, task["task_id"], "EXTRACT").get("labels") or [])}
    parseq_reads = _payload(repo, task["task_id"], "PARSEQ").get("reads") or []
    documents_ocr = {item["label_id"]: item for item in _payload(repo, task["task_id"], "OCR").get("documents") or []}
    verify_rules = _task_rules(task)
    labels = [item for item in _labels(repo, task["task_id"]) if item.get("role") == "supplier" and item.get("crop_status") == "READY"]
    if not labels:
        return {"status": "SKIPPED", "reason": "NO_SUPPLIER_ROI", "warnings": [], "payload": {"observations": []}, "dispatches": []}
    business = task["profile_snapshot"]["business"]
    required = business.get("required_supplier_fields") or ["material_name", "batch_no"]
    fallback = fallback_fields_of(business)
    observations = []
    dispatches = []
    warnings = []
    rows = []
    for label in labels:
        route = (extracted.get(label["label_id"]) or {}).get("route") or {}
        merged = _merged_label_candidates(extracted.get(label["label_id"]), parseq_reads, label["label_id"])
        with rules_scope(verify_rules):
            merged = rebuild_expiry(merged, verify_rules)
            resolved = resolve_fields(
                merged,
                required_keys=list(dict.fromkeys([*FIELD_KEYS, *required, *fallback])),
                occluded_polygons=_region_outers(label.get("occluded_regions")),
                supplier_resolution=task["profile_snapshot"]["business"].get("supplier_resolution"),
                field_rules=verify_rules,
                ocr_blocks=(documents_ocr.get(label["label_id"]) or {}).get("blocks") or [],
            )
        plan = _vlm_plan(route, resolved, required, fallback, merged=merged, business=task["profile_snapshot"]["business"])
        if plan is None:
            observations.append({
                "label_id": label["label_id"],
                "raw_image_id": label["raw_image_id"],
                "trigger": "NONE",
                "missing": [],
                "requested_fields": [],
                "selected": False,
                "outcome": "VLM_NOT_NEEDED",
                "dispatch_state": "SKIPPED",
                "returned_fields": [],
                "adopted_fields": [],
            })
            continue
        blocks = (documents_ocr.get(label["label_id"]) or {}).get("blocks") or []
        scores = [float(block.get("confidence") or 0) for block in blocks if (block.get("text") or "").strip()]
        rows.append({
            "label": label,
            "label_id": label["label_id"],
            "raw_image_id": label["raw_image_id"],
            "targets": plan["targets"],
            "internal": plan.get("internal") or [],
            "trigger": plan["trigger"],
            "missing_required": sum(1 for key in required if key in plan["targets"]),
            "readable": (sum(scores) / len(scores)) if scores else 0.0,
        })
    if not rows:
        return {"status": "SKIPPED", "reason": "VLM_NOT_NEEDED", "warnings": [], "payload": {"observations": observations}, "dispatches": []}
    planned = choose_vlm_labels(rows)
    for item in planned:
        observations.append({
            "label_id": item["label_id"],
            "raw_image_id": item["raw_image_id"],
            "trigger": item.get("trigger"),
            "missing": item["targets"],
            "requested_fields": item["targets"] if item["selected"] else [],
            "internal_fields": (item.get("internal") or []) if item["selected"] else [],
            "selected": item["selected"],
            "quota_reason": item.get("quota_reason"),
            "outcome": None,
            "dispatch_state": None,
            "returned_fields": [],
            "adopted_fields": [],
        })
    if not (server_on and request_on):
        warnings.append(warning("VLM_DISABLED", "字段 VLM 开关未启用"))
        for item in observations:
            if item["selected"]:
                item["outcome"] = "VLM_DISABLED"
                item["dispatch_state"] = "SKIPPED"
        return {"status": "SKIPPED", "reason": "VLM_DISABLED", "warnings": warnings, "payload": {"observations": observations}, "dispatches": []}
    for item in planned:
        if not item["selected"]:
            warnings.append(warning("VLM_IMAGE_QUOTA", "同一原图只补读一个供应商标签", raw_image_id=item["raw_image_id"], label_id=item["label_id"]))
            for obs in observations:
                if obs["label_id"] == item["label_id"] and obs.get("trigger"):
                    obs["outcome"] = "VLM_IMAGE_QUOTA"
                    obs["dispatch_state"] = "SKIPPED"
            continue
        label = item["label"]
        missing = item["targets"]
        internal = item.get("internal") or []
        raw_image_id = label["raw_image_id"]
        visible_text = any((block.get("text") or "").strip() for block in (documents_ocr.get(label["label_id"]) or {}).get("blocks") or [])
        if not visible_text and not label.get("roi_ref"):
            warnings.append(warning("VLM_NO_VISIBLE_CLUE", "当前标签没有可见原文或安全区域，未调用字段补读", raw_image_id=raw_image_id, label_id=label["label_id"]))
            for obs in observations:
                if obs["label_id"] == label["label_id"] and obs.get("trigger"):
                    obs["outcome"] = "VLM_NO_VISIBLE_CLUE"
                    obs["dispatch_state"] = "SKIPPED"
            continue
        remaining_ms = max(0, int((deadline - time.perf_counter()) * 1000))
        reserve_ms = getattr(settings, "commit_reserve_ms", 70)
        hard_ms = int(getattr(settings, "vlm_hard_limit_ms", 0) or 0)
        stage_ms = max(0, int(budget_ms))
        vlm_cap_ms = remaining_ms
        if hard_ms > 0 and stage_ms <= int(hard_ms * 1.5):
            vlm_cap_ms = min(remaining_ms, hard_ms)
        vlm_deadline = time.perf_counter() + vlm_cap_ms / 1000
        if remaining_ms < reserve_ms + 50:
            warnings.append(warning("VLM_BUDGET_EXHAUSTED", "剩余时间不够发起字段补读", raw_image_id=raw_image_id, label_id=label["label_id"]))
            for obs in observations:
                if obs["label_id"] == label["label_id"] and obs.get("selected"):
                    obs["outcome"] = "VLM_BUDGET_EXHAUSTED"
                    obs["dispatch_state"] = "SKIPPED"
            continue
        call_box: dict[str, Any] = {}
        route = (extracted.get(label["label_id"]) or {}).get("route") or {}
        cold_start = route_is_cold_start(route)

        def runner(label=label, missing=missing, internal=internal, call_box=call_box, vlm_cap_ms=vlm_cap_ms, cold_start=cold_start):
            doc = documents_ocr.get(label["label_id"]) or {}
            encode_started = time.perf_counter()
            roi = load_bgr(repo.asset_path(label["roi_ref"], ".png")) if label.get("roi_ref") else None
            image_b64 = ""
            width = height = 0
            if roi is not None and roi.size:
                height, width = roi.shape[:2]
                ok, encoded = cv2.imencode(".jpg", roi, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if ok:
                    image_b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
            call_box["encode_ms"] = int((time.perf_counter() - encode_started) * 1000)
            return engines.vlm.complete({
                "sha256": label["sha256"],
                "requested_fields": list(dict.fromkeys([*missing, *internal])),
                "field_semantics": _task_rules(task),
                "supplier_resolution": task["profile_snapshot"]["business"].get("supplier_resolution"),
                "field_diagnostic": bool(task["config"].get("field_diagnostic")),
                "label_id": label["label_id"],
                "task_id": task["task_id"],
                "raw_image_id": raw_image_id,
                "ocr_stage_revision": _revision(repo, task["task_id"], "OCR"),
                "stage_revision": _revision(repo, task["task_id"], "FIELD_VLM"),
                "image_base64": image_b64,
                "image_width": width,
                "image_height": height,
                "roi_status": label.get("crop_status"),
                "ocr_blocks": [
                    {
                        "block_id": block.get("block_id"),
                        "text": block.get("text") or "",
                        "confidence": block.get("confidence"),
                        "polygon_roi": block.get("polygon_roi"),
                        **({"line_id": block.get("line_id")} if block.get("line_id") is not None else {}),
                    }
                    for block in (doc.get("blocks") or [])
                ],
                "candidates": [
                    {"key": item.get("key"), "value_raw": item.get("value_raw"), "role_basis": item.get("role_basis")}
                    for item in (extracted.get(label["label_id"]) or {}).get("candidates") or []
                ],
                "prompt_version": prompt_version,
                **({"acceptance": task["config"].get("vlm_acceptance")} if task["config"].get("vlm_acceptance") in {"legacy", "strict"} else {}),
                "cold_start": cold_start,
                "roi_to_raw": label.get("roi_to_raw"),
                "visible_regions": label.get("visible_regions"),
                "occluded_regions": label.get("occluded_regions"),
                "max_inference_ms": vlm_cap_ms,
                "call_budget_ms": call_box.get("budget_ms"),
                "cancel": call_box.get("cancel"),
            })

        receipt = engines.vlm_sched.submit(
            {
                "task_id": task["task_id"],
                "raw_image_id": raw_image_id,
                "run_attempt": task.get("run_attempt") or 0,
                "purpose": "FIELD_EVIDENCE",
                "stage_id": "FIELD_VLM",
                "stage_revision": _revision(repo, task["task_id"], "FIELD_VLM"),
                "label_id": label["label_id"],
                "priority": 1,
                "remaining_ms": vlm_cap_ms,
                "deadline_perf": vlm_deadline,
                "max_inference_ms": vlm_cap_ms,
                "vlm_hard_limit_ms": hard_ms,
                "call_box": call_box,
            },
            runner,
        )
        dispatches.append(receipt)
        fields, notes = receipt.get("value") or ([], [])
        warnings.extend(notes or [])
        current = next(obs for obs in observations if obs["label_id"] == label["label_id"] and obs.get("selected"))
        current["cold_start"] = cold_start
        current["prompt_version"] = prompt_version or LEGACY_VERSION
        current["queue_ms"] = receipt.get("queue_ms")
        current["inference_ms"] = receipt.get("inference_ms")
        current["total_wait_ms"] = receipt.get("total_wait_ms")
        current["encode_ms"] = call_box.get("encode_ms")
        current["dispatch_state"] = receipt.get("state")
        current["dispatch_reason"] = receipt.get("reason")
        current["attempts"] = receipt.get("attempts")
        current["rejections"] = []
        current["field_diagnostics"] = []
        current["vlm_counts"] = {
            "model_returned": 0,
            "enter_local_reread": 0,
            "reread_executed": 0,
            "evidence_passed": 0,
            "adopted": 0,
        }
        for note in notes or []:
            detail = dict(note.get("detail") or {})
            key = detail.get("key") or (note.get("pending") or note.get("clue") or {}).get("key")
            code = note.get("code")
            if code == "VLM_RAW_FIELD_DIAGNOSTIC" and detail.get("raw_fields"):
                current.setdefault("raw_field_diagnostics", []).extend(detail.get("raw_fields") or [])
                continue
            if code and code not in {"VLM_UNVERIFIED_CLUE", "VLM_RAW_FIELD_DIAGNOSTIC"}:
                current["rejections"].append({"key": key, "code": code})
            if code == "VLM_UNVERIFIED_CLUE":
                current["vlm_counts"]["enter_local_reread"] += 1
            if detail:
                current["field_diagnostics"].append(detail)
            elif key and code and code != "VLM_RAW_FIELD_DIAGNOSTIC":
                current["field_diagnostics"].append({"key": key, "code": code, "enter_verify": False})
        returned_keys = []
        clues = []
        evidence_keys: list[str] = []
        if receipt.get("reason"):
            current["outcome"] = receipt["reason"]
            warnings.append(warning(receipt["reason"], "字段补证未完成", raw_image_id=raw_image_id, label_id=label["label_id"]))
        for note in notes or []:
            code = (note or {}).get("code")
            if code == "VLM_ROLE_UNCONFIRMED":
                pending = dict(note.get("pending") or {})
                pending["label_id"] = label["label_id"]
                observations.append(_pending_observation(label, pending, "ROLE_UNCONFIRMED"))
                if pending.get("key"):
                    returned_keys.append(pending["key"])
            elif code == "VLM_UNVERIFIED_CLUE":
                clue = dict(note.get("clue") or {})
                clue["label_id"] = label["label_id"]
                clues.append(clue)
                if clue.get("key"):
                    returned_keys.append(clue["key"])
            elif (note.get("detail") or {}).get("key"):
                returned_keys.append(note["detail"]["key"])
        parseq = getattr(engines, "parseq", None)
        if parseq is not None and getattr(parseq, "backend", "") != "parseq-http":
            parseq = None
        first_read_blocks = (documents_ocr.get(label["label_id"]) or {}).get("blocks") or []
        promoted, still_pending, local_ms = reread_vlm_clues(
            load_bgr(repo.asset_path(label["roi_ref"], ".png")) if label.get("roi_ref") else None,
            label.get("roi_to_raw"),
            clues,
            getattr(engines, "ocr", None),
            label.get("sha256") or "",
            deadline=deadline,
            parseq=parseq,
            first_read_blocks=first_read_blocks,
        )
        current["local_ocr_ms"] = local_ms
        if local_ms is not None:
            current["vlm_counts"]["reread_executed"] += 1
        for item in promoted:
            item["vlm_origin"] = True
            item["evidence_ids"] = [f"E-{repo.next_counter(task['task_id'], 'evidence'):04d}"]
            item["field_candidate_id"] = f"FC-{repo.next_counter(task['task_id'], 'field')}"
            observations.append(item)
            if item.get("key"):
                evidence_keys.append(item["key"])
                returned_keys.append(item["key"])
        for clue in still_pending:
            observations.append(_pending_observation(label, clue, "UNVERIFIED"))
        if not receipt.get("reason"):
            role_codes = [
                note.get("code")
                for note in notes or []
                if note.get("code") in {
                    "VLM_ROLE_UNCONFIRMED",
                    "VLM_PREFIX_UNRECOGNIZED",
                    "VLM_LINE_BIND_FAILED",
                    "VLM_ROLE_MISMATCH",
                    "VLM_BLOCK_ID_INVALID",
                }
            ]
            if evidence_keys or fields:
                current["outcome"] = "ACCEPTED"
            elif clues and not role_codes:
                current["outcome"] = "VLM_UNVERIFIED"
            elif role_codes:
                current["outcome"] = role_codes[0] if len(set(role_codes)) == 1 else "VLM_ROLE_UNCONFIRMED"
            else:
                current["outcome"] = "VLM_EMPTY"
        current["vlm_counts"]["model_returned"] = len(set(returned_keys))
        for field in fields or []:
            if not field.get("value_raw") or not field.get("polygon_roi"):
                continue
            raw_value = field["value_raw"]
            if field.get("key"):
                returned_keys.append(field["key"])
                evidence_keys.append(field["key"])
            observations.append({
                "label_id": label["label_id"],
                "key": field["key"],
                "value_raw": raw_value,
                "value": normalize_value(field["key"], raw_value),
                "engine": "Qwen2.5-VL",
                "engine_score": None,
                "role_basis": field.get("role_basis") or "VLM",
                "trust_tier": field.get("trust_tier"),
                "requires_human_review": field.get("requires_human_review"),
                "vlm_origin": True,
                "polygon_raw": apply_polygon(label["roi_to_raw"], field["polygon_roi"]) if field.get("polygon_roi") else None,
                "evidence_quote": field.get("evidence_quote"),
                "evidence_ids": [f"E-{repo.next_counter(task['task_id'], 'evidence'):04d}"],
                "field_candidate_id": f"FC-{repo.next_counter(task['task_id'], 'field')}",
                "block_ids": field.get("block_ids") or ([field["block_id"]] if field.get("block_id") else []),
                "prefix_block_ids": field.get("prefix_block_ids") or [],
                "value_block_ids": field.get("value_block_ids") or [],
                "enter_verify": True,
            })
        current["returned_fields"] = list(dict.fromkeys(returned_keys))
        current["vlm_counts"]["evidence_passed"] = len(set(evidence_keys))
        current["eligible_fields"] = list(dict.fromkeys(evidence_keys))
        adopted_keys = []
        for field in fields or []:
            if field.get("key") and field.get("value_raw") and field.get("polygon_roi"):
                adopted_keys.append(field["key"])
        for item in promoted:
            if item.get("key") and item.get("value"):
                adopted_keys.append(item["key"])
        current["adopted_fields"] = list(dict.fromkeys(adopted_keys))
        current["vlm_counts"]["adopted"] = len(current["adopted_fields"])
    selected = [obs for obs in observations if obs.get("selected")]
    outcomes = [obs.get("outcome") for obs in selected]
    reason = None
    if outcomes and "ACCEPTED" not in outcomes:
        reason = next((item for item in outcomes if item), None)
    called = bool(dispatches)
    return {
        "status": "COMPLETED" if called else "SKIPPED",
        "warnings": warnings,
        "reason": reason,
        "payload": {"observations": observations},
        "dispatches": dispatches,
        "queue_ms": sum(int(item.get("queue_ms") or 0) for item in dispatches),
    }


def stage_codes(task, repo, engines, settings, budget_ms: int, role: str) -> dict:
    labels = [item for item in _labels(repo, task["task_id"]) if item.get("role") == role]
    observations = _payload(repo, task["task_id"], "CROP").get("observations") or []
    if not labels:
        return {"status": "SKIPPED", "reason": "NO_STK_LABEL" if role == "stk" else "NO_PPR_LABEL", "warnings": [], "payload": {"results": []}}
    warnings = []
    results = []
    for label in labels:
        owned = [code for code in observations if code.get("owner_label_id") == label["label_id"]]
        accepted = []
        diagnostic = []
        for code in owned:
            record = dict(code)
            record["evidence_id"] = f"E-{repo.next_counter(task['task_id'], 'evidence'):04d}"
            record["label_id"] = label["label_id"]
            reliable = (
                code.get("owner_status") == "BOUND"
                and code.get("protocol_status") == "VALID"
                and code.get("protocol_role") == role
                and code.get("quad_raw")
            )
            if reliable:
                record["accepted"] = True
                accepted.append(record)
            else:
                record["accepted"] = False
                diagnostic.append(record)
                reason = "CODE_UNREADABLE"
                message = "码未进入有效结果"
                if code.get("owner_status") == "CONFLICT":
                    reason = "CODE_OWNER_CONFLICT"
                elif code.get("owner_status") == "BOUND" and code.get("protocol_status") == "INVALID":
                    reason = "CODE_PROTOCOL_INVALID"
                    message = FORMAT_MISMATCH_TEXT
                elif code.get("protocol_status") == "INVALID":
                    reason = "CODE_PROTOCOL_INVALID"
                elif code.get("protocol_status") == "UNCONFIGURED":
                    reason = "CODE_PROTOCOL_UNCONFIGURED"
                warnings.append(warning(reason, message, raw_image_id=label["raw_image_id"], label_id=label["label_id"]))
        if not accepted and not owned:
            warnings.append(warning("CODE_UNREADABLE", "已确认标签但没有读出有效码", raw_image_id=label["raw_image_id"], label_id=label["label_id"]))
        results.append({
            "label_id": label["label_id"],
            "raw_image_id": label["raw_image_id"],
            "source": role,
            "codes": accepted,
            "diagnostic": diagnostic,
            "warnings": [item["code"] for item in warnings if item.get("label_id") == label["label_id"]],
        })
    return {"status": "COMPLETED", "warnings": warnings, "reason": None, "payload": {"results": results}}


def build_finalize_payload(task: dict, repo) -> dict:
    labels = _labels(repo, task["task_id"])
    extracted = {item["label_id"]: item for item in _payload(repo, task["task_id"], "EXTRACT").get("labels") or []}
    parseq_reads = _payload(repo, task["task_id"], "PARSEQ").get("reads") or []
    vlm_all = _payload(repo, task["task_id"], "FIELD_VLM").get("observations") or []
    vlm_obs = [item for item in vlm_all if item.get("value") and not item.get("provisional")]
    vlm_plans = {item.get("label_id"): item for item in vlm_all if item.get("trigger")}
    documents_ocr = {item["label_id"]: item for item in _payload(repo, task["task_id"], "OCR").get("documents") or []}
    ocr_fallback_on = ((task.get("profile_snapshot") or {}).get("server") or {}).get("ocr_strong_fallback") is True
    required = task["profile_snapshot"]["business"].get("required_supplier_fields") or ["material_name", "batch_no"]
    resolved_by_label = {}
    label_trust: dict[str, str] = {}
    evidence = []
    verify_rules = _task_rules(task)
    for label in labels:
        if label.get("role") != "supplier":
            continue
        route = (extracted.get(label["label_id"]) or {}).get("route") or {}
        cold = route_is_cold_start(route)
        if cold:
            label_trust[label["label_id"]] = "cold_start"
        with rules_scope(verify_rules):
            candidates = list((extracted.get(label["label_id"]) or {}).get("candidates") or [])
            candidates.extend([item for item in parseq_reads if item.get("label_id") == label["label_id"]])
            candidates.extend([item for item in vlm_obs if item.get("label_id") == label["label_id"]])
            if cold:
                bounds = polygon_bounds(label["polygon_raw"]) if label.get("polygon_raw") else (0, 0, 1, 1)
                supplement = supplement_provisional_ocr(
                    candidates,
                    (documents_ocr.get(label["label_id"]) or {}).get("blocks") or [],
                    bounds,
                    list(FIELD_KEYS),
                )
                for row in supplement:
                    row["evidence_ids"] = [f"E-{repo.next_counter(task['task_id'], 'evidence'):04d}"]
                    row["field_candidate_id"] = f"FC-{repo.next_counter(task['task_id'], 'field')}"
                candidates.extend(supplement)
            if ocr_fallback_on:
                candidates.extend(
                    _strong_ocr_fallback(
                        task,
                        repo,
                        label,
                        vlm_plans.get(label["label_id"]),
                        (documents_ocr.get(label["label_id"]) or {}).get("blocks") or [],
                        candidates,
                    )
                )
            candidates = rebuild_expiry(candidates, verify_rules)
            resolved = resolve_fields(
                candidates,
                required_keys=list(dict.fromkeys([*FIELD_KEYS, *required])),
                occluded_polygons=_region_outers(label.get("occluded_regions")),
                supplier_resolution=task["profile_snapshot"]["business"].get("supplier_resolution"),
                field_rules=verify_rules,
                ocr_blocks=(documents_ocr.get(label["label_id"]) or {}).get("blocks") or [],
            )
        for field in resolved:
            for cand in field.get("candidates") or []:
                if cand.get("evidence_ids"):
                    evidence.append(_evidence_from_candidate(task["task_id"], label, cand, field["status"]))
        resolved_by_label[label["label_id"]] = resolved
    codes = []
    for code_stage in ("STK_CODES", "PPR_CODES"):
        for result in _payload(repo, task["task_id"], code_stage).get("results") or []:
            for code in result.get("codes") or []:
                item = dict(code)
                item["accepted"] = True
                codes.append(item)
                evidence.append({
                    "evidence_id": code["evidence_id"],
                    "task_id": task["task_id"],
                    "raw_image_id": code["raw_image_id"],
                    "label_id": code["label_id"],
                    "source": code.get("source") or result["source"],
                    "polygon_raw": code.get("quad_raw"),
                    "value_raw": code.get("payload_raw") or code.get("payload"),
                    "role_basis": "CODE_PROTOCOL",
                    "acceptance": "ACCEPTED",
                })
    for code in codes:
        code["evidence_id"] = code.get("evidence_id")
    business = task["profile_snapshot"]["business"]
    binding = bind_packages(labels, codes, business)
    verification = verify(
        task.get("order_snapshot"),
        resolved_by_label,
        binding,
        business,
        identification_only=bool(task.get("config", {}).get("qr_only")),
    )
    return {
        "resolved": resolved_by_label,
        "evidence": evidence,
        "codes": codes,
        "label_trust": label_trust,
        "verification": verification,
    }


def stage_finalize(task, repo, engines, settings, budget_ms: int) -> dict:
    """字段定稿、读码汇总与证据；追踪与 SQLite 由发布路径处理。"""
    return {
        "status": "COMPLETED",
        "warnings": [],
        "reason": None,
        "payload": build_finalize_payload(task, repo),
    }


def _payload(repo, task_id: str, stage_id: str) -> dict:
    stage = repo.latest_stage(task_id, stage_id)
    if not stage or not stage.get("output_ref"):
        return {}
    body = repo.read_json(stage["output_ref"]) or {}
    return body.get("payload") or {}


def _labels(repo, task_id: str) -> list[dict]:
    return list(_payload(repo, task_id, "CROP").get("labels") or [])


_DETECTOR_FATAL = {
    "DETECTOR_MANIFEST_INVALID",
    "DETECTOR_MANIFEST_MISMATCH",
    "DETECTOR_INIT_FAILED",
    "DETECTOR_OUTPUT_INVALID",
}


def _class_names(engines) -> list[str]:
    model = getattr(engines.detector, "model", None) or {}
    if model.get("roles"):
        return list(model["roles"])
    manifest = getattr(engines.detector, "_manifest", None) or {}
    return canonical_class_names(manifest.get("classes") or [])


def _ocr_signature(task: dict, engines) -> str:
    server = (task.get("profile_snapshot") or {}).get("server") or {}
    configured = (server.get("ocr_signature") or "").strip()
    if configured:
        return configured
    signature = getattr(engines.ocr, "signature", None)
    return signature() if callable(signature) else ""


def _blank_timings() -> dict:
    return {
        "layout_queue": 0,
        "layout_preprocess": 0,
        "layout_inference": 0,
        "layout_roi_load_ms": None,
        "admission_ms": None,
        "ocr_prepare_ms": None,
        "uie": 0,
        "uie_call_ms": None,
        "field_postprocess_ms": None,
        "unclassified_ms": None,
    }


def _extract_route_unclassified(label_ms: int, timings: dict) -> int:
    parts = (
        "layout_queue",
        "layout_preprocess",
        "layout_inference",
        "layout_roi_load_ms",
        "admission_ms",
        "ocr_prepare_ms",
        "uie_call_ms",
        "field_postprocess_ms",
    )
    known = sum(int(timings.get(key) or 0) for key in parts)
    return max(0, label_ms - known)


def _layout_for_label(label, blocks, doc, repo, engines, layout_info, legacy, mode, geometry_version, budget_ms: int) -> dict:
    timings = _blank_timings()
    if legacy:
        return {"status": "SKIPPED", "reason": "LEGACY_LAYOUT_SNAPSHOT", "scores": None, "timings_ms": timings}
    if mode == "off" or not layout_info:
        return {"status": "SKIPPED", "reason": "LAYOUT_MODE_OFF", "scores": None, "timings_ms": timings}
    if not layout_info.get("available"):
        return {
            "status": "FAILED",
            "reason": layout_info.get("reason") or "LAYOUT_RELEASE_UNAVAILABLE",
            "scores": None,
            "timings_ms": timings,
            "release_id": layout_info.get("release_id"),
        }
    roi = None
    roi_load_ms = None
    if label.get("crop_status") == "READY" and label.get("roi_ref"):
        roi_started = time.perf_counter()
        roi = load_bgr(repo.asset_path(label["roi_ref"], ".png"))
        roi_load_ms = elapsed_ms(roi_started)
    limit = min(int(layout_info.get("max_ms") or budget_ms), budget_ms)
    result = engines.layout.predict(
        roi,
        blocks,
        raw_to_roi=label.get("raw_to_roi"),
        ocr_signature=doc.get("ocr_signature") or "",
        geometry_version=geometry_version,
        release=layout_info,
        budget_ms=limit,
    )
    merged = dict(timings)
    for key, value in (result.get("timings_ms") or {}).items():
        merged[key] = value
    merged["layout_roi_load_ms"] = roi_load_ms
    result["timings_ms"] = merged
    return result


def _supplier_vlm_suppressed(
    resolved: list[dict],
    merged: list[dict] | None,
    *,
    business: dict | None = None,
) -> bool:
    from mie.recognition.supplier_resolution import supplier_resolution_of, supplier_vlm_suppressed

    resolution = supplier_resolution_of(business or {})
    return supplier_vlm_suppressed(resolved, merged, resolution=resolution)


def vlm_targets(resolved: list[dict], *, required: list[str], fallback_fields: list[str]) -> list[str]:
    """已有合格单值的字段不再补读。必核缺项排在其余配置字段前面。冲突仍可补证。"""
    order = []
    for key in [*required, *fallback_fields]:
        if key in FIELD_KEYS and key not in order:
            order.append(key)
    by_key = {item["key"]: item for item in resolved}
    wanted = []
    for key in order:
        if (by_key.get(key) or {}).get("status") in {"RECOGNIZED", "PROVISIONAL"}:
            continue
        wanted.append(key)
    return wanted


def choose_vlm_labels(rows: list[dict]) -> list[dict]:
    """每张原图只选一个标签：必核缺项多的优先，其次可读性，最后标签号。"""
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["raw_image_id"], []).append(row)
    chosen = []
    for items in grouped.values():
        ranked = sorted(
            items,
            key=lambda item: (-int(item.get("missing_required") or 0), -float(item.get("readable") or 0), item["label_id"]),
        )
        best = dict(ranked[0])
        best["selected"] = True
        best["quota_reason"] = None
        chosen.append(best)
        for other in ranked[1:]:
            skipped = dict(other)
            skipped["selected"] = False
            skipped["quota_reason"] = "VLM_IMAGE_QUOTA"
            chosen.append(skipped)
    return chosen


def _attach_reread_crops(repo, label: dict | None, lines: list[dict], blocks: list[dict]) -> list[dict]:
    roi = None
    if label and label.get("roi_ref") and label.get("roi_to_raw"):
        try:
            roi = load_bgr(repo.asset_path(label["roi_ref"], ".png"))
        except Exception:
            roi = None
    height = width = 0
    if roi is not None and getattr(roi, "size", 0):
        height, width = roi.shape[:2]
    prepared = []
    for line in lines:
        item = dict(line)
        item.pop("image", None)
        own = set(line.get("block_ids") or [])
        blockers = [
            block.get("polygon_raw")
            for block in blocks
            if block.get("block_id") not in own and block.get("polygon_raw") and _find_anchors(block.get("text") or "")
        ]
        if roi is not None and width and height:
            box = batch_region_in_roi(
                line.get("polygon_raw"),
                label.get("roi_to_raw"),
                width,
                height,
                anchor_only=bool(line.get("anchor_only")),
                blockers=blockers,
            )
            if box:
                x1, y1, x2, y2 = box
                item["image"] = roi[y1:y2, x1:x2]
                item["roi_box"] = [x1, y1, x2, y2]
        prepared.append(item)
    return prepared


def _pending_observation(label: dict, clue: dict, outcome: str) -> dict:
    polygon = clue.get("polygon_roi")
    return {
        "label_id": label["label_id"],
        "key": clue.get("key"),
        "value_raw": clue.get("value_raw"),
        "value": None,
        "engine": "Qwen2.5-VL",
        "engine_score": None,
        "role_basis": "VLM_UNVERIFIED",
        "polygon_raw": apply_polygon(label.get("roi_to_raw"), polygon) if polygon and label.get("roi_to_raw") else None,
        "evidence_quote": clue.get("evidence_quote"),
        "provisional": True,
        "vlm_origin": True,
        "outcome": outcome,
    }


def reread_vlm_clues(roi, roi_to_raw, clues: list[dict], ocr, sha: str, *, deadline: float, parseq=None, first_read_blocks=None):
    """同一安全区域的多条线索合并成一次局部 OCR。预算不够或角色仍无法确认时保持待核。"""
    if not clues:
        return [], [], None
    if roi is None or not getattr(roi, "size", 0) or ocr is None or time.perf_counter() >= deadline:
        return [], list(clues), None
    promoted = []
    pending = []
    started = time.perf_counter()
    for group in _cluster_clues(clues):
        if time.perf_counter() >= deadline:
            pending.extend(group)
            continue
        cropped = _clue_crop(roi, [item.get("polygon_roi") for item in group])
        if cropped is None:
            pending.extend(group)
            continue
        crop, origin = cropped
        blocks, _notes, _timings = _ocr_read(ocr, crop, f"{sha}:vlm-clue", None)
        blocks = _shift_blocks_to_roi(blocks, origin)
        if time.perf_counter() > deadline:
            for clue in group:
                expired = dict(clue)
                expired["reread_expired"] = True
                pending.append(expired)
            continue
        text = "\n".join(block.get("text") or "" for block in blocks)
        if parseq is not None and any(item.get("key") == "batch_no" for item in group) and time.perf_counter() < deadline:
            text = _parseq_text(parseq, crop, text)
        for clue in group:
            confirmed = _confirm_reread_text(
                text,
                blocks,
                clue,
                roi_to_raw,
                getattr(ocr, "backend", ""),
                first_read_blocks=first_read_blocks,
            )
            if confirmed:
                promoted.append(confirmed)
            else:
                pending.append(clue)
    return promoted, pending, int((time.perf_counter() - started) * 1000)


def promote_vlm_clue(roi, roi_to_raw, clue: dict, ocr, sha: str) -> dict | None:
    """图上没有原文的线索必须由局部复读确认完整值和字段角色。"""
    if roi is None or not getattr(roi, "size", 0) or ocr is None:
        return None
    cropped = _clue_crop(roi, [clue.get("polygon_roi")])
    if cropped is None:
        return None
    crop, origin = cropped
    blocks, _notes, _timings = _ocr_read(ocr, crop, f"{sha}:vlm-clue", None)
    blocks = _shift_blocks_to_roi(blocks, origin)
    text = "\n".join(block.get("text") or "" for block in blocks)
    return _confirm_reread_text(text, blocks, clue, roi_to_raw, getattr(ocr, "backend", ""))


def _shift_blocks_to_roi(blocks: list[dict], origin: tuple[int, int]) -> list[dict]:
    x0, y0 = origin
    if not x0 and not y0:
        return blocks
    shifted = []
    for block in blocks or []:
        item = dict(block)
        polygon = item.get("polygon_roi")
        if polygon:
            item["polygon_roi"] = [[float(point[0]) + x0, float(point[1]) + y0] for point in polygon]
        shifted.append(item)
    return shifted


def _confirm_reread_text(
    text: str,
    blocks: list,
    clue: dict,
    roi_to_raw,
    backend: str,
    *,
    first_read_blocks=None,
) -> dict | None:
    from mie.adapters.vlm_accept import _bind_role, _locate_value, local_role

    raw = clue.get("value_raw") or ""
    key = clue.get("key")
    polygon = clue.get("polygon_roi")
    block_ids = [item for item in (clue.get("block_ids") or []) if isinstance(item, str)]
    support, located, _diag = _locate_value(blocks, polygon, key, raw, block_ids)
    spec = {"ocr_blocks": blocks, "candidates": []}
    role = None
    binding = None
    if support == "value" and located:
        role, _code, binding = _bind_role(spec, key, raw, located, None)
    if not role:
        role = local_role(key, text, raw)
    if not role and first_read_blocks and polygon:
        role, _code, binding = _first_read_role_for_clue(first_read_blocks, key, raw, polygon)
    value = normalize_value(key, raw) if role else None
    if not role or not value:
        return None
    score_blocks = located or []
    if binding and (binding.get("near") or binding.get("line")):
        score_blocks = list(binding.get("near") or located or [])
    elif support != "value":
        score_blocks = [block for block in blocks if _contains_reread_value(block, key, raw)]
    score = min((float(block.get("confidence") or 0) for block in score_blocks), default=0.0) if score_blocks else 0.0
    return {
        "label_id": clue.get("label_id"),
        "key": clue.get("key"),
        "value_raw": raw,
        "value": value,
        "engine": "PARSeq" if backend == "parseq-http" else "PaddleOCR",
        "engine_score": score,
        "ocr_score": score,
        "role_basis": role,
        "polygon_raw": apply_polygon(roi_to_raw, polygon) if roi_to_raw and polygon else polygon,
        "evidence_quote": text,
        "backend": backend,
        "localize_source": "Qwen2.5-VL",
        "read_source": backend or "paddleocr",
        "provisional": False,
    }


def _parseq_text(parseq, crop, ocr_text: str) -> str:
    if not mentions_role(ocr_text, "batch_no"):
        return ocr_text
    try:
        rows, _notes = parseq.read_lines("", [{"key": "batch_no", "label_id": "vlm", "line_id": 1, "image": crop}])
    except Exception:
        return ocr_text
    extra = "\n".join(row.get("text") or "" for row in rows or [])
    return f"{ocr_text}\n{extra}" if extra else ocr_text


def _cluster_clues(clues: list[dict]) -> list[list[dict]]:
    boxes = [_clue_bounds(clue) for clue in clues]
    parent = list(range(len(clues)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for left in range(len(clues)):
        for right in range(left + 1, len(clues)):
            if boxes[left] and boxes[right] and _bounds_near(boxes[left], boxes[right]):
                parent[find(left)] = find(right)
    groups: dict[int, list] = {}
    for index, clue in enumerate(clues):
        groups.setdefault(find(index), []).append(clue)
    return list(groups.values())


def _clue_bounds(clue: dict):
    polygon = clue.get("polygon_roi") or []
    try:
        return polygon_bounds(polygon)
    except (TypeError, ValueError, IndexError):
        return None


def _bounds_near(left, right) -> bool:
    ax1, ay1, ax2, ay2 = left
    bx1, by1, bx2, by2 = right
    gap_x = max(0.0, max(ax1, bx1) - min(ax2, bx2))
    gap_y = max(0.0, max(ay1, by1) - min(ay2, by2))
    return gap_x <= 16 and gap_y <= 16


def _clue_crop(roi, polygons: list):
    height, width = roi.shape[:2]
    points = [point for polygon in polygons if polygon for point in polygon]
    if not points:
        return None
    try:
        xs = [float(point[0]) for point in points]
        ys = [float(point[1]) for point in points]
    except (TypeError, ValueError, IndexError):
        return None
    span_h = max(ys) - min(ys)
    pad = max(4, int(span_h * 0.35))
    x1, y1 = max(0, int(min(xs)) - pad), max(0, int(min(ys)) - pad)
    x2, y2 = min(width, int(max(xs)) + pad), min(height, int(max(ys)) + pad)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return roi[y1:y2, x1:x2], (x1, y1)


def _contains_reread_value(block: dict, key: str, raw: str) -> bool:
    from mie.adapters.vlm_accept import _contains_value

    return _contains_value(key, block.get("text") or "", raw)


def _first_read_role_for_clue(blocks: list, key: str, raw: str, polygon):
    """用复读已证实的 ROI 位置，在首读块上找重叠区域并绑定前缀角色；不要求首读含完整值。"""
    from mie.adapters.vlm_accept import _bind_role, _boxes_overlap, _line_text

    if not polygon or not blocks:
        return None, None, None
    value_blocks = [
        block
        for block in blocks
        if block.get("polygon_roi") and _boxes_overlap(polygon, block["polygon_roi"])
    ]
    if not value_blocks:
        return None, None, None
    anchor_right = max(point[0] for block in value_blocks for point in (block.get("polygon_roi") or []))
    prefix_blocks = [
        block
        for block in blocks
        if block.get("polygon_roi")
        and max(point[0] for point in block["polygon_roi"]) <= anchor_right + 2
        and block not in value_blocks
    ]
    window = sorted(prefix_blocks + value_blocks, key=lambda item: min(point[0] for point in item.get("polygon_roi") or [[0]]))
    spec = {"ocr_blocks": blocks, "candidates": []}
    role, code, binding = _bind_role(spec, key, raw, value_blocks, None)
    if role:
        return role, code, binding
    from mie.recognition import _find_anchors

    merged = _line_text(window)
    if any(hit.get("key") == key for hit in _find_anchors(merged)):
        partial = "".join(block.get("text") or "" for block in value_blocks)
        role, code, binding = _bind_role(spec, key, partial or raw, value_blocks, None)
        if role:
            return role, code, binding
        return key, None, {"near": window, "text": merged}
    return None, None, binding


def _task_rules(task: dict | None) -> dict | None:
    snap = ((task or {}).get("profile_snapshot") or {}).get("field_semantics")
    if isinstance(snap, dict) and snap.get("roles"):
        return snap
    return None


def _stamp_rules(decision: dict) -> None:
    from mie.recognition import active_rules

    rules = active_rules()
    decision["rules_version"] = rules.get("rules_version")
    decision["rules_digest"] = rules.get("digest")


def _extract_for_route(decision: dict, blocks: list[dict], _bounds, engines, budget_ms: int) -> list[dict]:
    timings = decision.setdefault("timings_ms", _blank_timings())
    targets = [key for key in (decision.get("targets") or FIELD_KEYS) if key in FIELD_KEYS]
    entry = decision.get("entry")
    if entry not in {"UIE", "VLM"}:
        entry = "UIE" if decision.get("requested_channel") == "UIE" else "VLM"
        decision["entry"] = entry
    _stamp_rules(decision)
    bounds = _bounds or (0, 0, 1, 1)
    if entry != "UIE":
        post_started = time.perf_counter()
        rule_found = extract_fields(blocks, engine="PaddleOCR", label_bounds=bounds)
        kept, gaps, internal, sources = finish_vlm_entry(targets, blocks, _bounds, rule_found=rule_found)
        timings["field_postprocess_ms"] = elapsed_ms(post_started)
        decision["executed_channel"] = "VLM"
        decision["base_channel"] = "VLM"
        decision["requested_channel"] = "VLM"
        decision["field_gaps"] = list(gaps)
        decision["field_gaps_version"] = 1
        decision["vlm_fields"] = gaps
        decision["vlm_internal"] = internal
        decision["vlm_reason"] = decision.get("vlm_reason") or "GATE_FAILED"
        decision["uie_scores"] = []
        decision["field_sources"] = sources
        return kept
    route_started = time.perf_counter()
    content = ""
    char_map: list = []
    content_prepared: list | None = None
    results: list = []
    try:
        uie = getattr(engines, "uie", None)
        available = getattr(uie, "available", None)
        if uie is None or (callable(available) and not available()):
            raise UieUnavailable("UIE_ENGINE_UNAVAILABLE")
        from mie.recognition import prepare_match_text, serialize_ocr

        prep_started = time.perf_counter()
        content, char_map = serialize_ocr(blocks)
        content_prepared = prepare_match_text(content)
        prompts = select_uie_prompts(blocks, content=content, content_prepared=content_prepared)
        timings["ocr_prepare_ms"] = elapsed_ms(prep_started)
        call_started = time.perf_counter()
        results = engines.uie.extract(content, prompts, timeout_s=max(0.2, budget_ms / 1000))
        timings["uie_call_ms"] = elapsed_ms(call_started)
        timings["uie"] = int((time.perf_counter() - route_started) * 1000)
        decision["uie_prompts"] = prompts
    except Exception as exc:
        timings["uie"] = int((time.perf_counter() - route_started) * 1000)
        if timings.get("uie_call_ms") is None and timings.get("ocr_prepare_ms") is not None:
            timings["uie_call_ms"] = max(0, timings["uie"] - int(timings["ocr_prepare_ms"]))
        code = _uie_failure_code(exc)
        post_started = time.perf_counter()
        rule_found = extract_fields(blocks, engine="PaddleOCR", label_bounds=bounds)
        kept, gaps, internal, sources = finish_vlm_entry(targets, blocks, _bounds, rule_found=rule_found)
        timings["field_postprocess_ms"] = elapsed_ms(post_started)
        decision["executed_channel"] = "UIE_FAILED"
        decision["base_channel"] = "UIE"
        decision["reason_codes"] = [*(decision.get("reason_codes") or []), code]
        decision["field_gaps"] = list(gaps)
        decision["field_gaps_version"] = 1
        decision["vlm_fields"] = gaps
        decision["vlm_internal"] = internal
        decision["vlm_reason"] = code
        decision["uie_scores"] = [{"key": key, "probability": None, "status": "FAIL", "reason": code} for key in targets]
        decision["field_sources"] = sources
        decision["field_trace"] = _field_trace_from_sources(sources, code)
        return kept
    if not isinstance(results, list):
        results = []
    post_started = time.perf_counter()
    from mie.recognition import _find_anchors

    rule_found = extract_fields(blocks, engine="PaddleOCR", label_bounds=bounds)
    content_anchors = (
        _find_anchors(content, prepared=content_prepared)
        if content and content_prepared is not None
        else []
    )
    kept, sources, gaps, vlm_reason, scores, internal = finish_field_route(
        candidates_from_uie(content, char_map, results, blocks, content_anchors=content_anchors),
        results,
        targets,
        blocks,
        _bounds,
        rule_found=rule_found,
    )
    timings["field_postprocess_ms"] = elapsed_ms(post_started)
    decision["executed_channel"] = "UIE+VLM" if gaps else "UIE"
    decision["base_channel"] = "UIE"
    decision["field_gaps"] = list(gaps)
    decision["field_gaps_version"] = 1
    decision["vlm_fields"] = gaps
    decision["vlm_internal"] = internal
    decision["vlm_reason"] = vlm_reason
    decision["uie_scores"] = scores
    decision["field_sources"] = sources
    decision["field_trace"] = _field_trace(decision, scores, gaps)
    return kept


def _field_trace_from_sources(sources: list[dict], default_reason: str) -> list[dict]:
    rows = []
    for item in sources or []:
        key = item.get("key")
        if not key:
            continue
        source = item.get("source") or "NONE"
        reason = item.get("fallback_reason") or (default_reason if source == "NONE" else None)
        rows.append({"key": key, "layer": source, "reason": reason})
    return rows


def _field_trace(decision: dict, scores: list[dict], gaps: list[str]) -> list[dict]:
    rows = []
    score_map = {item.get("key"): item for item in scores or []}
    for key in FIELD_KEYS:
        src = next((item for item in (decision.get("field_sources") or []) if item.get("key") == key), {})
        layer = src.get("source") or "NONE"
        score = score_map.get(key) or {}
        reason = score.get("reason") or src.get("fallback_reason")
        if key in gaps and not reason:
            reason = decision.get("vlm_reason") or "FIELD_GAP"
        rows.append({"key": key, "layer": layer, "reason": reason, "status": score.get("status")})
    return rows


def _pending_sources(targets: list[str], reason: str) -> list[dict]:
    wanted = set(targets)
    return [
        {"key": key, "source": "NONE", "fallback_reason": reason if key in wanted else None}
        for key in FIELD_KEYS
    ]


def _uie_failure_code(exc: BaseException) -> str:
    import urllib.error

    if isinstance(exc, UieUnavailable):
        return "UIE_ENGINE_UNAVAILABLE"
    if isinstance(exc, TimeoutError):
        return "UIE_TIMEOUT"
    if isinstance(exc, urllib.error.URLError):
        return "UIE_TIMEOUT" if "timed out" in str(exc).lower() else "UIE_ENGINE_UNAVAILABLE"
    text = str(exc).lower()
    if "timed out" in text or "timeout" in text:
        return "UIE_TIMEOUT"
    return "UIE_RESPONSE_INVALID"


def _merged_label_candidates(label_row: dict | None, parseq_reads: list[dict], label_id: str) -> list[dict]:
    merged = list((label_row or {}).get("candidates") or [])
    merged.extend([item for item in parseq_reads if item.get("label_id") == label_id])
    return merged


def _vlm_plan(
    route: dict,
    resolved: list[dict],
    required: list[str],
    fallback: list[str],
    *,
    merged: list[dict] | None = None,
    business: dict | None = None,
) -> dict | None:
    by_key = {item["key"]: item for item in resolved}
    if merged is not None:
        fields = vlm_targets(resolved, required=required, fallback_fields=fallback)
    elif isinstance(route.get("field_gaps"), list):
        fields = [
            key
            for key in route["field_gaps"]
            if key in FIELD_KEYS and (by_key.get(key) or {}).get("status") != "RECOGNIZED"
        ]
    else:
        fields = vlm_targets(resolved, required=required, fallback_fields=fallback)
        if not fields:
            legacy = [key for key in (route.get("vlm_fields") or []) if key in FIELD_KEYS]
            if legacy:
                fields = [key for key in legacy if (by_key.get(key) or {}).get("status") != "RECOGNIZED"]
    fields = [key for key in fields if (by_key.get(key) or {}).get("status") not in {"RECOGNIZED"}]
    if _supplier_vlm_suppressed(resolved, merged, business=business):
        fields = [key for key in fields if key != "supplier"]
    if not fields:
        return None
    internal = [key for key in (route.get("vlm_internal") or []) if key == "shelf_life"]
    if "expiry_date" in fields and not internal and merged:
        from mie.recognition import _ready_shelf

        if not _ready_shelf(merged):
            internal = ["shelf_life"]
    trigger = route.get("vlm_reason") or ("GATE_FAILED" if route.get("entry") == "VLM" else "FIELD_GAP")
    return {"targets": fields, "trigger": trigger, "internal": internal if "expiry_date" in fields else []}


def _partition_blocks(blocks: list[dict], label: dict) -> tuple[list[dict], list[dict]]:
    kept: list[dict] = []
    excluded: list[dict] = []
    for block, reason in _classify_blocks(blocks, label):
        if reason:
            item = dict(block)
            item["exclude_reason"] = reason
            excluded.append(item)
        else:
            kept.append(block)
    kept.sort(key=lambda item: (item.get("line_id", 0), item.get("column_id", 0), item.get("block_id", "")))
    return kept, excluded


def _kept_blocks(blocks: list[dict], label: dict) -> list[dict]:
    kept, _excluded = _partition_blocks(blocks, label)
    return kept


def _excluded_blocks(blocks: list[dict], label: dict) -> list[dict]:
    _kept, excluded = _partition_blocks(blocks, label)
    return excluded


def _classify_blocks(blocks: list[dict], label: dict) -> list[tuple[dict, str | None]]:
    visible = label.get("visible_regions") or []
    occluded = _region_outers(label.get("occluded_regions"))
    ambiguous = _region_outers(label.get("ambiguous_regions"))
    classified = []
    for block in blocks:
        poly = block.get("polygon_raw") or []
        if not poly:
            classified.append((block, "MISSING_POLYGON"))
            continue
        cx = sum(point[0] for point in poly) / len(poly)
        cy = sum(point[1] for point in poly) / len(poly)
        if any(point_in_polygon(cx, cy, region) for region in occluded + ambiguous):
            classified.append((block, "OCCLUDED_OR_AMBIGUOUS"))
            continue
        if visible and not any(point_in_polygon(cx, cy, region["outer"]) for region in visible):
            classified.append((block, "OUTSIDE_VISIBLE"))
            continue
        classified.append((block, None))
    return classified


def _region_outers(regions: list | None) -> list:
    outers = []
    for region in regions or []:
        if isinstance(region, dict) and region.get("outer"):
            outers.append(region["outer"])
        elif isinstance(region, list):
            outers.append(region)
    return outers


def _occluded_ratio(label: dict) -> float:
    area = polygon_area(label.get("polygon_raw") or [])
    if area <= 1:
        return 0.0
    covered = sum(polygon_area(region) for region in _region_outers(label.get("occluded_regions")))
    return covered / area


def _ocr_spec(task, repo, stage_id, kind, label, budget_ms, settings) -> dict:
    revision = _revision(repo, task["task_id"], stage_id)
    return {
        "dispatch_key": f"{task['task_id']}:{revision}:{label['label_id']}:{kind}",
        "kind": kind,
        "task_id": task["task_id"],
        "raw_image_id": label["raw_image_id"],
        "label_id": label["label_id"],
        "stage_id": stage_id,
        "stage_revision": revision,
        "run_attempt": task.get("run_attempt") or 0,
        "device": settings.ocr_device,
        "input_ref": label.get("roi_ref"),
        "remaining_ms": budget_ms,
        "manual": True,
    }


def _revision(repo, task_id: str, stage_id: str) -> int:
    stage = repo.latest_stage(task_id, stage_id)
    return int(stage["stage_revision"]) if stage else 1


def _evidence_from_candidate(task_id: str, label: dict, cand: dict, status: str) -> dict:
    acceptance = cand.get("acceptance")
    if acceptance not in {"ACCEPTED", "REJECTED", "CONFLICT"}:
        acceptance = (
            "ACCEPTED"
            if status in {"RECOGNIZED", "PROVISIONAL"}
            else "CONFLICT"
            if status == "CONFLICT"
            else "REJECTED"
        )
    reason = None if acceptance == "ACCEPTED" else cand.get("reason") or cand.get("role_basis")
    item = {
        "evidence_id": (cand.get("evidence_ids") or [None])[0],
        "task_id": task_id,
        "raw_image_id": label["raw_image_id"],
        "label_id": label["label_id"],
        "key": cand.get("key"),
        "source": cand.get("engine"),
        "vlm_origin": bool(cand.get("vlm_origin") or cand.get("engine") == "Qwen2.5-VL" or cand.get("role_basis") == "VLM"),
        "source_ids": cand.get("block_ids") or [],
        "polygon_raw": cand.get("polygon_raw"),
        "value_raw": cand.get("value_raw"),
        "role_basis": cand.get("role_basis"),
        "acceptance": acceptance,
        "reason": reason,
    }
    if cand.get("ocr_strong"):
        item["ocr_strong"] = True
        item["fallback_trigger"] = cand.get("fallback_trigger")
    return item


_VLM_DEGRADE = {
    "VLM_TIMEOUT",
    "VLM_QUEUE_TIMEOUT",
    "VLM_DISABLED",
    "VLM_QUEUE_FULL",
    "VLM_BUDGET_EXHAUSTED",
    "VLM_IMAGE_QUOTA",
    "VLM_IMAGE_QUOTA_USED",
    "VLM_EMPTY",
    "VLM_INVALID_OUTPUT",
    "VLM_CONNECT_FAILED",
    "VLM_HTTP_ERROR",
    "VLM_MODEL_MISSING",
    "VLM_TRUNCATED",
    "VLM_CALL_FAILED",
    "VLM_ROLE_UNCONFIRMED",
    "VLM_PREFIX_UNRECOGNIZED",
    "VLM_LINE_BIND_FAILED",
    "VLM_ROLE_MISMATCH",
    "VLM_BLOCK_ID_INVALID",
    "VLM_NO_VISIBLE_CLUE",
    "VLM_UNVERIFIED",
}


def _strong_ocr_fallback(task, repo, label: dict, plan: dict | None, blocks: list[dict], existing: list[dict]) -> list[dict]:
    """VLM 降级或只返回一部分时，用同一标签上角色和置信都够的 OCR 锚词补缺。"""
    from mie.recognition import extract_fields

    if not plan:
        return []
    requested = [key for key in (plan.get("requested_fields") or plan.get("missing") or []) if key in FIELD_KEYS]
    if not requested:
        return []
    outcome = plan.get("outcome")
    if outcome == "VLM_NOT_NEEDED":
        return []
    resolved = resolve_fields(
        existing,
        required_keys=list(FIELD_KEYS),
        occluded_polygons=_region_outers(label.get("occluded_regions")),
    )
    held = {item["key"] for item in resolved if item.get("status") in {"RECOGNIZED", "CONFLICT"}}
    if outcome in _VLM_DEGRADE or plan.get("dispatch_state") == "SKIPPED":
        wanted = requested
    elif outcome == "ACCEPTED":
        filled = set(plan.get("eligible_fields") or plan.get("adopted_fields") or [])
        wanted = [key for key in requested if key not in filled]
    else:
        wanted = [key for key in requested if key not in held]
    wanted = [key for key in wanted if key not in held]
    if not wanted:
        return []
    kept = _kept_blocks(blocks, label)
    polygon = label.get("polygon_raw") or []
    if polygon:
        xs = [point[0] for point in polygon]
        ys = [point[1] for point in polygon]
        bounds = (min(xs), min(ys), max(xs), max(ys))
    else:
        bounds = (0, 0, 1, 1)
    by_id = {block.get("block_id"): block for block in kept if block.get("block_id")}
    grouped: dict[str, list[dict]] = {}
    for cand in extract_fields(kept, engine="PaddleOCR", label_bounds=bounds):
        if cand.get("key") not in wanted or cand.get("role_basis") not in {"ANCHOR_SAME_LINE", "ANCHOR_NEXT_LINE"}:
            continue
        if not cand.get("value"):
            continue
        scores = [float((by_id.get(block_id) or {}).get("confidence") or 0) for block_id in cand.get("block_ids") or []]
        if not scores or min(scores) < 0.75:
            continue
        grouped.setdefault(cand["key"], []).append(cand)
    found = []
    for key, items in grouped.items():
        values = {item.get("value") for item in items}
        if len(values) != 1:
            continue
        item = dict(items[0])
        item["ocr_score"] = min(float((by_id.get(block_id) or {}).get("confidence") or 0) for block_id in item.get("block_ids") or [])
        item["engine"] = "PaddleOCR"
        item["ocr_strong"] = True
        item["fallback_trigger"] = outcome
        item["evidence_ids"] = [f"E-{repo.next_counter(task['task_id'], 'evidence'):04d}"]
        item["field_candidate_id"] = f"FC-{repo.next_counter(task['task_id'], 'field')}"
        found.append(item)
    return found


def _public_dispatch(item: dict) -> dict:
    return {key: value for key, value in item.items() if key != "value"}
