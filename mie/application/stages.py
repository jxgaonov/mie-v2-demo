from __future__ import annotations

import base64
import time
from typing import Any

import cv2

from mie.domain.common import FIELD_KEYS, freeze, new_id, warning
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
from mie.adapters import merge_codes
from mie.imaging.labels import (
    assign_roles,
    build_visible_mask,
    canonical_class_names,
    FORMAT_MISMATCH_TEXT,
    code_owner,
    code_retry_decision,
    mask_regions,
    occlusion_sets,
    protocol_of,
    refine_boundary,
    search_window,
    warp_safe_roi,
)
from mie.imaging.quality import inspect_image
from mie.adapters.uie import PROMPTS
from mie.recognition import (
    batch_reread_needed,
    build_checks,
    candidates_from_uie,
    decide_route,
    extract_fields,
    normalize_value,
    serialize_ocr,
)
from mie.verification import bind_packages, verify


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
        "VERIFY": stage_verify,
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
    payload = {
        "scope": {"task_id": task["task_id"], "run_attempt": task.get("run_attempt") or 0},
        "stage": stage_id,
        "status": "SKIPPED" if result["status"] == "SKIPPED" else result["status"],
        "timings_ms": {"queue_ms": result.get("queue_ms") or 0, "execution_ms": elapsed},
        "warnings": result.get("warnings") or [],
        "payload": result.get("payload") or {},
    }
    ref = repo.write_json(task["task_id"], f"{stage_id}-{result['event_id']}.json", payload)
    result["output_ref"] = ref
    result["dispatches"] = [_public_dispatch(item) for item in result.get("dispatches") or []]
    return result


def stage_quality(task, repo, engines, settings, budget_ms: int) -> dict:
    profile = task["profile_snapshot"]["quality_profile"]
    images = []
    warnings = []
    for image in repo.list_images(task["task_id"]):
        bgr = load_bgr(repo.asset_path(image["normalized_ref"], ".png"))
        inspected = inspect_image(bgr, profile)
        work_w, work_h, matrix = work_size_for(image["width"], image["height"], int(profile.get("metric_size") or settings.work_long_side))
        work = cv2.resize(bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
        work_ref = repo.store_image(work, task["caller_id"])
        repo.update_image_quality(image["raw_image_id"], inspected["quality_status"])
        images.append({
            "raw_image_id": image["raw_image_id"],
            "image_index": image["image_index"],
            "sha256": image["sha256"],
            "quality_status": inspected["quality_status"],
            "metrics": inspected["metrics"],
            "defects": inspected["defects"],
            "retake_hint": inspected["retake_hint"],
            "retake_codes": inspected["retake_codes"],
            "work_image": {"ref": work_ref, "size": [work_w, work_h], "work_to_raw": matrix},
            "normalized_raw": {"ref": image["normalized_ref"], "size": [image["width"], image["height"]]},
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
            outputs.append({"raw_image_id": item["raw_image_id"], "candidates": [], "skipped": "RETAKE"})
            continue
        work = load_bgr(repo.asset_path(item["work_image"]["ref"], ".png"))
        raw_w, raw_h = item["normalized_raw"]["size"]
        found, notes = engines.detector.detect(work, (raw_w, raw_h), item["sha256"])
        fatal = next((note for note in notes if note.get("code") in _DETECTOR_FATAL), None)
        if fatal:
            return {
                "status": "FAILED",
                "reason": fatal["code"],
                "warnings": notes,
                "payload": {"images": [], "model": model},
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
        outputs.append({"raw_image_id": item["raw_image_id"], "image_index": item["image_index"], "sha256": item["sha256"], "candidates": candidates, "class_names": class_names})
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
    stage_started = time.perf_counter()
    for image_result in detected.get("images") or []:
        raw_image = images[image_result["raw_image_id"]]
        bgr = load_bgr(repo.asset_path(raw_image["normalized_ref"], ".png"))
        candidates = image_result.get("candidates") or []
        sha = image_result.get("sha256") or raw_image["sha256"]
        class_names = canonical_class_names(image_result.get("class_names") or _class_names(engines))

        def read_window(cand, enhance, _bgr=bgr, _sha=sha, _image=raw_image):
            started = time.perf_counter()
            window = search_window(cand["polygon_raw"], _image["width"], _image["height"], geometry)
            if window is None:
                return [], None, int((time.perf_counter() - started) * 1000)
            reads = engines.codes.read(_bgr, _sha, window, enhance=enhance)
            for read in reads:
                read["read_pass"] = "retry" if enhance else "first"
            return reads, window, int((time.perf_counter() - started) * 1000)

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
        observations.extend(image_codes)
        masks = occlusion_sets(decided)
        for cand in decided:
            cand["raw_image_id"] = raw_image["raw_image_id"]
            cand["image_index"] = raw_image["image_index"]
            cand["sha256"] = raw_image["sha256"]
            cand["quality_status"] = quality.get(raw_image["raw_image_id"], {}).get("quality_status")
            if cand["role_status"] not in {"CONFIRMED", "UNCONFIRMED_RETRY"}:
                pending.append(cand)
                continue
            t0 = time.perf_counter()
            refined = refine_boundary(bgr, cand["polygon_raw"], geometry)
            boundary_ms = int((time.perf_counter() - t0) * 1000)
            polygon = refined.get("polygon_raw") or cand["polygon_raw"]
            extra = masks.get(cand["candidate_id"]) or {"occluders": [], "ambiguous": []}
            if refined.get("geometry_reason") == "WINDOW_EMPTY":
                mask = None
                mask_ms = 0
                warped = {"crop_status": "UNAVAILABLE", "reason": "WINDOW_EMPTY"}
                warp_ms = 0
            else:
                t1 = time.perf_counter()
                mask = build_visible_mask(raw_image["width"], raw_image["height"], polygon, extra["occluders"], extra["ambiguous"])
                mask_ms = int((time.perf_counter() - t1) * 1000)
                t2 = time.perf_counter()
                warped = warp_safe_roi(bgr, polygon, mask, geometry)
                warp_ms = int((time.perf_counter() - t2) * 1000)
            timings = dict(cand.get("timings_ms") or {})
            timings.update({"boundary_refine_ms": boundary_ms, "mask_build_ms": mask_ms, "crop_warp_ms": warp_ms})
            label = {
                **cand,
                "polygon_raw": polygon,
                "geometry_source": refined.get("geometry_source") or "SAFE_RECT",
                "geometry_reason": refined.get("geometry_reason"),
                "edge_support": refined.get("edge_support"),
                "geometry_method": warped.get("geometry_method"),
                "crop_status": warped.get("crop_status"),
                "crop_reason": warped.get("reason"),
                "mapping_error_px": warped.get("mapping_error_px"),
                "visible_regions": mask_regions(mask) if mask is not None else [],
                "occluded_regions": [{"outer": region, "holes": []} for region in extra["occluders"]],
                "ambiguous_regions": [{"outer": region, "holes": []} for region in extra["ambiguous"]],
                "timings_ms": timings,
            }
            if warped.get("crop_status") == "READY":
                label["roi_ref"] = repo.store_image(warped["image"], task["caller_id"])
                label["safe_mask_ref"] = repo.store_image(warped["mask"], task["caller_id"])
                label["roi_size_px"] = warped["roi_size_px"]
                label["raw_to_roi"] = warped["raw_to_roi"]
                label["roi_to_raw"] = warped["roi_to_raw"]
            pending.append(label)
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
        "payload": {"labels": labels, "observations": observations, "unassigned": unassigned},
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
    decoded_first = {}
    for cand in working:
        reads, window, elapsed = read_window(cand, False)
        cid = cand["candidate_id"]
        windows[cid] = window
        read_ms[cid] = elapsed
        decoded_first[cid] = bool(reads)
        collected.extend(_stamp_pass(reads, "first"))
    first_obs = _decorate_codes(merge_codes(collected), working, cover_min, protocols, protocol_version, raw_image_id, image_index, sha256)
    retry_ms = {}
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
                "elapsed_ms": read_ms.get(cid, 0),
                **_attempt_view(first_obs, cid),
            },
            "retry": {
                "executed": cid in retry_ms,
                "decoded": bool(retry_decoded.get(cid)),
                "reason": retry_reason.get(cid),
                "elapsed_ms": retry_ms.get(cid, 0),
                **(_attempt_view(observations, cid) if cid in retry_ms else {}),
            },
        }
        cand["timings_ms"] = {"code_read_ms": read_ms.get(cid, 0), "code_retry_ms": retry_ms.get(cid, 0)}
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
}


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
        if item.get("crop_status") != "READY":
            reason = item.get("crop_reason") or item.get("geometry_reason") or "WINDOW_EMPTY"
            detail = _CROP_FAIL_TEXT.get(reason, reason)
            warnings.append(warning(
                reason,
                f"无法生成标签图：{detail}",
                raw_image_id=item.get("raw_image_id"),
                candidate_id=item.get("candidate_id"),
                label_id=item.get("label_id"),
            ))
        elif item.get("geometry_reason"):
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
    labels = [item for item in _labels(repo, task["task_id"]) if item.get("role") == "supplier" and item.get("crop_status") == "READY"]
    if not labels:
        return {"status": "SKIPPED", "reason": "NO_SUPPLIER_ROI", "warnings": [], "payload": {"documents": []}, "dispatches": []}
    documents = []
    dispatches = []
    warnings = []
    for label in labels:
        roi = load_bgr(repo.asset_path(label["roi_ref"], ".png"))

        def runner(label=label, roi=roi):
            blocks, notes = engines.ocr.read(roi, label["sha256"], label.get("roi_to_raw"))
            return {"blocks": blocks, "notes": notes}

        receipt = engines.ocr_sched.submit(_ocr_spec(task, repo, "OCR", "FIRST_READ", label, budget_ms, settings), runner)
        dispatches.append(receipt)
        value = receipt.get("value") or {}
        notes = value.get("notes") or []
        warnings.extend(notes)
        if receipt.get("reason"):
            warnings.append(warning(receipt["reason"], "OCR 首读未完成", raw_image_id=label["raw_image_id"], label_id=label["label_id"]))
        documents.append({
            "label_id": label["label_id"],
            "raw_image_id": label["raw_image_id"],
            "sha256": label["sha256"],
            "blocks": _kept_blocks(value.get("blocks") or [], label),
            "excluded_blocks": _excluded_blocks(value.get("blocks") or [], label),
            "ocr_signature": _ocr_signature(task, engines),
            "roi_version": label.get("roi_ref"),
        })
    queue_ms = sum(int(item.get("queue_ms") or 0) for item in dispatches)
    return {"status": "COMPLETED", "warnings": warnings, "reason": None, "queue_ms": queue_ms, "payload": {"documents": documents}, "dispatches": dispatches}


def stage_extract(task, repo, engines, settings, budget_ms: int) -> dict:
    if task["config"].get("qr_only"):
        return {"status": "SKIPPED", "reason": "QR_ONLY", "warnings": [], "payload": {"labels": []}}
    documents = {item["label_id"]: item for item in _payload(repo, task["task_id"], "OCR").get("documents") or []}
    labels = [item for item in _labels(repo, task["task_id"]) if item.get("role") == "supplier"]
    if not labels:
        return {"status": "SKIPPED", "reason": "NO_SUPPLIER_ROI", "warnings": [], "payload": {"labels": []}}
    snapshot = task["profile_snapshot"]
    layout_info = snapshot.get("layout")
    legacy = layout_info is None and "templates" in snapshot
    business = snapshot["business"]
    geometry_version = (snapshot.get("geometry_profile") or {}).get("version")
    mode = "off" if legacy else (layout_info or {}).get("mode") or "off"
    outputs = []
    for label in labels:
        doc = documents.get(label["label_id"]) or {"blocks": []}
        blocks = doc.get("blocks") or []
        bounds = polygon_bounds(label["polygon_raw"])
        occluded_ratio = _occluded_ratio(label)
        layout_result = _layout_for_label(
            label, blocks, doc, repo, engines, layout_info, legacy, mode, geometry_version, budget_ms
        )
        checks = build_checks(
            blocks,
            quality_status=label.get("quality_status"),
            crop_status=label.get("crop_status"),
            occluded_ratio=occluded_ratio,
            uie_requires_code=bool(business.get("uie_requires_code")),
            code_ready=_code_ready(repo, task["task_id"], label),
            layout_result=layout_result,
            thresholds=(layout_info or {}).get("thresholds"),
        )
        decision = decide_route(checks, mode=mode)
        decision["layout_release_id"] = (layout_info or {}).get("release_id")
        decision["timings_ms"] = dict(layout_result.get("timings_ms") or _blank_timings())
        candidates = _extract_for_route(decision, blocks, bounds, engines, budget_ms)
        for cand in candidates:
            cand["field_candidate_id"] = f"FC-{repo.next_counter(task['task_id'], 'field')}"
            cand["evidence_ids"] = [f"E-{repo.next_counter(task['task_id'], 'evidence'):04d}"]
            cand["label_id"] = label["label_id"]
        outputs.append({
            "label_id": label["label_id"],
            "raw_image_id": label["raw_image_id"],
            "route": decision,
            "candidates": candidates,
        })
    return {"status": "COMPLETED", "warnings": [], "reason": None, "payload": {"labels": outputs}}


def stage_parseq(task, repo, engines, settings, budget_ms: int) -> dict:
    if not task["profile_snapshot"]["server"].get("enable_parseq", True):
        return {"status": "SKIPPED", "reason": "PARSEQ_DISABLED", "warnings": [], "payload": {"reads": []}, "dispatches": []}
    extracted = _payload(repo, task["task_id"], "EXTRACT")
    labels = {item["label_id"]: item for item in _labels(repo, task["task_id"])}
    documents = {item["label_id"]: item for item in _payload(repo, task["task_id"], "OCR").get("documents") or []}
    grouped: dict[str, list[dict]] = {}
    for item in extracted.get("labels") or []:
        label = labels.get(item["label_id"])
        blocks = (documents.get(item["label_id"]) or {}).get("blocks") or []
        needed = batch_reread_needed(blocks, item.get("candidates") or [])
        for line in needed:
            line = dict(line)
            line["label_id"] = item["label_id"]
            line["raw_image_id"] = item["raw_image_id"]
            line["sha256"] = label.get("sha256") if label else None
            grouped.setdefault(item["raw_image_id"], []).append(line)
    if not grouped:
        return {"status": "SKIPPED", "reason": "NO_ELIGIBLE_LINES", "warnings": [], "payload": {"reads": []}, "dispatches": []}
    reads = []
    dispatches = []
    warnings = []
    for raw_image_id, lines in grouped.items():
        sha = lines[0].get("sha256")

        def runner(sha=sha, lines=lines):
            return engines.parseq.read_lines(sha, lines)

        receipt = engines.ocr_sched.submit(
            {
                "dispatch_key": f"{task['task_id']}:{_revision(repo, task['task_id'], 'PARSEQ')}:{raw_image_id}:BATCH_REREAD",
                "kind": "BATCH_REREAD",
                "task_id": task["task_id"],
                "raw_image_id": raw_image_id,
                "stage_id": "PARSEQ",
                "stage_revision": _revision(repo, task["task_id"], "PARSEQ"),
                "run_attempt": task.get("run_attempt") or 0,
                "device": "cpu",
                "remaining_ms": budget_ms,
                "manual": True,
            },
            runner,
        )
        dispatches.append(receipt)
        value, notes = receipt.get("value") or ([], [])
        warnings.extend(notes or [])
        if receipt.get("reason") and not value:
            warnings.append(warning(receipt["reason"], "批次重读未执行", raw_image_id=raw_image_id))
            continue
        for line in value or []:
            raw = line["text"]
            reads.append({
                "label_id": line["label_id"],
                "raw_image_id": raw_image_id,
                "line_id": line.get("line_id"),
                "text": raw,
                "engine_score": line.get("engine_score"),
                "polygon_raw": line.get("polygon_raw"),
                "source_block_ids": line.get("source_block_ids") or [],
                "key": "batch_no",
                "value_raw": raw,
                "value": normalize_value("batch_no", raw),
                "engine": "PARSeq",
                "role_basis": "PARSEQ_REREAD",
                "field_candidate_id": f"FC-{repo.next_counter(task['task_id'], 'field')}",
                "evidence_ids": [f"E-{repo.next_counter(task['task_id'], 'evidence'):04d}"],
                "block_ids": line.get("source_block_ids") or [],
            })
    return {"status": "COMPLETED", "warnings": warnings, "reason": None, "payload": {"reads": reads}, "dispatches": dispatches, "queue_ms": sum(int(item.get("queue_ms") or 0) for item in dispatches)}


def stage_field_vlm(task, repo, engines, settings, budget_ms: int) -> dict:
    server_on = task["profile_snapshot"]["server"].get("enable_vlm_fallback_server", True)
    request_on = bool(task["config"].get("enable_vlm_fallback"))
    extracted = {item["label_id"]: item for item in (_payload(repo, task["task_id"], "EXTRACT").get("labels") or [])}
    documents_ocr = {item["label_id"]: item for item in _payload(repo, task["task_id"], "OCR").get("documents") or []}
    parseq_reads = _payload(repo, task["task_id"], "PARSEQ").get("reads") or []
    labels = [item for item in _labels(repo, task["task_id"]) if item.get("role") == "supplier" and item.get("crop_status") == "READY"]
    if not labels:
        return {"status": "SKIPPED", "reason": "NO_SUPPLIER_ROI", "warnings": [], "payload": {"observations": []}, "dispatches": []}
    required = task["profile_snapshot"]["business"].get("required_supplier_fields") or ["material_name", "batch_no"]
    observations = []
    dispatches = []
    warnings = []
    by_image: dict[str, dict] = {}
    for label in sorted(labels, key=lambda item: item["label_id"]):
        candidates = list((extracted.get(label["label_id"]) or {}).get("candidates") or [])
        candidates.extend([item for item in parseq_reads if item["label_id"] == label["label_id"]])
        resolved = resolve_fields(candidates, required_keys=required, occluded_polygons=_region_outers(label.get("occluded_regions")))
        missing = [item["key"] for item in resolved if item["key"] in required and item["status"] != "RECOGNIZED"]
        if not missing:
            continue
        by_image.setdefault(label["raw_image_id"], label)
        by_image[label["raw_image_id"]] = label if label["label_id"] <= by_image[label["raw_image_id"]]["label_id"] else by_image[label["raw_image_id"]]
        observations.append({"label_id": label["label_id"], "missing": missing, "selected": False})
    if not by_image:
        return {"status": "SKIPPED", "reason": "VLM_NOT_NEEDED", "warnings": [], "payload": {"observations": []}, "dispatches": []}
    if not (server_on and request_on):
        warnings.append(warning("VLM_DISABLED", "字段 VLM 开关未启用"))
        return {"status": "SKIPPED", "reason": "VLM_DISABLED", "warnings": warnings, "payload": {"observations": observations}, "dispatches": []}
    for raw_image_id, label in by_image.items():
        missing = next(item["missing"] for item in observations if item["label_id"] == label["label_id"])
        visible_text = any((block.get("text") or "").strip() for block in (documents_ocr.get(label["label_id"]) or {}).get("blocks") or [])
        if not visible_text and not label.get("roi_ref"):
            warnings.append(warning("VLM_NO_VISIBLE_CLUE", "当前标签没有可见原文或安全区域，未调用字段补读", raw_image_id=raw_image_id, label_id=label["label_id"]))
            continue
        for item in observations:
            if item["label_id"] == label["label_id"]:
                item["selected"] = True

        def runner(label=label, missing=missing):
            doc = documents_ocr.get(label["label_id"]) or {}
            roi = load_bgr(repo.asset_path(label["roi_ref"], ".png")) if label.get("roi_ref") else None
            image_b64 = ""
            width = height = 0
            if roi is not None and roi.size:
                height, width = roi.shape[:2]
                ok, encoded = cv2.imencode(".jpg", roi, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if ok:
                    image_b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
            return engines.vlm.complete({
                "sha256": label["sha256"],
                "requested_fields": missing,
                "label_id": label["label_id"],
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
                    }
                    for block in (doc.get("blocks") or [])
                ],
                "candidates": [
                    {"key": item.get("key"), "value_raw": item.get("value_raw"), "role_basis": item.get("role_basis")}
                    for item in (extracted.get(label["label_id"]) or {}).get("candidates") or []
                ],
                "max_inference_ms": min(settings.vlm_hard_limit_ms, budget_ms),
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
                "remaining_ms": budget_ms,
                "max_inference_ms": min(settings.vlm_hard_limit_ms, budget_ms),
            },
            runner,
        )
        dispatches.append(receipt)
        fields, notes = receipt.get("value") or ([], [])
        warnings.extend(notes or [])
        if receipt.get("reason"):
            warnings.append(warning(receipt["reason"], "字段补证未完成", raw_image_id=raw_image_id, label_id=label["label_id"]))
        for field in fields or []:
            if not field.get("value_raw") or not field.get("polygon_roi"):
                continue
            raw_value = field["value_raw"]
            observations.append({
                "label_id": label["label_id"],
                "key": field["key"],
                "value_raw": raw_value,
                "value": normalize_value(field["key"], raw_value),
                "engine": "Qwen2.5-VL",
                "engine_score": None,
                "role_basis": field.get("role_basis") or "VLM",
                "polygon_raw": apply_polygon(label["roi_to_raw"], field["polygon_roi"]) if field.get("polygon_roi") else None,
                "evidence_quote": field.get("evidence_quote"),
                "evidence_ids": [f"E-{repo.next_counter(task['task_id'], 'evidence'):04d}"],
                "field_candidate_id": f"FC-{repo.next_counter(task['task_id'], 'field')}",
            })
    return {"status": "COMPLETED", "warnings": warnings, "reason": None, "payload": {"observations": observations}, "dispatches": dispatches, "queue_ms": sum(int(item.get("queue_ms") or 0) for item in dispatches)}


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


def stage_verify(task, repo, engines, settings, budget_ms: int) -> dict:
    labels = _labels(repo, task["task_id"])
    extracted = {item["label_id"]: item for item in _payload(repo, task["task_id"], "EXTRACT").get("labels") or []}
    parseq_reads = _payload(repo, task["task_id"], "PARSEQ").get("reads") or []
    vlm_obs = [item for item in _payload(repo, task["task_id"], "FIELD_VLM").get("observations") or [] if item.get("value")]
    required = task["profile_snapshot"]["business"].get("required_supplier_fields") or ["material_name", "batch_no"]
    resolved_by_label = {}
    evidence = []
    for label in labels:
        if label.get("role") != "supplier":
            continue
        candidates = list((extracted.get(label["label_id"]) or {}).get("candidates") or [])
        candidates.extend([item for item in parseq_reads if item.get("label_id") == label["label_id"]])
        candidates.extend([item for item in vlm_obs if item.get("label_id") == label["label_id"]])
        resolved = resolve_fields(candidates, required_keys=list(dict.fromkeys([*FIELD_KEYS, *required])), occluded_polygons=_region_outers(label.get("occluded_regions")))
        for field in resolved:
            for cand in field.get("candidates") or []:
                if cand.get("evidence_ids"):
                    evidence.append(_evidence_from_candidate(task["task_id"], label, cand, field["status"]))
        resolved_by_label[label["label_id"]] = resolved
    codes = []
    for stage_id in ("STK_CODES", "PPR_CODES"):
        for result in _payload(repo, task["task_id"], stage_id).get("results") or []:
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
    binding = bind_packages(labels, codes, task["profile_snapshot"]["business"])
    for member in binding.get("members") or []:
        match = next((code for code in codes if code.get("label_id") == member["label_id"] and (code.get("payload_raw") or code.get("payload")) == member.get("code_payload")), None)
        if match:
            member["evidence_id"] = match.get("evidence_id")
    result = verify(
        task.get("order_snapshot"),
        resolved_by_label,
        binding,
        task["profile_snapshot"]["business"],
        identification_only=not task["config"].get("order_requested"),
    )
    return {
        "status": "COMPLETED",
        "warnings": [],
        "reason": result.get("verification_status"),
        "payload": {
            "resolved": resolved_by_label,
            "binding": result["package_binding"],
            "verification": result,
            "evidence": evidence,
            "codes": codes,
        },
    }


def stage_finalize(task, repo, engines, settings, budget_ms: int) -> dict:
    from mie.application.project import project_response

    modes = task.get("meta") or {}
    response = project_response(task, repo, run_mode=task.get("run_mode") or modes.get("run_mode") or "manual")
    revision = 1
    previous = repo.latest_result(task["task_id"])
    if previous:
        revision = previous["revision"] + 1
    trace_ref = repo.write_json(task["task_id"], f"trace-{revision}.json", {"task_id": task["task_id"], "revision": revision})
    repo.save_result(task["task_id"], revision, response, trace_ref)
    repo.insert_outbox(new_id(), f"{task['task_id']}:{revision}:archive", task["task_id"], {"revision": revision})
    if response.get("verification_status") in {"REVIEW", "MISMATCH"}:
        repo.insert_review_case(new_id(), task["task_id"], revision, "order")
    repo.set_task_status(task["task_id"], "DONE", verification_status=response.get("verification_status"))
    return {"status": "COMPLETED", "warnings": [], "reason": None, "payload": {"revision": revision, "response": response}}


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
    return {"layout_queue": 0, "layout_preprocess": 0, "layout_inference": 0, "uie": 0}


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
    if label.get("crop_status") == "READY" and label.get("roi_ref"):
        roi = load_bgr(repo.asset_path(label["roi_ref"], ".png"))
    limit = min(int(layout_info.get("max_ms") or budget_ms), budget_ms)
    return engines.layout.predict(
        roi,
        blocks,
        raw_to_roi=label.get("raw_to_roi"),
        ocr_signature=doc.get("ocr_signature") or "",
        geometry_version=geometry_version,
        release=layout_info,
        budget_ms=limit,
    )


def _extract_for_route(decision: dict, blocks: list[dict], bounds, engines, budget_ms: int) -> list[dict]:
    timings = decision.setdefault("timings_ms", _blank_timings())
    if decision.get("requested_channel") != "UIE":
        decision["executed_channel"] = "RULE"
        decision["base_channel"] = "RULE"
        return extract_fields(blocks, engine="rule-kie", label_bounds=bounds)
    started = time.perf_counter()
    try:
        content, char_map = serialize_ocr(blocks)
        results = engines.uie.extract(content, PROMPTS, timeout_s=max(0.2, budget_ms / 1000))
        timings["uie"] = int((time.perf_counter() - started) * 1000)
        decision["executed_channel"] = "UIE"
        decision["base_channel"] = "UIE"
        return candidates_from_uie(content, char_map, results, blocks)
    except Exception:
        timings["uie"] = int((time.perf_counter() - started) * 1000)
        decision["executed_channel"] = "RULE"
        decision["base_channel"] = "RULE"
        decision["reason_codes"] = [*(decision.get("reason_codes") or []), "UIE_ENGINE_UNAVAILABLE"]
        return extract_fields(blocks, engine="rule-kie", label_bounds=bounds)


def _kept_blocks(blocks: list[dict], label: dict) -> list[dict]:
    kept = [block for block, _reason in _classify_blocks(blocks, label) if _reason is None]
    kept.sort(key=lambda item: (item.get("line_id", 0), item.get("column_id", 0), item.get("block_id", "")))
    return kept


def _excluded_blocks(blocks: list[dict], label: dict) -> list[dict]:
    excluded = []
    for block, reason in _classify_blocks(blocks, label):
        if reason:
            item = dict(block)
            item["exclude_reason"] = reason
            excluded.append(item)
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


def _code_ready(repo, task_id: str, label: dict) -> bool:
    observations = _payload(repo, task_id, "CROP").get("observations") or []
    return any(
        code.get("owner_label_id") == label.get("label_id")
        and code.get("protocol_status") == "VALID"
        and code.get("payload")
        for code in observations
    )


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
        acceptance = "ACCEPTED" if status == "RECOGNIZED" else "CONFLICT" if status == "CONFLICT" else "REJECTED"
    reason = None if acceptance == "ACCEPTED" else cand.get("reason") or cand.get("role_basis")
    return {
        "evidence_id": (cand.get("evidence_ids") or [None])[0],
        "task_id": task_id,
        "raw_image_id": label["raw_image_id"],
        "label_id": label["label_id"],
        "source": cand.get("engine"),
        "source_ids": cand.get("block_ids") or [],
        "polygon_raw": cand.get("polygon_raw"),
        "value_raw": cand.get("value_raw"),
        "role_basis": cand.get("role_basis"),
        "acceptance": acceptance,
        "reason": reason,
    }


def _public_dispatch(item: dict) -> dict:
    return {key: value for key, value in item.items() if key != "value"}
