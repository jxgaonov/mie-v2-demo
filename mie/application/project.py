from __future__ import annotations

import json
import time
from pathlib import Path

from mie.domain.common import FIELD_KEYS, STAGE_CATALOG
from mie.imaging.geometry import polygon_bounds, reading_quad


WARNING_TEXT = {
    "BATCH_EVIDENCE_CONFLICT": "供应商批次读数冲突",
    "FIELD_CONFLICT": "字段读数冲突",
    "RETAKE": "需要重拍",
    "CODE_UNREADABLE": "标签码未读出",
    "LABEL_ROLE_UNCERTAIN": "标签角色未确认",
    "ORDER_SNAPSHOT_UNAVAILABLE": "订单快照不可用",
}


def _recognition_payload(repo, task_id: str) -> tuple[dict, str]:
    finalized = _payload(repo, task_id, "FINALIZE")
    if finalized.get("resolved") is not None:
        return finalized, "finalize"
    legacy = _payload(repo, task_id, "VERIFY")
    return legacy, "verify"


def project_response(task: dict, repo, *, run_mode: str, finalize_payload: dict | None = None) -> dict:
    images = repo.list_images(task["task_id"])
    quality = {item["raw_image_id"]: item for item in _payload(repo, task["task_id"], "QUALITY").get("images") or []}
    labels = _payload(repo, task["task_id"], "CROP").get("labels") or []
    if finalize_payload is not None and finalize_payload.get("resolved") is not None:
        recognized = finalize_payload
        recognition_source = "finalize"
    else:
        recognized, recognition_source = _recognition_payload(repo, task["task_id"])
    resolved = recognized.get("resolved") or {}
    label_trust = recognized.get("label_trust") or {}
    codes = recognized.get("codes") or []
    verification = recognized.get("verification") or {}
    verification_status = verification.get("verification_status")
    order_verification = slim_order(verification.get("order_verification"))
    if recognition_source == "finalize" and verification_status is None:
        verification_status = "REVIEW"
    documents = {item["label_id"]: item for item in (_payload(repo, task["task_id"], "OCR").get("documents") or [])}
    image_size = {item["raw_image_id"]: (item.get("width"), item.get("height")) for item in images}
    supplier_labels = []
    if not task["config"].get("qr_only"):
        for label in labels:
            if label.get("role") != "supplier":
                continue
            fields = {item["key"]: item for item in resolved.get(label["label_id"]) or []}
            blocks = {block.get("block_id"): block for block in (documents.get(label["label_id"]) or {}).get("blocks") or [] if block.get("block_id")}
            width, height = image_size.get(label["raw_image_id"]) or (None, None)
            trust = label_trust.get(label["label_id"])
            info, missing = _supplier_fields(fields, blocks, width, height, recognition_trust=trust)
            row = {
                "raw_image_id": label["raw_image_id"],
                "label_id": label["label_id"],
                "label_info": info,
                "missing_fields": missing,
            }
            if trust == "cold_start":
                row["recognition_trust"] = trust
                row["human_review_required"] = True
            supplier_labels.append(row)
    tpx = []
    for image in images:
        for source in ("stk", "ppr"):
            group_labels = [item for item in labels if item["raw_image_id"] == image["raw_image_id"] and item.get("role") == source and item.get("role_status") == "CONFIRMED"]
            if not group_labels:
                continue
            ids = [item["label_id"] for item in group_labels]
            accepted = [code for code in codes if code.get("label_id") in ids and code.get("accepted")]
            row = {
                "raw_image_id": image["raw_image_id"],
                "source": source,
                "qr_codes": [code.get("payload_raw") or code["payload"] for code in accepted],
                "label_count": len(ids),
                "label_ids": ids,
            }
            warnings = [code.get("warning") for code in accepted if code.get("warning")]
            if warnings:
                row["warnings"] = warnings
            tpx.append(row)
    projected_images = []
    for image in images:
        qual = quality.get(image["raw_image_id"]) or {}
        owned = [item for item in labels if item["raw_image_id"] == image["raw_image_id"]]
        confirmed = [item for item in owned if item.get("role_status") == "CONFIRMED"]
        crops = [
            item for item in owned
            if item.get("role_status") in {"CONFIRMED", "UNCONFIRMED_RETRY"} and item.get("crop_status") == "READY" and _roi_size(item)
        ]
        if not crops:
            projected_images.append(
                _image_row(
                    image,
                    qual,
                    confirmed,
                    resolved,
                    task,
                    image.get("width"),
                    image.get("height"),
                    _sheet_label_type(confirmed),
                    label_trust=label_trust,
                )
            )
            continue
        for label in crops:
            width, height = _roi_size(label)
            projected_images.append(
                _image_row(
                    image,
                    qual,
                    [label],
                    resolved,
                    task,
                    width,
                    height,
                    label.get("role"),
                    label.get("label_id"),
                    label_trust=label_trust,
                )
            )
    timing_mode = "run_all_wall_clock" if run_mode == "all" else "manual_stage_sum"
    return {
        "task_id": task["task_id"],
        "task_status": "DONE",
        "verification_status": verification_status,
        "order_verification": order_verification,
        "images": projected_images,
        "supplier_label": supplier_labels,
        "tpx_label": tpx,
        "process_info": {
            "total_time_ms": None,
            "timing_mode": timing_mode,
            "stages": stage_timings(repo, task["task_id"]),
        },
    }


def channel_detail(label: dict, route: dict, vlm_stage: dict | None, observations: list, evidence: list) -> dict:
    label_id = label["label_id"]
    plan = next((item for item in observations or [] if item.get("label_id") == label_id and "trigger" in item), None)
    if plan and plan.get("outcome"):
        vlm_status = plan["outcome"]
        vlm_trigger = plan.get("trigger")
    elif not vlm_stage or vlm_stage.get("status") in {None, "BLOCKED", "READY", "STALE"}:
        vlm_status = "无执行记录"
        vlm_trigger = (route or {}).get("vlm_reason")
    else:
        vlm_status = vlm_stage.get("reason") or vlm_stage.get("status") or "无执行记录"
        vlm_trigger = (route or {}).get("vlm_reason")
    resolved = []
    for item in evidence or []:
        if item.get("label_id") != label_id or item.get("acceptance") != "ACCEPTED":
            continue
        origin = item.get("vlm_origin") or item.get("source") == "Qwen2.5-VL" or item.get("role_basis") == "VLM"
        key = item.get("key")
        if origin and key and key not in resolved:
            resolved.append(key)
    entry = (route or {}).get("entry")
    vlm_fields = list((route or {}).get("vlm_fields") or [])
    return {
        "raw_image_id": label.get("raw_image_id"),
        "label_id": label_id,
        "entry": entry,
        "path": _label_path(entry, vlm_fields, resolved, vlm_status),
        "base_channel": (route or {}).get("base_channel") or entry or "SKIPPED",
        "requested_channel": (route or {}).get("requested_channel") or entry or "SKIPPED",
        "executed_channel": (route or {}).get("executed_channel") or entry or "SKIPPED",
        "gates": (route or {}).get("gates") or [],
        "vlm_fields": vlm_fields,
        "vlm_trigger": vlm_trigger,
        "field_vlm_status": vlm_status,
        "dispatch_state": (plan or {}).get("dispatch_state"),
        "queue_ms": (plan or {}).get("queue_ms"),
        "inference_ms": (plan or {}).get("inference_ms"),
        "returned_fields": (plan or {}).get("returned_fields") or [],
        "resolved_by_vlm": resolved,
        "field_sources": (route or {}).get("field_sources") or [],
        "uie_scores": (route or {}).get("uie_scores") or [],
        "field_trace": (route or {}).get("field_trace") or [],
        "field_diagnostics": (plan or {}).get("field_diagnostics") or [],
        "vlm_counts": (plan or {}).get("vlm_counts") or {},
    }


def kie_channel_of(paths: list[str], *, qr_only: bool = False) -> str:
    if qr_only:
        return "SKIPPED"
    kinds = {item for item in paths if item and item != "SKIPPED"}
    if not kinds:
        return "SKIPPED"
    if kinds <= {"UIE", "UIE+VLM"}:
        return "UIE+VLM" if "UIE+VLM" in kinds else "UIE"
    if kinds == {"VLM"}:
        return "VLM"
    return "MIXED"


def _label_path(entry: str | None, vlm_fields: list, resolved_by_vlm: list, vlm_status: str) -> str:
    supplemented = bool(vlm_fields) or bool(resolved_by_vlm) or vlm_status not in {None, "VLM_NOT_NEEDED", "无执行记录"}
    if entry == "VLM":
        return "VLM"
    if entry == "UIE":
        return "UIE+VLM" if supplemented else "UIE"
    if resolved_by_vlm:
        return "VLM"
    return "SKIPPED"


def _supplier_fields(
    fields: dict,
    blocks: dict,
    width,
    height,
    *,
    recognition_trust: str | None = None,
) -> tuple[list[dict], list[str]]:
    info = []
    missing = []
    for key in FIELD_KEYS:
        field = fields.get(key) or {}
        status = field.get("status")
        reason = field.get("reason")
        if status in {"RECOGNIZED", "PROVISIONAL"} and field.get("value") is not None:
            item = {
                "key": key,
                "value": field.get("value"),
                "confidence": field.get("confidence"),
                "source": field.get("source") or "",
                "text_regions": text_regions_of(field, blocks, width, height),
            }
            if status == "PROVISIONAL" or field.get("requires_human_review"):
                item["field_status"] = "PROVISIONAL"
                item["human_review_required"] = True
                review_code = field.get("reason")
                item["warning"] = review_code if review_code and review_code != "NEEDS_HUMAN_REVIEW" else "NEEDS_HUMAN_REVIEW"
            elif recognition_trust == "cold_start":
                item["field_status"] = "RECOGNIZED"
                item["human_review_required"] = True
            if field.get("evidence_ids"):
                item["evidence_ids"] = field["evidence_ids"]
            if field.get("value_raw"):
                item["value_raw"] = field["value_raw"]
            adopted = next(
                (cand for cand in (field.get("candidates") or []) if cand.get("acceptance") == "ACCEPTED"),
                None,
            )
            if adopted and adopted.get("layout_pairing_reason"):
                item["layout_pairing_reason"] = adopted["layout_pairing_reason"]
            if adopted and adopted.get("layout_pairing_trace"):
                item["layout_pairing_trace"] = adopted["layout_pairing_trace"]
            derived = _derivation(field)
            if derived:
                item["derivation"] = derived
            info.append(item)
            continue
        if reason and reason != "NOT_FOUND":
            warning = "批次读数冲突，需人工核对" if status == "CONFLICT" and key == "batch_no" else reason
            info.append({"key": key, "value": None, "warning": warning})
            continue
        missing.append(key)
    return info, missing


def _derivation(field: dict) -> dict | None:
    for cand in field.get("candidates") or []:
        if cand.get("derivation"):
            return cand["derivation"]
    return None


def text_regions_of(field: dict, blocks: dict, width, height) -> list:
    """只取最终采纳证据上的文字框，并排到原图像素。没有可靠位置时返回空数组。"""
    accepted = [item for item in field.get("candidates") or [] if item.get("acceptance") == "ACCEPTED"]
    accepted.sort(key=_region_order)
    regions = []
    for cand in accepted:
        polygons = _evidence_polygons(cand, blocks)
        for polygon in polygons:
            quad = reading_quad(polygon)
            if quad and _quad_on_image(quad, width, height):
                regions.append(quad)
    return regions


def _evidence_polygons(cand: dict, blocks: dict) -> list:
    ordered_ids: list[str] = []
    if cand.get("value_block_ids"):
        ordered_ids.extend(block_id for block_id in cand["value_block_ids"] if isinstance(block_id, str))
    elif cand.get("block_ids"):
        ordered_ids.extend(block_id for block_id in cand["block_ids"] if isinstance(block_id, str))
    else:
        for item in cand.get("spans") or []:
            block_id = item.get("block_id")
            if isinstance(block_id, str) and block_id:
                ordered_ids.append(block_id)
    polygons = []
    for block_id in dict.fromkeys(ordered_ids):
        block = blocks.get(block_id)
        if not block:
            continue
        if block.get("polygon_raw"):
            polygons.append(block["polygon_raw"])
    if polygons:
        return polygons
    if cand.get("polygon_raw"):
        return [cand["polygon_raw"]]
    return []


def _region_order(cand: dict) -> tuple:
    polygon = cand.get("polygon_raw") or []
    if polygon:
        try:
            left, top, _, _ = polygon_bounds(polygon)
            return (cand.get("line_id") or top, left)
        except (TypeError, ValueError, IndexError):
            pass
    return (cand.get("line_id") or 0, 0)


def _quad_on_image(quad: list, width, height) -> bool:
    if not width or not height:
        return True
    center_x = sum(point[0] for point in quad) / 4
    center_y = sum(point[1] for point in quad) / 4
    return -2 <= center_x <= float(width) + 2 and -2 <= center_y <= float(height) + 2


def slim_order(order: dict | None) -> dict | None:
    if not order:
        return order
    material = _slim_check(order.get("material"))
    batch = _slim_check(order.get("batch"))
    shared = None
    if material and batch and material.get("reason") and material.get("reason") == batch.get("reason"):
        shared = material["reason"]
        material = {key: value for key, value in material.items() if key != "reason"}
        batch = {key: value for key, value in batch.items() if key != "reason"}
    body = {}
    for key in ("order_id", "order_line_id", "snapshot_version"):
        if order.get(key) not in {None, ""}:
            body[key] = order[key]
    if shared:
        body["reason"] = shared
    body["material"] = material
    body["batch"] = batch
    return body


def _slim_check(item: dict | None) -> dict | None:
    if not item:
        return item
    body = {"status": item.get("status")}
    for key in ("expected", "observed", "reason"):
        value = item.get(key)
        if value is None or value == "" or value == []:
            continue
        body[key] = value
    if item.get("evidence_ids"):
        body["evidence_ids"] = item["evidence_ids"]
    return body


def stage_timings(repo, task_id: str, *, reached_only: bool = False) -> list[dict]:
    rows = {item["stage_id"]: item for item in repo.list_stages(task_id)}
    timings = []
    reached = {"COMPLETED", "SKIPPED", "FAILED"}
    for spec in STAGE_CATALOG:
        row = rows.get(spec["stage_id"]) or {}
        status = row.get("status") or "UNKNOWN"
        if reached_only and status not in reached:
            continue
        measured = status in {"COMPLETED", "FAILED"} and row.get("execution_ms") is not None
        if not measured:
            timings.append({
                "stage_id": spec["stage_id"],
                "name": spec["name"],
                "status": status,
                "elapsed_ms": None,
                "queue_ms": None,
                "execution_ms": None,
            })
            continue
        elapsed = int(row.get("execution_ms") or 0)
        queue = int(row.get("queue_ms") or 0)
        timings.append({
            "stage_id": spec["stage_id"],
            "name": spec["name"],
            "status": status,
            "elapsed_ms": elapsed,
            "queue_ms": queue,
            "execution_ms": max(0, elapsed - queue),
        })
    return timings


def build_published_response(
    repo,
    task: dict,
    *,
    run_mode: str,
    publish_perf: float,
    finalize_timing: dict | None = None,
    finalize_payload: dict | None = None,
) -> dict:
    """在发布时刻密封最终响应与耗时，不写 SQLite。"""
    response = project_response(task, repo, run_mode=run_mode, finalize_payload=finalize_payload)
    info = dict(response.get("process_info") or {})
    stages = stage_timings(repo, task["task_id"])
    finalize = finalize_timing or repo.latest_stage(task["task_id"], "FINALIZE")
    if finalize and finalize.get("execution_ms") is not None:
        for item in stages:
            if item.get("stage_id") == "FINALIZE":
                elapsed = int(finalize.get("execution_ms") or 0)
                item["status"] = "COMPLETED"
                item["elapsed_ms"] = elapsed
                item["queue_ms"] = int(finalize.get("queue_ms") or 0)
                item["execution_ms"] = max(0, elapsed - int(finalize.get("queue_ms") or 0))
    info["stages"] = stages
    meta = task.get("meta") or {}
    if task.get("active_run") and meta.get("run_started_perf") is not None:
        info["total_time_ms"] = max(0, int((publish_perf - float(meta["run_started_perf"])) * 1000))
        info["timing_mode"] = "run_all_wall_clock"
    else:
        measured = [item["elapsed_ms"] for item in stages if isinstance(item.get("elapsed_ms"), int)]
        info["total_time_ms"] = sum(measured) if measured else None
        info["timing_mode"] = "manual_stage_sum"
    for key in ("kie_channel", "label_detect_time_ms", "ocr_time_ms", "kie_time_ms", "channel_details"):
        info.pop(key, None)
    response = dict(response)
    response["task_status"] = "DONE"
    response["process_info"] = info
    return response


def seal_published_timing(repo, task_id: str) -> None:
    """兼容旧路径：同步写库时使用 build_published_response。"""
    task = repo.get_task(task_id)
    result = repo.latest_result(task_id)
    if not task or not result:
        return
    response = build_published_response(task, repo, run_mode=task.get("run_mode") or "manual", publish_perf=time.perf_counter())
    if task.get("active_run") and (task.get("meta") or {}).get("run_started_perf") is not None:
        repo.update_meta(task_id, lambda item: item.update({"run_wall_ms": response["process_info"]["total_time_ms"]}))
    repo.save_result(task_id, result["revision"], response, result.get("trace_manifest_ref"))
    stage = repo.latest_stage(task_id, "FINALIZE")
    ref = (stage or {}).get("output_ref")
    if not ref:
        return
    body = repo.read_json(ref) or {}
    payload = dict(body.get("payload") or {})
    payload["response"] = response
    body["payload"] = payload
    Path(ref).write_text(json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8")


def present_response(body: dict | None) -> dict | None:
    """历史结果缺字段时只在读取层补齐，不把缺测耗时写成 0。"""
    if not isinstance(body, dict) or not body.get("process_info"):
        return body
    shown = dict(body)
    info = dict(body["process_info"])
    if "stages" not in info:
        info["stages"] = [
            {
                "stage_id": item["stage_id"],
                "name": item["name"],
                "status": "UNKNOWN",
                "elapsed_ms": None,
                "queue_ms": None,
                "execution_ms": None,
            }
            for item in STAGE_CATALOG
        ]
    shown["process_info"] = info
    labels = []
    for label in body.get("supplier_label") or []:
        item = dict(label)
        item["label_info"] = [
            {**field, "text_regions": field.get("text_regions") or []}
            for field in label.get("label_info") or []
        ]
        labels.append(item)
    shown["supplier_label"] = labels
    return shown


def progressive_response(task: dict, repo) -> dict:
    """分步过程沿用最终结果的结构。做完的环节补上自己的耗时，并只改这一步负责的业务字段。"""
    body = project_response(task, repo, run_mode=task.get("run_mode") or "manual")
    body["task_status"] = task.get("status")
    info = dict(body["process_info"])
    info["stages"] = stage_timings(repo, task["task_id"], reached_only=True)
    info["total_time_ms"] = None
    body["process_info"] = info
    finalize = repo.latest_stage(task["task_id"], "FINALIZE")
    legacy_verify = repo.latest_stage(task["task_id"], "VERIFY")
    legacy_done = legacy_verify and legacy_verify.get("status") == "COMPLETED"
    if (finalize and finalize.get("status") == "COMPLETED") or legacy_done:
        return body
    body["verification_status"] = None
    body["order_verification"] = None
    body["supplier_label"] = []
    held = "PROCESSING" if task.get("status") == "PROCESSING" else "PENDING"
    images = []
    for item in body["images"]:
        if item.get("processing_status") == "RETAKE":
            images.append(item)
            continue
        row = dict(item)
        row["processing_status"] = held
        row.pop("warnings", None)
        images.append(row)
    body["images"] = images
    return body


def _roi_size(label: dict) -> tuple[int, int] | None:
    size = label.get("roi_size_px")
    if not isinstance(size, (list, tuple)) or len(size) < 2:
        return None
    width, height = size[0], size[1]
    if not isinstance(width, int) or not isinstance(height, int) or width < 1 or height < 1:
        return None
    return width, height


def _sheet_label_type(labels: list[dict]) -> str | None:
    roles = {item.get("role") for item in labels}
    if "supplier" in roles and roles & {"stk", "ppr"}:
        return "mixed"
    if "supplier" in roles:
        return "supplier"
    if roles & {"stk", "ppr"}:
        return "tpx"
    return None


def _image_row(image, quality, labels, resolved, task, width, height, label_type, label_id=None, *, label_trust=None) -> dict:
    processing, text = _image_status(image, quality, labels, resolved, task, label_trust=label_trust)
    row = {
        "image_index": image["image_index"],
        "raw_image_id": image["raw_image_id"],
    }
    if label_id:
        row["label_id"] = label_id
    row["label-type"] = label_type
    row["processing_status"] = processing
    row["width"] = width
    row["height"] = height
    if text:
        row["warnings"] = text
    return row


def _image_status(image, quality, labels, resolved, task, *, label_trust: dict | None = None) -> tuple[str, str]:
    if quality.get("quality_status") == "RETAKE":
        return "RETAKE", quality.get("retake_hint") or "需要重拍"
    required = task["profile_snapshot"]["business"].get("required_supplier_fields") or []
    texts = []
    partial = False
    cold_review = False
    for label in labels:
        if label.get("role") != "supplier":
            continue
        if (label_trust or {}).get(label["label_id"]) == "cold_start":
            cold_review = True
            texts.append("冷启动识别须人工复核")
        for field in resolved.get(label["label_id"]) or []:
            if field["key"] in required and field.get("status") == "PROVISIONAL":
                cold_review = True
                partial = True
            elif field["key"] in required and field.get("status") != "RECOGNIZED":
                partial = True
                if field.get("reason") == "BATCH_EVIDENCE_CONFLICT":
                    texts.append(WARNING_TEXT["BATCH_EVIDENCE_CONFLICT"])
                elif field.get("reason"):
                    texts.append(str(field["reason"]))
    if any(label.get("role_status") == "UNCERTAIN" for label in labels):
        return "REVIEW", "；".join(texts) or "标签角色未确认"
    if cold_review:
        return "REVIEW", "；".join(dict.fromkeys(texts)) or "冷启动识别须人工复核"
    if partial:
        return "PARTIAL", "；".join(dict.fromkeys(texts))
    return "COMPLETE", ""


def _payload(repo, task_id: str, stage_id: str) -> dict:
    stage = repo.latest_stage(task_id, stage_id)
    if not stage or not stage.get("output_ref"):
        return {}
    body = repo.read_json(stage["output_ref"]) or {}
    return body.get("payload") or {}


def current_task_view(task: dict, repo, queue=None) -> dict:
    if queue is not None:
        from mie.application.published_result import resolve_final_response

        resolved = resolve_final_response(task, repo, queue)
        if resolved is not None:
            return resolved
    final = repo.latest_stage(task["task_id"], "FINALIZE")
    if final and final["status"] == "COMPLETED":
        saved = repo.latest_result(task["task_id"])
        if saved:
            body = present_response(saved["response"])
            body["task_status"] = task["status"]
            return body
    return progressive_response(task, repo)
