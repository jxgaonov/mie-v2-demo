from __future__ import annotations

import time

from mie.domain.common import FIELD_KEYS

# 计入总耗时的环节（RECEIVE 恒为 0，不计）
TOTAL_STAGES = (
    "QUALITY",
    "DETECT",
    "CROP",
    "OCR",
    "EXTRACT",
    "PARSEQ",
    "FIELD_VLM",
    "STK_CODES",
    "PPR_CODES",
    "VERIFY",
    "FINALIZE",
)


WARNING_TEXT = {
    "BATCH_EVIDENCE_CONFLICT": "供应商批次读数冲突",
    "FIELD_CONFLICT": "字段读数冲突",
    "RETAKE": "需要重拍",
    "CODE_UNREADABLE": "标签码未读出",
    "LABEL_ROLE_UNCERTAIN": "标签角色未确认",
    "ORDER_SNAPSHOT_UNAVAILABLE": "订单快照不可用",
}


def project_response(task: dict, repo, *, run_mode: str) -> dict:
    images = repo.list_images(task["task_id"])
    quality = {item["raw_image_id"]: item for item in _payload(repo, task["task_id"], "QUALITY").get("images") or []}
    labels = _payload(repo, task["task_id"], "CROP").get("labels") or []
    verified = _payload(repo, task["task_id"], "VERIFY")
    resolved = verified.get("resolved") or {}
    verification = verified.get("verification") or {}
    codes = verified.get("codes") or []
    extracted = {item["label_id"]: item for item in (_payload(repo, task["task_id"], "EXTRACT").get("labels") or [])}
    vlm = repo.latest_stage(task["task_id"], "FIELD_VLM")
    supplier_labels = []
    if not task["config"].get("qr_only"):
        for label in labels:
            if label.get("role") != "supplier":
                continue
            fields = {item["key"]: item for item in resolved.get(label["label_id"]) or []}
            info = []
            for key in FIELD_KEYS:
                field = fields.get(key) or {}
                warning = ""
                if field.get("status") == "CONFLICT" and key == "batch_no":
                    warning = "批次读数冲突，需人工核对"
                elif field.get("status") not in {None, "RECOGNIZED", "SKIPPED"} and field.get("reason"):
                    warning = field["reason"]
                value = field.get("value") if field.get("status") == "RECOGNIZED" else None
                info.append({
                    "key": key,
                    "value": value,
                    "confidence": field.get("confidence") if value is not None else None,
                    "source": field.get("source") if value is not None else "",
                    "warning": warning,
                    "evidence_ids": field.get("evidence_ids") or [],
                    "decisions": [
                        {
                            "value_raw": cand.get("value_raw"),
                            "acceptance": cand.get("acceptance"),
                            "reason": cand.get("reason"),
                        }
                        for cand in field.get("candidates") or []
                        if cand.get("acceptance")
                    ],
                })
            observations = []
            for cand in (extracted.get(label["label_id"]) or {}).get("candidates") or []:
                if str(cand.get("role_basis") or "").startswith("OBSERVATION"):
                    observations.append({
                        "key": cand.get("key"),
                        "text": cand.get("value_raw"),
                        "role_basis": cand.get("role_basis"),
                    })
            supplier_labels.append({
                "raw_image_id": label["raw_image_id"],
                "label_id": label["label_id"],
                "label_info": info,
                "observations": observations,
            })
    tpx = []
    for image in images:
        for source in ("stk", "ppr"):
            group_labels = [item for item in labels if item["raw_image_id"] == image["raw_image_id"] and item.get("role") == source and item.get("role_status") == "CONFIRMED"]
            if not group_labels:
                continue
            ids = [item["label_id"] for item in group_labels]
            accepted = [code for code in codes if code.get("label_id") in ids and code.get("accepted")]
            tpx.append({
                "raw_image_id": image["raw_image_id"],
                "source": source,
                "qr_codes": [code.get("payload_raw") or code["payload"] for code in accepted],
                "label_count": len(ids),
                "warning": None,
                "label_ids": ids,
                "evidence_ids": [code["evidence_id"] for code in accepted if code.get("evidence_id")],
            })
    projected_images = []
    for image in images:
        qual = quality.get(image["raw_image_id"]) or {}
        image_labels = [item for item in labels if item["raw_image_id"] == image["raw_image_id"] and item.get("role_status") == "CONFIRMED"]
        roles = {item.get("role") for item in image_labels}
        if "supplier" in roles and roles & {"stk", "ppr"}:
            label_type = "mixed"
        elif "supplier" in roles:
            label_type = "supplier"
        elif roles & {"stk", "ppr"}:
            label_type = "tpx"
        else:
            label_type = None
        processing, text = _image_status(image, qual, image_labels, resolved, task)
        projected_images.append({
            "image_index": image["image_index"],
            "raw_image_id": image["raw_image_id"],
            "label-type": label_type,
            "processing_status": processing,
            "warnings": text,
        })
    channels = []
    used = set()
    for label in labels:
        if label.get("role") != "supplier":
            continue
        route = (extracted.get(label["label_id"]) or {}).get("route") or {}
        base = route.get("executed_channel") or route.get("base_channel") or "SKIPPED"
        used.add(base)
        vlm_called = any(
            item.get("label_id") == label["label_id"] and item.get("state") == "DONE"
            for item in (vlm or {}).get("dispatches") or []
        )
        if vlm_called:
            used.add("VLM")
        channels.append({
            "label_id": label["label_id"],
            "base_channel": base,
            "requested_channel": route.get("requested_channel") or base,
            "executed_channel": base,
            "field_vlm_status": "DONE" if vlm_called else "SKIPPED",
            "resolved_by_vlm": [],
        })
    if task["config"].get("qr_only"):
        kie = "SKIPPED"
    elif "VLM" in used and ("UIE" in used or "RULE" in used):
        kie = "MIXED"
    elif used == {"UIE"}:
        kie = "UIE"
    elif used == {"RULE"}:
        kie = "RULE"
    elif not used:
        kie = "SKIPPED"
    else:
        kie = "MIXED"
    detect_ms = _ms(repo, task["task_id"], "DETECT")
    ocr_ms = _ms(repo, task["task_id"], "OCR")
    kie_ms = _ms(repo, task["task_id"], "EXTRACT")
    if run_mode == "all":
        meta = task.get("meta") or {}
        wall = int(meta.get("run_wall_ms") or 0)
        if wall:
            total, timing_mode = wall, "run_all_wall_clock"
        else:
            # 墙钟只在 run_all 收尾时落库；FINALIZE 投影那一刻还没写，用「运行中已过时间」顶上，
            # 且只在本次运行仍在进行时才算，避免中途中断的任务算出几小时的假值。
            started = meta.get("run_started_epoch")
            elapsed = int((time.time() - float(started)) * 1000) if started and task.get("active_run") else 0
            if elapsed > 0:
                total, timing_mode = elapsed, "run_all_wall_clock"
            else:
                total, timing_mode = stage_sum_ms(repo, task["task_id"]), "manual_stage_sum"
    else:
        total, timing_mode = stage_sum_ms(repo, task["task_id"]), "manual_stage_sum"
    return {
        "task_id": task["task_id"],
        "task_status": "DONE",
        "verification_status": verification.get("verification_status"),
        "order_verification": verification.get("order_verification"),
        "images": projected_images,
        "supplier_label": supplier_labels,
        "tpx_label": tpx,
        "process_info": {
            "kie_channel": kie,
            "label_detect_time_ms": detect_ms,
            "ocr_time_ms": ocr_ms,
            "kie_time_ms": kie_ms,
            "total_time_ms": total,
            "timing_mode": timing_mode,
            "channel_details": channels,
        },
        "raw_image_id": images[0]["raw_image_id"] if len(images) == 1 else None,
    }


def live_response(task: dict, repo) -> dict:
    images = repo.list_images(task["task_id"])
    processing = "PROCESSING" if task["status"] == "PROCESSING" else "PENDING"
    return {
        "task_id": task["task_id"],
        "task_status": task["status"],
        "verification_status": None,
        "order_verification": None,
        "images": [
            {
                "image_index": image["image_index"],
                "raw_image_id": image["raw_image_id"],
                "label-type": None,
                "processing_status": "RETAKE" if image.get("quality_status") == "RETAKE" else processing,
                "warnings": "需要重拍" if image.get("quality_status") == "RETAKE" else "",
            }
            for image in images
        ],
        "supplier_label": [],
        "tpx_label": [],
        "process_info": None,
        "raw_image_id": images[0]["raw_image_id"] if len(images) == 1 else None,
    }


def _image_status(image, quality, labels, resolved, task) -> tuple[str, str]:
    if quality.get("quality_status") == "RETAKE":
        return "RETAKE", quality.get("retake_hint") or "需要重拍"
    required = task["profile_snapshot"]["business"].get("required_supplier_fields") or []
    texts = []
    partial = False
    for label in labels:
        if label.get("role") != "supplier":
            continue
        for field in resolved.get(label["label_id"]) or []:
            if field["key"] in required and field.get("status") != "RECOGNIZED":
                partial = True
                if field.get("reason") == "BATCH_EVIDENCE_CONFLICT":
                    texts.append(WARNING_TEXT["BATCH_EVIDENCE_CONFLICT"])
                elif field.get("reason"):
                    texts.append(str(field["reason"]))
    if any(label.get("role_status") == "UNCERTAIN" for label in labels):
        return "REVIEW", "；".join(texts) or "标签角色未确认"
    if partial:
        return "PARTIAL", "；".join(dict.fromkeys(texts))
    return "COMPLETE", ""


def _payload(repo, task_id: str, stage_id: str) -> dict:
    stage = repo.latest_stage(task_id, stage_id)
    if not stage or not stage.get("output_ref"):
        return {}
    body = repo.read_json(stage["output_ref"]) or {}
    return body.get("payload") or {}


def stage_sum_ms(repo, task_id: str) -> int:
    return sum(_ms(repo, task_id, stage_id) for stage_id in TOTAL_STAGES)


def _ms(repo, task_id: str, stage_id: str) -> int:
    stage = repo.latest_stage(task_id, stage_id)
    if not stage or stage.get("execution_ms") is None:
        return 0
    return int(stage["execution_ms"] or 0)
