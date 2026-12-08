from __future__ import annotations

import time

from mie.application.project import build_published_response
from mie.domain.common import new_id, utc_now
from mie.persistence.result_queue import ResultQueue


def next_result_revision(repo, queue: ResultQueue, task_id: str) -> int:
    saved = repo.latest_result(task_id)
    committed = int(saved["revision"]) if saved else 0
    pending = queue.max_pending_revision(task_id) or 0
    return max(committed, pending) + 1


def publish_finalize_result(
    *,
    task: dict,
    repo,
    queue: ResultQueue,
    stage_revision: int,
    claim_token: str,
    run_id: str | None,
    stage_result: dict,
    publish_perf: float | None = None,
) -> dict:
    """组装密封响应、写追踪文件并入队；不入 SQLite。"""
    task_id = task["task_id"]
    revision = next_result_revision(repo, queue, task_id)
    run_mode = task.get("run_mode") or (task.get("meta") or {}).get("run_mode") or "manual"
    perf = publish_perf or time.perf_counter()
    timing = {
        "execution_ms": stage_result.get("execution_ms"),
        "queue_ms": stage_result.get("queue_ms"),
    }
    finalize_payload = dict((stage_result.get("payload") or {}))
    response = build_published_response(
        repo,
        task,
        run_mode=run_mode,
        publish_perf=perf,
        finalize_timing=timing,
        finalize_payload=finalize_payload,
    )
    if task.get("active_run") and (task.get("meta") or {}).get("run_started_perf") is not None:
        repo.update_meta(
            task_id,
            lambda meta: meta.update({"run_wall_ms": response["process_info"]["total_time_ms"]}),
        )
    trace_ref = repo.write_json(task_id, f"trace-{revision}.json", {"task_id": task_id, "revision": revision})
    output_ref = stage_result.get("output_ref")
    if output_ref:
        body = repo.read_json(output_ref) or {}
        payload = dict(body.get("payload") or {})
        payload["revision"] = revision
        payload["response"] = response
        body["payload"] = payload
        from pathlib import Path
        import json

        Path(output_ref).write_text(json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8")
    verification = response.get("verification_status")
    envelope = {
        "task_id": task_id,
        "caller_id": task["caller_id"],
        "run_attempt": task.get("run_attempt") or 0,
        "finalize_stage_revision": stage_revision,
        "claim_token": claim_token,
        "run_id": run_id,
        "result_revision": revision,
        "event_id": stage_result.get("event_id") or new_id(),
        "response": response,
        "trace_ref": trace_ref,
        "output_ref": output_ref,
        "verification_status": verification,
        "queue_ms": stage_result.get("queue_ms"),
        "execution_ms": stage_result.get("execution_ms"),
        "warnings_json": stage_result.get("warnings") or [],
        "reason": stage_result.get("reason"),
        "dispatches": stage_result.get("dispatches") or [],
        "outbox_event_id": new_id(),
        "outbox_dedupe_key": f"{task_id}:{revision}:archive",
        "review_case_id": new_id() if verification in {"REVIEW", "MISMATCH"} else None,
        "published_at": utc_now(),
    }
    queue.publish(envelope)
    return envelope