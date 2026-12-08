from __future__ import annotations

from mie.application.project import present_response
from mie.persistence.result_queue import ResultQueue


def snapshot_valid_for_stage(snapshot: dict, stage: dict | None, task: dict) -> bool:
    if not snapshot or not stage:
        return False
    if int(snapshot.get("finalize_stage_revision") or 0) != int(stage.get("stage_revision") or 0):
        return False
    if stage.get("status") == "COMPLETED":
        return True
    if stage.get("status") != "RUNNING":
        return False
    token = stage.get("claim_token")
    if token and snapshot.get("claim_token") != token:
        return False
    active = task.get("active_run")
    run_id = snapshot.get("run_id")
    if active and run_id and run_id != active:
        return False
    return True


def effective_published_snapshot(task: dict, repo, queue: ResultQueue) -> dict | None:
    final = repo.latest_stage(task["task_id"], "FINALIZE")
    if not final:
        return None
    snapshot = queue.read_task(task["task_id"])
    if snapshot and snapshot_valid_for_stage(snapshot, final, task):
        return snapshot
    return None


def resolve_final_response(task: dict, repo, queue: ResultQueue) -> dict | None:
    """查询层统一入口：已发布快照优先，再读 SQLite；提交与移除队列之间的竞态再查一次库。"""
    snapshot = effective_published_snapshot(task, repo, queue)
    if snapshot:
        body = present_response(dict(snapshot["response"]))
        body["task_status"] = "DONE"
        return body
    final = repo.latest_stage(task["task_id"], "FINALIZE")
    saved = repo.latest_result(task["task_id"])
    if final and final.get("status") == "COMPLETED" and saved:
        body = present_response(saved["response"])
        body["task_status"] = "DONE"
        return body
    if saved and final and final.get("status") == "COMPLETED":
        body = present_response(saved["response"])
        body["task_status"] = "DONE"
        return body
    return None


def finalize_published_for_views(task: dict, repo, queue: ResultQueue) -> bool:
    return resolve_final_response(task, repo, queue) is not None


def revision_pending_commit(task: dict, repo, queue: ResultQueue, base_revision: int) -> bool:
    snapshot = effective_published_snapshot(task, repo, queue)
    if not snapshot:
        return False
    return int(snapshot.get("result_revision") or 0) == int(base_revision)