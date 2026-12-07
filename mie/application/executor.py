from __future__ import annotations

import threading
import time

from mie.application.project import current_task_view, seal_published_timing
from mie.application.stages import run_stage
from mie.domain.common import RUN_ORDER, STAGE_PREREQUISITES, SUCCESS_STAGE, ApiError, elapsed_ms, new_id, warning


def execute_stage(
    repo,
    engines,
    settings,
    task_id: str,
    stage_id: str,
    caller_id: str,
    *,
    expected_revision: int | None = None,
    rerun: bool = False,
    run_token: str | None = None,
    budget_ms: int | None = None,
) -> dict:
    if stage_id not in STAGE_PREREQUISITES or stage_id == "RECEIVE":
        raise ApiError(400, "INVALID_REQUEST", "不能单独重新执行收图", task_id=task_id)
    task = repo.get_task(task_id, caller_id)
    if task is None:
        raise ApiError(404, "NOT_FOUND", "任务不存在", task_id=task_id)
    if task.get("active_run") and task["active_run"] != run_token:
        raise ApiError(409, "RUN_ALL_ACTIVE", "全流程正在执行，手动入口已锁定", task_id=task_id)
    stage = repo.latest_stage(task_id, stage_id)
    if stage is None:
        raise ApiError(404, "NOT_FOUND", "节点不存在", task_id=task_id)
    if expected_revision is not None and int(expected_revision) != int(stage["stage_revision"]):
        raise ApiError(
            409,
            "STAGE_REVISION_CONFLICT",
            "节点修订已变化",
            details={"stage_id": stage_id, "stage_revision": stage["stage_revision"]},
            task_id=task_id,
        )
    if stage["status"] == "FAILED" and not rerun:
        rerun = True
    if rerun and stage["status"] in {"COMPLETED", "SKIPPED", "FAILED", "STALE"}:
        from mie.domain.common import DOWNSTREAM

        repo.stale_downstream(task_id, DOWNSTREAM[stage_id])
        stage = repo.bump_stage(task_id, stage_id)
        repo.set_task_status(task_id, "PROCESSING", verification_status=None)
    if stage["status"] == "RUNNING":
        return {"started": False, "stage": repo.latest_stage(task_id, stage_id)}
    if stage["status"] in {"COMPLETED", "SKIPPED"} and not rerun:
        return {"started": False, "stage": stage}
    missing = _missing(repo, task_id, stage_id)
    if missing:
        raise ApiError(
            409,
            "STAGE_DEPENDENCY_MISSING",
            "前置节点尚未完成",
            details={"stage_id": stage_id, "missing": missing},
            task_id=task_id,
        )
    if stage["status"] == "BLOCKED":
        repo.set_stage_status(task_id, stage_id, stage["stage_revision"], "READY")
    token = new_id()
    claimed = repo.claim_stage(task_id, stage_id, stage["stage_revision"], token, task.get("run_attempt") or 0)
    if not claimed:
        return {"started": False, "stage": repo.latest_stage(task_id, stage_id)}
    if task["status"] in {"READY", "DONE"}:
        repo.set_task_status(task_id, "PROCESSING")
    budget = budget_ms or settings.demo_stage_budget_ms

    def work() -> None:
        fresh = repo.get_task(task_id, caller_id)
        try:
            result = run_stage(stage_id, fresh, repo, engines, settings, budget)
            persisted = time.perf_counter()
            repo.finish_stage(task_id, stage_id, stage["stage_revision"], token, result)
            if result.get("output_ref"):
                repo.annotate_stage_timing(result["output_ref"], {"persist_status_ms": elapsed_ms(persisted)})
            refresh_ready(repo, task_id)
            if stage_id == "FINALIZE" and result.get("status") == "COMPLETED":
                seal_published_timing(repo, task_id)
        except Exception as exc:
            repo.finish_stage(
                task_id,
                stage_id,
                stage["stage_revision"],
                token,
                {
                    "status": "FAILED",
                    "warnings": [warning("STAGE_FAILED", str(exc), retryable=True)],
                    "reason": "STAGE_FAILED",
                    "queue_ms": 0,
                    "execution_ms": 0,
                    "event_id": new_id(),
                    "run_attempt": fresh.get("run_attempt") or 0,
                    "output_ref": None,
                    "dispatches": [],
                },
            )

    if settings.inline_runner:
        work()
        return {"started": True, "stage": repo.latest_stage(task_id, stage_id)}
    threading.Thread(target=work, daemon=True).start()
    return {"started": True, "stage": repo.latest_stage(task_id, stage_id)}


def run_all(repo, engines, settings, task_id: str, caller_id: str) -> dict:
    task = repo.get_task(task_id, caller_id)
    if task is None:
        raise ApiError(404, "NOT_FOUND", "任务不存在", task_id=task_id)
    if task.get("active_run"):
        return {"started": False, "run_id": task["active_run"], "done": False}
    refresh_ready(repo, task_id)
    if _pipeline_settled(repo, task_id):
        return {"started": False, "run_id": None, "done": True}
    run_id = new_id()
    run_deadline = time.perf_counter() + settings.demo_run_budget_ms / 1000
    repo.update_meta(
        task_id,
        lambda meta: meta.update({"run_started_epoch": time.time(), "run_started_perf": time.perf_counter(), "run_mode": "all"}),
    )
    repo.set_task_status(task_id, "PROCESSING", active_run=run_id, run_mode="all")

    def loop() -> None:
        try:
            idle_rounds = 0
            while idle_rounds < 3:
                refresh_ready(repo, task_id)
                progressed = False
                for stage_id in RUN_ORDER:
                    if stage_id == "RECEIVE":
                        continue
                    current = repo.latest_stage(task_id, stage_id)
                    if current["status"] in {"COMPLETED", "SKIPPED"}:
                        continue
                    if current["status"] == "RUNNING":
                        _wait_stage(repo, task_id, stage_id, settings.demo_stage_budget_ms / 1000 + 2)
                        progressed = True
                        break
                    if current["status"] in {"READY", "STALE"}:
                        try:
                            execute_stage(
                                repo,
                                engines,
                                settings,
                                task_id,
                                stage_id,
                                caller_id,
                                run_token=run_id,
                                budget_ms=_remaining_budget(run_deadline, stage_id),
                            )
                        except ApiError:
                            continue
                        _wait_stage(repo, task_id, stage_id, settings.demo_stage_budget_ms / 1000 + 2)
                        progressed = True
                        break
                if progressed:
                    idle_rounds = 0
                else:
                    idle_rounds += 1
                    if not settings.inline_runner:
                        time.sleep(0.05)
        finally:
            repo.set_task_status(task_id, repo.get_task(task_id).get("status") or "PROCESSING", active_run=None)

    if settings.inline_runner:
        loop()
    else:
        threading.Thread(target=loop, daemon=True).start()
    task = repo.get_task(task_id, caller_id)
    final = repo.latest_stage(task_id, "FINALIZE")
    done = bool(final and final["status"] == "COMPLETED")
    return {"started": not done, "run_id": run_id, "done": done}


def refresh_ready(repo, task_id: str) -> None:
    stages = {item["stage_id"]: item for item in repo.list_stages(task_id)}
    for stage_id, prerequisites in STAGE_PREREQUISITES.items():
        current = stages.get(stage_id)
        if current is None or current["status"] != "BLOCKED":
            continue
        if all(stages[item]["status"] in SUCCESS_STAGE for item in prerequisites):
            repo.set_stage_status(task_id, stage_id, current["stage_revision"], "READY")


def process_outbox(repo, limit: int = 10) -> int:
    rows = repo.claim_outbox(limit)
    done = 0
    for row in rows:
        try:
            repo.complete_outbox(row["event_id"])
            done += 1
        except Exception as exc:
            repo.fail_outbox(row["event_id"], str(exc))
    return done


def _missing(repo, task_id: str, stage_id: str) -> list[str]:
    missing = []
    for prerequisite in STAGE_PREREQUISITES[stage_id]:
        current = repo.latest_stage(task_id, prerequisite)
        if current is None or current["status"] not in SUCCESS_STAGE:
            missing.append(prerequisite)
    return missing


def _pipeline_settled(repo, task_id: str) -> bool:
    stages = repo.list_stages(task_id)
    if not stages:
        return False
    return all(item["status"] in {"COMPLETED", "SKIPPED"} for item in stages)


def _remaining_budget(deadline: float, stage_id: str) -> int:
    """一键执行共用一个截止点。VERIFY 和 FINALIZE 使用剩余时间，前面的节点为其留出余量。"""
    remaining = int((deadline - time.perf_counter()) * 1000)
    if stage_id not in {"VERIFY", "FINALIZE"}:
        remaining -= 800
    return max(0, remaining)


def _wait_stage(repo, task_id: str, stage_id: str, timeout: float) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        current = repo.latest_stage(task_id, stage_id)
        if current and current["status"] not in {"RUNNING", "READY"}:
            return
        time.sleep(0.02)


