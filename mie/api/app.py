from __future__ import annotations

import json
import re
import threading
from pathlib import Path

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from mie.application import business_profile, frozen_profile
from mie.application.executor import current_task_view, execute_stage, process_outbox, run_all
from mie.application.published_result import effective_published_snapshot, finalize_published_for_views, revision_pending_commit
from mie.application.result_consumer import ResultConsumer
from mie.persistence.result_queue import ResultQueue
from mie.config import Settings
from mie.domain.common import STAGE_CATALOG, STAGE_IDS, STAGE_PREREQUISITES, ApiError, digest_of, new_id, utc_now
from mie.imaging.decode import decode_image
from mie.persistence import Database, Repository


STATIC = Path(__file__).resolve().parent.parent / "static"


class OrderExpected(BaseModel):
    material_code: str
    batch_mode: str = "COMPARE"
    batch_number_type: str = "SUPPLIER_LOT"
    allowed_batch_nos: list[str] = Field(default_factory=list)


class OrderContext(BaseModel):
    order_id: str
    order_line_id: str
    snapshot_version: str | None = None
    expected: OrderExpected | None = None


class TaskConfigIn(BaseModel):
    business_type: str
    enable_vlm_fallback: bool = False
    qr_only: bool = False
    vlm_acceptance: str | None = None
    field_diagnostic: bool = False


class TaskCreate(BaseModel):
    task_id: str | None = None
    image_base64: list[str] = Field(min_length=1)
    order_context: OrderContext | None = None
    config: TaskConfigIn


class StageExecute(BaseModel):
    expected_revision: int | None = None
    rerun: bool = False


class ReviewIn(BaseModel):
    review_id: str | None = None
    idempotency_key: str | None = None
    based_on_result_revision: int
    raw_image_id: str | None = None
    label_id: str | None = None
    key: str | None = None
    outcome: str
    corrected_value: str | None = None
    evidence_ref: str | None = None


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    settings.ensure_dirs()
    from mie.semantics import reload as reload_semantics

    reload_semantics(settings.field_semantics)
    db = Database(settings.db_path)
    db.migrate()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        from mie.adapters import warmup_ocr_http

        warmup_ocr_http(settings)
        consumer = app.state.result_consumer
        consumer.start()
        consumer.drain_once()
        yield
        consumer.stop()

    app = FastAPI(title="MIE 2.0 Demo", default_response_class=_UTF8JSON, lifespan=lifespan)
    app.state.settings = settings
    app.state.db = db
    app.state.result_queue = ResultQueue(settings.data_dir)
    from mie.adapters import EngineBundle

    app.state.engines = EngineBundle(settings)
    app.state.engines.bind_repo(_repo(app))
    app.state.result_consumer = ResultConsumer(_repo(app), app.state.result_queue)
    app.state.locks = {}
    if STATIC.exists():
        app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.exception_handler(ApiError)
    async def on_api_error(_, exc: ApiError):
        return JSONResponse(status_code=exc.status, content=exc.body(), headers=exc.headers)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/v1/health")
    def health():
        engines = app.state.engines
        return {
            "status": "ok",
            "detector": engines.detector.backend,
            "detector_error": (getattr(engines.detector, "fault", None) or {}).get("message"),
            "ocr": engines.ocr.backend,
            "ocr_base_url": settings.ocr_base_url,
            "vlm": bool(settings.vlm_base_url),
            "vlm_ready": _vlm_ready(app.state.settings),
            "vlm_base_url": settings.vlm_base_url,
            "vlm_model": settings.vlm_model,
            "gpu_max_running": settings.gpu_max_running,
            "enable_vlm_crop": settings.enable_vlm_crop,
            "enable_parseq": settings.enable_parseq,
            "parseq": engines.parseq.backend,
            "parseq_base_url": settings.parseq_base_url,
            "stages": STAGE_CATALOG,
            "field_semantics": _semantics_status(),
        }

    @app.post("/v1/admin/field-semantics/reload")
    def reload_field_semantics():
        from mie.semantics import SemanticsError, reload

        try:
            loaded = reload(app.state.settings.field_semantics)
        except SemanticsError as exc:
            raise ApiError(400, "FIELD_SEMANTICS_INVALID", str(exc)) from exc
        return loaded

    @app.post("/v1/tasks")
    async def create_task(request: Request):
        raw = await request.body()
        if len(raw) > settings.max_request_bytes:
            raise ApiError(413, "IMAGE_LIMIT_EXCEEDED", "请求体超过上限")
        try:
            payload = TaskCreate.model_validate_json(raw)
        except Exception as exc:
            raise ApiError(400, "INVALID_REQUEST", "请求不符合收图契约", details={"reason": str(exc)}) from exc
        caller = _caller(request, settings)
        return _accept(app, caller, payload)

    @app.get("/v1/tasks/{task_id}")
    def get_task(task_id: str, request: Request):
        repo = _repo(app)
        task = repo.get_task(task_id, _caller(request, settings))
        if task is None:
            raise ApiError(404, "NOT_FOUND", "任务不存在", task_id=task_id)
        return current_task_view(task, repo, app.state.result_queue)

    @app.get("/v1/tasks/{task_id}/stages")
    def get_stages(task_id: str, request: Request):
        repo = _repo(app)
        task = repo.get_task(task_id, _caller(request, settings))
        if task is None:
            raise ApiError(404, "NOT_FOUND", "任务不存在", task_id=task_id)
        published = finalize_published_for_views(task, repo, app.state.result_queue)
        snapshot = effective_published_snapshot(task, repo, app.state.result_queue)
        stages = []
        for stage_id in STAGE_IDS:
            row = repo.latest_stage(task_id, stage_id)
            if row is None:
                continue
            body = repo.read_json(row.get("output_ref")) if row.get("output_ref") else None
            status = row["status"]
            if stage_id == "FINALIZE" and published and snapshot and int(snapshot.get("finalize_stage_revision") or 0) == int(row["stage_revision"]):
                status = "COMPLETED"
                if body and isinstance(body.get("payload"), dict) and snapshot.get("response"):
                    body = dict(body)
                    body["payload"] = dict(body["payload"])
                    body["payload"]["response"] = snapshot["response"]
            stage_item = {
                "stage_id": stage_id,
                "status": status,
                "stage_revision": row["stage_revision"],
                "prerequisites": STAGE_PREREQUISITES[stage_id],
                "queue_ms": row.get("queue_ms"),
                "execution_ms": row.get("execution_ms"),
                "inputs": row.get("input_refs"),
                "outputs": (body or {}).get("payload"),
                "warnings": row.get("warnings") or [],
                "reason": row.get("reason"),
                "dispatches": row.get("dispatches") or [],
            }
            if stage_id == "OCR":
                payload = (body or {}).get("payload") or {}
                timings = payload.get("timings_ms")
                if timings:
                    stage_item["timings_ms"] = timings
            stages.append(stage_item)
        task_status = task["status"]
        if published:
            task_status = "DONE"
        active_run = None if published else task.get("active_run")
        return {
            "task_id": task_id,
            "task_status": task_status,
            "active_run": active_run,
            "catalog": STAGE_CATALOG,
            "stages": stages,
        }

    @app.get("/v1/tasks/{task_id}/trace")
    def get_trace(task_id: str, request: Request):
        repo = _repo(app)
        caller = _caller(request, settings)
        task = repo.get_task(task_id, caller)
        if task is None:
            raise ApiError(404, "NOT_FOUND", "任务不存在", task_id=task_id)
        stages = []
        for stage_id in STAGE_IDS:
            row = repo.latest_stage(task_id, stage_id)
            body = repo.read_json(row.get("output_ref")) if row and row.get("output_ref") else None
            stages.append({"stage": row, "body": body})
        result = repo.latest_result(task_id)
        recognition = None
        for item in stages:
            sid = (item.get("stage") or {}).get("stage_id")
            if sid == "FINALIZE":
                recognition = (item["body"] or {}).get("payload")
        if not recognition or not recognition.get("evidence"):
            for item in stages:
                if item["stage"] and item["stage"]["stage_id"] == "VERIFY":
                    recognition = (item["body"] or {}).get("payload")
                    break
        ocr_trace = None
        for item in stages:
            row = item.get("stage")
            if row and row.get("stage_id") == "OCR":
                payload = ((item.get("body") or {}).get("payload")) or {}
                ocr_trace = {
                    "timings_ms": payload.get("timings_ms"),
                    "dispatches": row.get("dispatches") or [],
                }
                break
        return {
            "task": {key: task[key] for key in ("task_id", "status", "business_type", "config", "order_snapshot", "run_mode", "run_attempt")},
            "stages": stages,
            "events": repo.list_events(task_id),
            "dispatches": repo.list_dispatches(task_id),
            "ocr": ocr_trace,
            "evidence": (recognition or {}).get("evidence") or [],
            "reviews": repo.list_reviews(task_id),
            "result_revision": None if result is None else result["revision"],
        }

    @app.post("/v1/tasks/{task_id}/stages/{stage_id}/execute")
    def execute(task_id: str, stage_id: str, body: StageExecute, request: Request):
        repo = _repo(app)
        result = execute_stage(
            repo,
            app.state.engines,
            settings,
            task_id,
            stage_id,
            _caller(request, settings),
            expected_revision=body.expected_revision,
            rerun=body.rerun,
            budget_ms=settings.demo_stage_budget_ms,
            result_queue=app.state.result_queue,
            result_consumer=app.state.result_consumer,
        )
        stage = result["stage"]
        return JSONResponse(
            status_code=202,
            content={
                "task_id": task_id,
                "stage_id": stage_id,
                "status": stage["status"],
                "stage_revision": stage["stage_revision"],
                "started": result["started"],
            },
        )

    @app.post("/v1/tasks/{task_id}/run-all")
    def run_all_route(task_id: str, request: Request):
        repo = _repo(app)
        caller = _caller(request, settings)
        outcome = run_all(
            repo,
            app.state.engines,
            settings,
            task_id,
            caller,
            result_queue=app.state.result_queue,
            result_consumer=app.state.result_consumer,
        )
        task = repo.get_task(task_id, caller)
        if outcome["done"]:
            return JSONResponse(status_code=200, content=current_task_view(task, repo, app.state.result_queue))
        return JSONResponse(status_code=202, content={"task_id": task_id, "run_id": outcome["run_id"], "started": outcome["started"]})

    @app.post("/v1/tasks/{task_id}/reviews")
    def create_review(task_id: str, body: ReviewIn, request: Request):
        repo = _repo(app)
        caller = _caller(request, settings)
        task = repo.get_task(task_id, caller)
        if task is None:
            raise ApiError(404, "NOT_FOUND", "任务不存在", task_id=task_id)
        if body.outcome not in {"CONFIRMED", "UNRESOLVED", "REJECTED"}:
            raise ApiError(400, "INVALID_REQUEST", "复核结论不在允许范围内", task_id=task_id)
        if revision_pending_commit(task, repo, app.state.result_queue, body.based_on_result_revision):
            raise ApiError(503, "RESULT_PERSIST_PENDING", "结果已发布，后台落库尚未完成，请稍后重试", task_id=task_id)
        idem = body.idempotency_key or body.review_id or new_id()
        target = ":".join([body.raw_image_id or "", body.label_id or "", body.key or "order"])
        status, existing = repo.add_review_event({
            "event_id": new_id(),
            "task_id": task_id,
            "idempotency_key": idem,
            "base_revision": body.based_on_result_revision,
            "target_key": target,
            "reviewer_id": caller,
            "outcome": body.outcome,
            "corrected_value": body.corrected_value,
            "evidence_ref": body.evidence_ref,
            "raw_image_id": body.raw_image_id,
            "label_id": body.label_id,
            "field_key": body.key,
        })
        if status == "conflict":
            raise ApiError(409, "REVISION_CONFLICT", "复核基于的结果修订已变化", details=existing or {}, task_id=task_id)
        code = 200 if status == "replay" else 201
        return JSONResponse(status_code=code, content={"task_id": task_id, "idempotency_key": idem, "status": status})

    @app.get("/v1/assets/{asset_id}")
    def asset(asset_id: str, request: Request):
        if not re.fullmatch(r"[0-9a-f]{64}", asset_id):
            raise ApiError(404, "NOT_FOUND", "资产不存在")
        repo = _repo(app)
        caller = _caller(request, settings)
        if not repo.grant_ok(asset_id, caller):
            raise ApiError(404, "NOT_FOUND", "资产不存在")
        path = repo.find_asset_file(asset_id)
        if path is None:
            raise ApiError(404, "NOT_FOUND", "资产不存在")
        media = "image/png" if path.suffix == ".png" else "application/octet-stream"
        return Response(content=path.read_bytes(), media_type=media)

    return app


class _UTF8JSON(JSONResponse):
    def render(self, content) -> bytes:
        return json.dumps(content, ensure_ascii=False).encode("utf-8")


def _repo(app: FastAPI) -> Repository:
    settings: Settings = app.state.settings
    return Repository(app.state.db, settings.assets_dir, settings.data_dir / "tasks")


def _caller(request: Request, settings: Settings) -> str:
    return request.headers.get(settings.caller_header) or settings.default_caller


def _accept(app: FastAPI, caller: str, payload: TaskCreate):
    settings: Settings = app.state.settings
    if payload.config.business_type not in {"receiving_verification", "material_preparation_verification"}:
        raise ApiError(400, "INVALID_REQUEST", "business_type 无法识别")
    if payload.config.vlm_acceptance not in {None, "legacy", "strict"}:
        raise ApiError(400, "INVALID_REQUEST", "vlm_acceptance 只能是 legacy 或 strict")
    if len(payload.image_base64) > settings.max_images:
        raise ApiError(413, "IMAGE_LIMIT_EXCEEDED", "图片张数超过上限", details={"max_images": settings.max_images})
    encoded_size = sum(len(item) for item in payload.image_base64)
    if encoded_size > settings.max_request_bytes:
        raise ApiError(413, "IMAGE_LIMIT_EXCEEDED", "图片编码体积超过上限")
    decoded = []
    for index, item in enumerate(payload.image_base64):
        from mie.imaging.decode import strict_b64decode

        raw = strict_b64decode(item)
        decoded.append(decode_image(raw, max_bytes=settings.max_image_bytes, max_pixels=settings.max_pixels, image_index=index))
    profile = frozen_profile(payload.config.business_type, settings)
    snapshot = None
    if payload.order_context is not None:
        expected = None
        if payload.order_context.expected is not None:
            expected = payload.order_context.expected.model_dump()
        snapshot = {
            "source": "REQUEST",
            "order_id": payload.order_context.order_id,
            "order_line_id": payload.order_context.order_line_id,
            "snapshot_version": payload.order_context.snapshot_version,
            "expected": expected,
        }
    digest_body = {
        "caller": caller,
        "images": [item["sha256"] for item in decoded],
        "order": None
        if payload.order_context is None
        else {
            "order_id": payload.order_context.order_id,
            "order_line_id": payload.order_context.order_line_id,
            "snapshot_version": payload.order_context.snapshot_version,
            "expected": payload.order_context.expected.model_dump() if payload.order_context.expected else None,
        },
        "business_type": payload.config.business_type,
        "enable_vlm_fallback": payload.config.enable_vlm_fallback,
        "qr_only": payload.config.qr_only,
        "vlm_acceptance": payload.config.vlm_acceptance,
        "field_diagnostic": payload.config.field_diagnostic,
        "schema": "mie-demo-4.1",
    }
    digest = digest_of(digest_body)
    repo = _repo(app)
    if payload.task_id and repo.get_task(payload.task_id) is not None:
        raise ApiError(409, "TASK_ID_CONFLICT", "任务号已存在", task_id=payload.task_id)
    task_id = payload.task_id or new_id()
    config = {
        "business_type": payload.config.business_type,
        "enable_vlm_fallback": bool(payload.config.enable_vlm_fallback) and settings.enable_vlm_fallback_server,
        "qr_only": payload.config.qr_only,
        "vlm_acceptance": payload.config.vlm_acceptance if payload.config.vlm_acceptance in {"legacy", "strict"} else None,
        "field_diagnostic": bool(payload.config.field_diagnostic),
        "order_requested": payload.order_context is not None,
    }
    now = utc_now()
    images = []
    for index, item in enumerate(decoded):
        raw_id = f"IMG-{new_id().split('-')[0]}"
        original_ref = repo.store_bytes(_original_bytes(payload.image_base64[index]), _suffix(item["mime"]), caller)
        normalized_ref = repo.store_image(item["bgr"], caller)
        images.append({
            "raw_image_id": raw_id,
            "image_index": index,
            "asset_ref": original_ref,
            "normalized_ref": normalized_ref,
            "sha256": item["sha256"],
            "mime": item["mime"],
            "width": item["width"],
            "height": item["height"],
            "encoded_size": item["encoded_size"],
            "exif_orientation": item["exif_orientation"],
            "encoded_to_raw": item["encoded_to_raw"],
        })
    repo.insert_task(
        {
            "task_id": task_id,
            "caller_id": caller,
            "req_digest": digest,
            "business_type": payload.config.business_type,
            "status": "READY",
            "created_at": now,
            "accepted_at": now,
            "deadline_at": None,
            "profile_snapshot": profile,
            "order_snapshot": snapshot,
            "config": config,
            "meta": {"run_mode": "manual"},
        },
        images,
    )
    receive_payload = {
        "scope": {"task_id": task_id, "run_attempt": 0},
        "stage": "RECEIVE",
        "status": "COMPLETED",
        "timings_ms": {"queue_ms": 0, "execution_ms": 0},
        "warnings": [],
        "payload": {
            "images": [
                {
                    "raw_image_id": image["raw_image_id"],
                    "image_index": image["image_index"],
                    "width": image["width"],
                    "height": image["height"],
                    "sha256": image["sha256"],
                    "mime": image["mime"],
                    "encoded_size": image["encoded_size"],
                    "exif_orientation": image["exif_orientation"],
                    "normalized_ref": image["normalized_ref"],
                }
                for image in images
            ],
            "order_snapshot": snapshot,
            "config": config,
        },
    }
    ref = repo.write_json(task_id, "RECEIVE.json", receive_payload)
    for stage_id in STAGE_IDS:
        status = "COMPLETED" if stage_id == "RECEIVE" else "READY" if stage_id == "QUALITY" else "BLOCKED"
        repo.insert_stage({
            "task_id": task_id,
            "stage_id": stage_id,
            "stage_revision": 1,
            "status": status,
            "prerequisites": STAGE_PREREQUISITES[stage_id],
            "output_ref": ref if stage_id == "RECEIVE" else None,
            "warnings": [],
            "execution_ms": 0 if stage_id == "RECEIVE" else None,
            "queue_ms": 0 if stage_id == "RECEIVE" else None,
            "finished_at": now if stage_id == "RECEIVE" else None,
        })
    task = repo.get_task(task_id, caller)
    return JSONResponse(status_code=201, content=_receive_snapshot(task, repo))


def _snapshot(profile: dict, order: OrderContext | None) -> dict | None:
    if order is None:
        return None
    key = f"{order.order_id}|{order.order_line_id}"
    known = (profile.get("orders") or {}).get(key)
    if known:
        return {
            "order_id": order.order_id,
            "order_line_id": order.order_line_id,
            "snapshot_version": known["snapshot_version"],
            "source": known["source"],
            "expected": known["expected"],
            "policy_version": profile.get("policy_version"),
        }
    if order.expected:
        if order.expected.batch_mode not in {"COMPARE", "DISCOVER", "NOT_REQUIRED"}:
            raise ApiError(400, "INVALID_REQUEST", "batch_mode 无法识别")
        return {
            "order_id": order.order_id,
            "order_line_id": order.order_line_id,
            "snapshot_version": order.snapshot_version or "pda-1",
            "source": "PDA",
            "expected": order.expected.model_dump(),
            "policy_version": profile.get("policy_version"),
        }
    return {
        "order_id": order.order_id,
        "order_line_id": order.order_line_id,
        "snapshot_version": None,
        "source": "UNAVAILABLE",
        "expected": None,
        "policy_version": profile.get("policy_version"),
    }


def _receive_snapshot(task: dict, repo: Repository) -> dict:
    images = repo.list_images(task["task_id"])
    return {
        "task_id": task["task_id"],
        "task_status": task["status"],
        "business_type": task["business_type"],
        "config": task["config"],
        "order_snapshot": task["order_snapshot"],
        "images": [
            {
                "image_index": image["image_index"],
                "raw_image_id": image["raw_image_id"],
                "width": image["width"],
                "height": image["height"],
                "sha256": image["sha256"],
                "mime": image["mime"],
                "encoded_size": image["encoded_size"],
                "normalized_ref": image["normalized_ref"],
                "exif_orientation": image["exif_orientation"],
            }
            for image in images
        ],
        "stages": [
            {"stage_id": row["stage_id"], "status": row["status"], "stage_revision": row["stage_revision"]}
            for row in repo.list_stages(task["task_id"])
        ],
    }


def _original_bytes(value: str) -> bytes:
    from mie.imaging.decode import strict_b64decode

    return strict_b64decode(value)


def _suffix(mime: str) -> str:
    return ".png" if mime == "image/png" else ".jpg"


def _semantics_status() -> dict:
    from mie.semantics import SemanticsError, current

    try:
        rules = current()
    except SemanticsError as exc:
        return {"status": "INVALID", "reason": str(exc)}
    return {
        "status": "OK",
        "schema_version": rules.get("schema_version"),
        "rules_version": rules.get("rules_version"),
        "digest": rules.get("digest"),
    }


def _vlm_ready(settings) -> str:
    from mie.adapters import probe_vlm

    try:
        return str((probe_vlm(settings) or {}).get("status") or "unreachable")
    except Exception:
        return "unreachable"


app = create_app()
