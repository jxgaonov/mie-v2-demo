from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from mie.domain.common import elapsed_ms, freeze, sha256_bytes, utc_now
from mie.imaging.decode import bgr_to_png
from mie.persistence.db import dumps, loads


class Repository:
    def __init__(self, db, assets_dir: Path, task_dir: Path) -> None:
        self.db = db
        self.assets_dir = Path(assets_dir)
        self.task_dir = Path(task_dir)

    def store_bytes(self, data: bytes, suffix: str, caller_id: str, timings: dict | None = None) -> str:
        hashed = time.perf_counter()
        digest = sha256_bytes(data)
        if timings is not None:
            timings["hash_ms"] = elapsed_ms(hashed)
        path = self.asset_path(digest, suffix)
        filed = time.perf_counter()
        if path.exists():
            branch = "exists"
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
            branch = "written"
        if timings is not None:
            timings["file_ms"] = elapsed_ms(filed)
            timings["file_branch"] = branch
        granted = time.perf_counter()
        self.db.write(
            lambda conn: conn.execute(
                "INSERT OR IGNORE INTO asset_grants (asset_id, caller_id, suffix) VALUES (?, ?, ?)",
                (digest, caller_id, suffix),
            )
        )
        if timings is not None:
            timings["sqlite_ms"] = elapsed_ms(granted)
        return digest

    def store_image(self, bgr, caller_id: str, timings: dict | None = None) -> str:
        encoded = time.perf_counter()
        data = bgr_to_png(bgr)
        if timings is not None:
            timings["encode_ms"] = elapsed_ms(encoded)
        return self.store_bytes(data, ".png", caller_id, timings)

    def annotate_stage_timing(self, ref: str, updates: dict) -> None:
        """把阶段墙钟补进已发布的 JSON。/stages 读 payload，/trace 读整份。"""
        body = self.read_json(ref)
        if not isinstance(body, dict):
            return
        timings = dict(body.get("timings_ms") or {})
        timings.update(updates)
        body["timings_ms"] = timings
        payload = dict(body.get("payload") or {})
        payload_timings = dict(payload.get("timings_ms") or {})
        wall = dict(payload_timings.get("wall") or {})
        wall.update(updates)
        payload_timings["wall"] = wall
        payload["timings_ms"] = payload_timings
        body["payload"] = payload
        Path(ref).write_text(json.dumps(freeze(body), ensure_ascii=False, indent=2), encoding="utf-8")

    def grant_ok(self, asset_id: str, caller_id: str) -> bool:
        def op(conn):
            row = conn.execute(
                "SELECT 1 FROM asset_grants WHERE asset_id=? AND caller_id=?",
                (asset_id, caller_id),
            ).fetchone()
            return row is not None

        return self.db.read(op)

    def asset_path(self, asset_id: str, suffix: str) -> Path:
        return self.assets_dir / asset_id[:2] / f"{asset_id}{suffix}"

    def find_asset_file(self, asset_id: str) -> Path | None:
        folder = self.assets_dir / asset_id[:2]
        if not folder.exists():
            return None
        matches = list(folder.glob(f"{asset_id}.*"))
        matches = [p for p in matches if not p.name.endswith(".tmp")]
        return matches[0] if matches else None

    def write_json(self, task_id: str, name: str, payload: Any) -> str:
        folder = self.task_dir / task_id
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / name
        data = json.dumps(freeze(payload), ensure_ascii=False, indent=2).encode("utf-8")
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
        return str(path)

    def read_json(self, ref: str | None) -> Any:
        if not ref:
            return None
        path = Path(ref)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def insert_task(self, row: dict, images: list[dict]) -> None:
        def op(conn):
            conn.execute(
                """
                INSERT INTO tasks (
                  task_id, caller_id, req_digest, business_type, status, created_at, accepted_at,
                  deadline_at, run_attempt, profile_snapshot_json, order_snapshot_json, config_json, meta_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?)
                """,
                (
                    row["task_id"],
                    row["caller_id"],
                    row["req_digest"],
                    row["business_type"],
                    row["status"],
                    row["created_at"],
                    row["accepted_at"],
                    row.get("deadline_at"),
                    dumps(row["profile_snapshot"]),
                    dumps(row.get("order_snapshot")),
                    dumps(row["config"]),
                    dumps(row.get("meta") or {}),
                ),
            )
            for image in images:
                conn.execute(
                    """
                    INSERT INTO task_images (
                      raw_image_id, task_id, image_index, asset_ref, normalized_ref, sha256, mime,
                      width, height, encoded_size, exif_orientation, encoded_to_raw_json, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        image["raw_image_id"],
                        row["task_id"],
                        image["image_index"],
                        image["asset_ref"],
                        image["normalized_ref"],
                        image["sha256"],
                        image["mime"],
                        image["width"],
                        image["height"],
                        image["encoded_size"],
                        image["exif_orientation"],
                        dumps(image["encoded_to_raw"]),
                        "REGISTERED",
                    ),
                )

        self.db.write(op)

    def get_task(self, task_id: str, caller_id: str | None = None) -> dict | None:
        def op(conn):
            if caller_id:
                row = conn.execute(
                    "SELECT * FROM tasks WHERE task_id=? AND caller_id=?",
                    (task_id, caller_id),
                ).fetchone()
            else:
                row = conn.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone()
            return _task(row) if row else None

        return self.db.read(op)

    def find_digest(self, caller_id: str, digest: str) -> dict | None:
        def op(conn):
            row = conn.execute(
                "SELECT * FROM tasks WHERE caller_id=? AND req_digest=?",
                (caller_id, digest),
            ).fetchone()
            return _task(row) if row else None

        return self.db.read(op)

    def list_images(self, task_id: str) -> list[dict]:
        def op(conn):
            rows = conn.execute(
                "SELECT * FROM task_images WHERE task_id=? ORDER BY image_index",
                (task_id,),
            ).fetchall()
            return [_image(r) for r in rows]

        return self.db.read(op)

    def update_image_quality(self, raw_image_id: str, quality_status: str) -> None:
        self.db.write(
            lambda conn: conn.execute(
                "UPDATE task_images SET quality_status=?, status=? WHERE raw_image_id=?",
                (quality_status, quality_status, raw_image_id),
            )
        )

    def insert_stage(self, row: dict) -> None:
        self.db.write(lambda conn: _insert_stage(conn, row))

    def set_stage_status(self, task_id: str, stage_id: str, revision: int, status: str, *, only_from: str = "BLOCKED") -> None:
        self.db.write(
            lambda conn: conn.execute(
                """
                UPDATE demo_stages SET status=?
                WHERE task_id=? AND stage_id=? AND stage_revision=? AND status=?
                """,
                (status, task_id, stage_id, revision, only_from),
            )
        )

    def latest_stage(self, task_id: str, stage_id: str) -> dict | None:
        def op(conn):
            row = conn.execute(
                """
                SELECT * FROM demo_stages
                WHERE task_id=? AND stage_id=?
                ORDER BY stage_revision DESC LIMIT 1
                """,
                (task_id, stage_id),
            ).fetchone()
            return _stage(row) if row else None

        return self.db.read(op)

    def list_stages(self, task_id: str) -> list[dict]:
        def op(conn):
            rows = conn.execute(
                """
                SELECT s.* FROM demo_stages s
                JOIN (
                  SELECT stage_id, MAX(stage_revision) AS rev
                  FROM demo_stages WHERE task_id=? GROUP BY stage_id
                ) c ON s.stage_id=c.stage_id AND s.stage_revision=c.rev
                WHERE s.task_id=?
                """,
                (task_id, task_id),
            ).fetchall()
            return [_stage(r) for r in rows]

        return self.db.read(op)

    def claim_stage(self, task_id: str, stage_id: str, revision: int, token: str, run_attempt: int) -> bool:
        def op(conn):
            cur = conn.execute(
                """
                UPDATE demo_stages
                SET status='RUNNING', claim_token=?, run_attempt=?, started_at=?
                WHERE task_id=? AND stage_id=? AND stage_revision=?
                  AND status IN ('READY', 'FAILED', 'STALE')
                """,
                (token, run_attempt, utc_now(), task_id, stage_id, revision),
            )
            return cur.rowcount == 1

        return self.db.write(op)

    def finish_stage(self, task_id: str, stage_id: str, revision: int, token: str, result: dict) -> bool:
        def op(conn):
            cur = conn.execute(
                """
                UPDATE demo_stages
                SET status=?, output_ref=?, warnings_json=?, reason=?, queue_ms=?, execution_ms=?,
                    finished_at=?, dispatches_json=?, claim_token=NULL
                WHERE task_id=? AND stage_id=? AND stage_revision=? AND claim_token=? AND status='RUNNING'
                """,
                (
                    result["status"],
                    result.get("output_ref"),
                    dumps(result.get("warnings") or []),
                    result.get("reason"),
                    result.get("queue_ms"),
                    result.get("execution_ms"),
                    utc_now(),
                    dumps(result.get("dispatches") or []),
                    task_id,
                    stage_id,
                    revision,
                    token,
                ),
            )
            if cur.rowcount != 1:
                return False
            conn.execute(
                """
                INSERT INTO stage_events (
                  event_id, task_id, run_attempt, stage, stage_revision, status, duration_ms,
                  warnings_json, payload_ref, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result["event_id"],
                    task_id,
                    result.get("run_attempt"),
                    stage_id,
                    revision,
                    result["status"],
                    result.get("execution_ms"),
                    dumps(result.get("warnings") or []),
                    result.get("output_ref"),
                    utc_now(),
                ),
            )
            return True

        return self.db.write(op)

    def stale_downstream(self, task_id: str, stage_ids: list[str]) -> None:
        def op(conn):
            for stage_id in stage_ids:
                row = conn.execute(
                    """
                    SELECT * FROM demo_stages WHERE task_id=? AND stage_id=?
                    ORDER BY stage_revision DESC LIMIT 1
                    """,
                    (task_id, stage_id),
                ).fetchone()
                if row is None:
                    continue
                if row["status"] in {"BLOCKED", "READY"} and row["output_ref"] is None and row["stage_revision"] == 1:
                    continue
                conn.execute(
                    """
                    INSERT INTO demo_stages (
                      task_id, stage_id, stage_revision, status, prerequisites_json, warnings_json, reason, dispatches_json
                    ) VALUES (?, ?, ?, 'STALE', ?, '[]', 'UPSTREAM_RERUN', '[]')
                    """,
                    (task_id, stage_id, row["stage_revision"] + 1, row["prerequisites_json"]),
                )
                conn.execute(
                    """
                    INSERT INTO stage_events (
                      event_id, task_id, stage, stage_revision, status, warnings_json, payload_ref, created_at
                    ) VALUES (?, ?, ?, ?, 'STALE', '[]', ?, ?)
                    """,
                    (f"evt-{task_id}-{stage_id}-{row['stage_revision']}", task_id, stage_id, row["stage_revision"], row["output_ref"], utc_now()),
                )

        self.db.write(op)

    def bump_stage(self, task_id: str, stage_id: str) -> dict:
        def op(conn):
            row = conn.execute(
                """
                SELECT * FROM demo_stages WHERE task_id=? AND stage_id=?
                ORDER BY stage_revision DESC LIMIT 1
                """,
                (task_id, stage_id),
            ).fetchone()
            revision = row["stage_revision"] + 1
            conn.execute(
                """
                INSERT INTO demo_stages (
                  task_id, stage_id, stage_revision, status, prerequisites_json, warnings_json, dispatches_json
                ) VALUES (?, ?, ?, 'READY', ?, '[]', '[]')
                """,
                (task_id, stage_id, revision, row["prerequisites_json"]),
            )
            fresh = conn.execute(
                "SELECT * FROM demo_stages WHERE task_id=? AND stage_id=? AND stage_revision=?",
                (task_id, stage_id, revision),
            ).fetchone()
            return _stage(fresh)

        return self.db.write(op)

    def set_task_status(self, task_id: str, status: str, **fields) -> None:
        keys = ["status=?"]
        values: list[Any] = [status]
        for key, value in fields.items():
            keys.append(f"{key}=?")
            values.append(value)
        values.append(task_id)
        self.db.write(lambda conn: conn.execute(f"UPDATE tasks SET {', '.join(keys)} WHERE task_id=?", values))

    def update_meta(self, task_id: str, mutator) -> dict:
        def op(conn):
            row = conn.execute("SELECT meta_json FROM tasks WHERE task_id=?", (task_id,)).fetchone()
            meta = loads(row["meta_json"], {})
            mutator(meta)
            conn.execute("UPDATE tasks SET meta_json=? WHERE task_id=?", (dumps(meta), task_id))
            return meta

        return self.db.write(op)

    def next_counter(self, task_id: str, name: str, start: int = 1) -> int:
        first = self.reserve_counters(task_id, {name: 1}, start=start).get(name)
        return int(first)

    def reserve_counters(self, task_id: str, counts: dict[str, int], start: int = 1) -> dict[str, int]:
        """在同一写事务里为各计数器预留连续编号区间，返回每个名称的起始值。"""
        holder: dict[str, int] = {}

        def mutate(meta):
            counters = meta.setdefault("counters", {})
            for name, count in counts.items():
                need = int(count)
                if need <= 0:
                    continue
                current = int(counters.get(name, start - 1))
                holder[name] = current + 1
                counters[name] = current + need

        self.update_meta(task_id, mutate)
        return holder

    def commit_final_result(self, envelope: dict) -> str:
        """单笔事务落最终结果。返回 committed / already / stale / rejected。"""

        def op(conn):
            task_id = envelope["task_id"]
            result_revision = int(envelope["result_revision"])
            stage_revision = int(envelope["finalize_stage_revision"])
            row = conn.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone()
            if row is None:
                return "rejected"
            stage = conn.execute(
                """
                SELECT * FROM demo_stages WHERE task_id=? AND stage_id='FINALIZE'
                ORDER BY stage_revision DESC LIMIT 1
                """,
                (task_id,),
            ).fetchone()
            if stage is None or int(stage["stage_revision"]) != stage_revision:
                return "stale"
            existing = conn.execute(
                "SELECT * FROM task_results WHERE task_id=? AND revision=?",
                (task_id, result_revision),
            ).fetchone()
            if existing:
                if stage["status"] != "COMPLETED":
                    _apply_finalize_row(conn, stage, envelope)
                _maybe_clear_active_run(conn, task_id, envelope)
                return "already"
            latest = conn.execute(
                "SELECT MAX(revision) AS rev FROM task_results WHERE task_id=?",
                (task_id,),
            ).fetchone()
            latest_rev = int(latest["rev"]) if latest and latest["rev"] is not None else 0
            if result_revision < latest_rev and stage["status"] == "COMPLETED":
                conn.execute(
                    """
                    INSERT INTO task_results (task_id, revision, response_json, trace_manifest_ref, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(task_id, revision) DO NOTHING
                    """,
                    (task_id, result_revision, dumps(envelope["response"]), envelope.get("trace_ref"), utc_now()),
                )
                return "stale"
            if stage["status"] == "RUNNING":
                token = envelope.get("claim_token")
                if token and stage["claim_token"] != token:
                    return "stale"
            elif stage["status"] == "COMPLETED":
                return "already"
            elif stage["status"] not in {"RUNNING"}:
                return "stale"
            _apply_finalize_row(conn, stage, envelope)
            conn.execute(
                """
                INSERT INTO task_results (task_id, revision, response_json, trace_manifest_ref, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(task_id, revision) DO UPDATE SET
                  response_json=excluded.response_json,
                  trace_manifest_ref=excluded.trace_manifest_ref
                """,
                (task_id, result_revision, dumps(envelope["response"]), envelope.get("trace_ref"), utc_now()),
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO outbox (event_id, dedupe_key, event_type, task_id, payload_json, status, attempt, next_at)
                VALUES (?, ?, 'archive', ?, ?, 'PENDING', 0, ?)
                """,
                (
                    envelope.get("outbox_event_id"),
                    envelope.get("outbox_dedupe_key"),
                    task_id,
                    dumps({"revision": result_revision}),
                    utc_now(),
                ),
            )
            if envelope.get("review_case_id"):
                conn.execute(
                    """
                    INSERT OR IGNORE INTO review_cases (review_id, task_id, base_revision, target_key, status, created_at)
                    VALUES (?, ?, ?, 'order', 'OPEN', ?)
                    """,
                    (envelope["review_case_id"], task_id, result_revision, utc_now()),
                )
            verification = envelope.get("verification_status") or _task(row).get("verification_status")
            active_run = row["active_run"]
            run_id = envelope.get("run_id")
            clear_run = run_id and active_run == run_id
            if clear_run:
                conn.execute(
                    "UPDATE tasks SET status='DONE', verification_status=?, active_run=NULL, run_mode=COALESCE(run_mode, ?) WHERE task_id=?",
                    (verification, row["run_mode"], task_id),
                )
            else:
                conn.execute(
                    "UPDATE tasks SET status='DONE', verification_status=? WHERE task_id=?",
                    (verification, task_id),
                )
            return "committed"

        return self.db.write(op)

    def save_result(self, task_id: str, revision: int, response: dict, trace_ref: str) -> None:
        def op(conn):
            conn.execute(
                """
                INSERT INTO task_results (task_id, revision, response_json, trace_manifest_ref, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(task_id, revision) DO UPDATE SET
                  response_json=excluded.response_json,
                  trace_manifest_ref=excluded.trace_manifest_ref
                """,
                (task_id, revision, dumps(response), trace_ref, utc_now()),
            )

        self.db.write(op)

    def latest_result(self, task_id: str) -> dict | None:
        def op(conn):
            row = conn.execute(
                "SELECT * FROM task_results WHERE task_id=? ORDER BY revision DESC LIMIT 1",
                (task_id,),
            ).fetchone()
            if not row:
                return None
            return {
                "task_id": row["task_id"],
                "revision": row["revision"],
                "response": json.loads(row["response_json"]),
                "trace_manifest_ref": row["trace_manifest_ref"],
                "created_at": row["created_at"],
            }

        return self.db.read(op)

    def list_events(self, task_id: str) -> list[dict]:
        def op(conn):
            rows = conn.execute(
                "SELECT * FROM stage_events WHERE task_id=? ORDER BY created_at",
                (task_id,),
            ).fetchall()
            return [dict(r) for r in rows]

        return self.db.read(op)

    def insert_outbox(self, event_id: str, dedupe_key: str, task_id: str, payload: dict) -> None:
        self.db.write(
            lambda conn: conn.execute(
                """
                INSERT OR IGNORE INTO outbox (event_id, dedupe_key, event_type, task_id, payload_json, status, attempt, next_at)
                VALUES (?, ?, 'archive', ?, ?, 'PENDING', 0, ?)
                """,
                (event_id, dedupe_key, task_id, dumps(payload), utc_now()),
            )
        )

    def claim_outbox(self, limit: int = 5) -> list[dict]:
        def op(conn):
            rows = conn.execute(
                """
                SELECT * FROM outbox WHERE status='PENDING' ORDER BY next_at LIMIT ?
                """,
                (limit,),
            ).fetchall()
            claimed = []
            for row in rows:
                cur = conn.execute(
                    "UPDATE outbox SET status='LEASED', attempt=attempt+1, lease_until=? WHERE event_id=? AND status='PENDING'",
                    (utc_now(), row["event_id"]),
                )
                if cur.rowcount == 1:
                    claimed.append(dict(row))
            return claimed

        return self.db.write(op)

    def complete_outbox(self, event_id: str) -> None:
        self.db.write(lambda conn: conn.execute("UPDATE outbox SET status='DONE', last_error=NULL WHERE event_id=?", (event_id,)))

    def fail_outbox(self, event_id: str, error: str) -> None:
        self.db.write(
            lambda conn: conn.execute(
                "UPDATE outbox SET status='PENDING', last_error=?, next_at=? WHERE event_id=?",
                (error, utc_now(), event_id),
            )
        )

    def insert_review_case(self, review_id: str, task_id: str, revision: int, target_key: str) -> None:
        self.db.write(
            lambda conn: conn.execute(
                """
                INSERT OR IGNORE INTO review_cases (review_id, task_id, base_revision, target_key, status, created_at)
                VALUES (?, ?, ?, ?, 'OPEN', ?)
                """,
                (review_id, task_id, revision, target_key, utc_now()),
            )
        )

    def add_review_event(self, event: dict) -> tuple[str, dict | None]:
        """返回 created 或 replay。修订不一致时返回 conflict。"""

        def op(conn):
            existing = conn.execute(
                "SELECT * FROM review_events WHERE idempotency_key=?",
                (event["idempotency_key"],),
            ).fetchone()
            if existing:
                return "replay", dict(existing)
            latest = conn.execute(
                "SELECT MAX(revision) AS rev FROM task_results WHERE task_id=?",
                (event["task_id"],),
            ).fetchone()
            current = latest["rev"] if latest and latest["rev"] is not None else None
            stage = conn.execute(
                """
                SELECT stage_revision, status FROM demo_stages
                WHERE task_id=? AND stage_id='FINALIZE'
                ORDER BY stage_revision DESC LIMIT 1
                """,
                (event["task_id"],),
            ).fetchone()
            if stage and stage["status"] == "COMPLETED":
                finalized = conn.execute(
                    "SELECT revision FROM task_results WHERE task_id=? ORDER BY revision DESC LIMIT 1",
                    (event["task_id"],),
                ).fetchone()
                if finalized:
                    current = finalized["revision"]
            if current is None or int(event["base_revision"]) != int(current):
                return "conflict", {"current_revision": current, "finalize_stage_revision": None if stage is None else stage["stage_revision"]}
            conn.execute(
                """
                INSERT INTO review_events (
                  event_id, task_id, idempotency_key, base_revision, target_key, reviewer_id, outcome,
                  corrected_value, evidence_ref, raw_image_id, label_id, field_key, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event["event_id"],
                    event["task_id"],
                    event["idempotency_key"],
                    event["base_revision"],
                    event["target_key"],
                    event["reviewer_id"],
                    event["outcome"],
                    event.get("corrected_value"),
                    event.get("evidence_ref"),
                    event.get("raw_image_id"),
                    event.get("label_id"),
                    event.get("field_key"),
                    utc_now(),
                ),
            )
            return "created", None

        return self.db.write(op)

    def list_reviews(self, task_id: str) -> list[dict]:
        def op(conn):
            rows = conn.execute(
                "SELECT * FROM review_events WHERE task_id=? ORDER BY created_at",
                (task_id,),
            ).fetchall()
            return [dict(r) for r in rows]

        return self.db.read(op)

    def ocr_get_by_key(self, key: str) -> dict | None:
        def op(conn):
            row = conn.execute("SELECT * FROM ocr_dispatches WHERE dispatch_key=?", (key,)).fetchone()
            return dict(row) if row else None

        return self.db.read(op)

    def ocr_insert(self, row: dict) -> None:
        self.db.write(
            lambda conn: conn.execute(
                """
                INSERT INTO ocr_dispatches (
                  request_id, dispatch_key, kind, task_id, raw_image_id, label_id, stage_id, stage_revision,
                  run_attempt, state, device, input_ref, enqueue_seq, queued_at, deadline_at, reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["request_id"],
                    row["dispatch_key"],
                    row["kind"],
                    row["task_id"],
                    row.get("raw_image_id"),
                    row.get("label_id"),
                    row["stage_id"],
                    row["stage_revision"],
                    row["run_attempt"],
                    row["state"],
                    row.get("device"),
                    row.get("input_ref"),
                    row["enqueue_seq"],
                    row["queued_at"],
                    row.get("deadline_at"),
                    row.get("reason"),
                ),
            )
        )

    def ocr_update(self, request_id: str, **fields) -> None:
        keys = []
        values = []
        for key, value in fields.items():
            keys.append(f"{key}=?")
            values.append(value)
        values.append(request_id)
        self.db.write(lambda conn: conn.execute(f"UPDATE ocr_dispatches SET {', '.join(keys)} WHERE request_id=?", values))

    def ocr_pending_count(self, kind_group: str) -> int:
        def op(conn):
            if kind_group == "FIRST_READ":
                kinds = ("FIRST_READ",)
            else:
                kinds = ("BATCH_REREAD", "ROLE_SCORE_OCR")
            q = ",".join("?" * len(kinds))
            row = conn.execute(
                f"SELECT COUNT(*) AS n FROM ocr_dispatches WHERE kind IN ({q}) AND state IN ('QUEUED','RUNNING')",
                kinds,
            ).fetchone()
            return int(row["n"])

        return self.db.read(op)

    def ocr_inflight_for_task(self, task_id: str) -> int:
        def op(conn):
            row = conn.execute(
                """
                SELECT COUNT(*) AS n FROM ocr_dispatches
                WHERE task_id=? AND kind='FIRST_READ' AND state IN ('QUEUED','RUNNING')
                """,
                (task_id,),
            ).fetchone()
            return int(row["n"])

        return self.db.read(op)

    def vlm_active(self, task_id: str, raw_image_id: str, run_attempt: int) -> dict | None:
        def op(conn):
            row = conn.execute(
                """
                SELECT * FROM vlm_dispatches
                WHERE task_id=? AND raw_image_id=? AND run_attempt=? AND quota_reserved=1
                  AND state IN ('QUEUED','RUNNING','DONE','FAILED','TIMED_OUT')
                ORDER BY enqueue_seq DESC LIMIT 1
                """,
                (task_id, raw_image_id, run_attempt),
            ).fetchone()
            return dict(row) if row else None

        return self.db.read(op)

    def vlm_pending_count(self) -> int:
        def op(conn):
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM vlm_dispatches WHERE state IN ('QUEUED','RUNNING')"
            ).fetchone()
            return int(row["n"])

        return self.db.read(op)

    def vlm_insert(self, row: dict) -> None:
        self.db.write(lambda conn: _vlm_insert(conn, row))

    def vlm_reserve(self, row: dict, max_pending: int) -> dict:
        """同一事务里占住队列名额和原图配额，避免先查后写。"""

        def op(conn):
            existing = conn.execute(
                """
                SELECT * FROM vlm_dispatches
                WHERE task_id=? AND raw_image_id=? AND run_attempt=? AND quota_reserved=1
                ORDER BY enqueue_seq DESC LIMIT 1
                """,
                (row["task_id"], row["raw_image_id"], row["run_attempt"]),
            ).fetchone()
            if existing:
                return {"status": "exists", "row": dict(existing)}
            pending = conn.execute(
                "SELECT COUNT(*) AS n FROM vlm_dispatches WHERE state IN ('QUEUED','RUNNING')"
            ).fetchone()
            if int(pending["n"]) >= max_pending:
                return {"status": "full", "row": None}
            _vlm_insert(conn, row)
            return {"status": "reserved", "row": None}

        try:
            return self.db.write(op)
        except Exception as exc:
            if "unique" not in str(exc).lower():
                raise
            active = self.vlm_active(row["task_id"], row["raw_image_id"], row["run_attempt"])
            return {"status": "exists", "row": active}

    def vlm_settle(self, request_id: str, **fields) -> bool:
        """只在排队或运行中落账。超时之后的迟到结果写不进去。"""
        if not fields:
            return False
        keys = []
        values = []
        for key, value in fields.items():
            keys.append(f"{key}=?")
            values.append(value)
        values.append(request_id)
        sql = (
            f"UPDATE vlm_dispatches SET {', '.join(keys)} "
            "WHERE request_id=? AND state IN ('QUEUED','RUNNING')"
        )

        def op(conn):
            cursor = conn.execute(sql, values)
            return cursor.rowcount == 1

        return self.db.write(op)

    def vlm_mark_timeout(self, request_id: str, **fields) -> dict | None:
        """未发出的排队超时释放配额；已经发出的调用保留配额。不覆盖已完成记录。"""

        def op(conn):
            row = conn.execute("SELECT * FROM vlm_dispatches WHERE request_id=?", (request_id,)).fetchone()
            if row is None:
                return None
            current = dict(row)
            if current["state"] not in {"QUEUED", "RUNNING"}:
                return current
            sent = int(current.get("model_started") or 0) == 1
            reason = fields.get("reason")
            if sent and reason in {None, "VLM_QUEUE_TIMEOUT", "VLM_BUDGET_EXHAUSTED"}:
                reason = "VLM_TIMEOUT"
            if not reason:
                reason = "VLM_TIMEOUT" if sent else "VLM_QUEUE_TIMEOUT"
            state = fields.get("state") or ("TIMED_OUT" if sent or reason != "VLM_BUDGET_EXHAUSTED" else "SKIPPED")
            conn.execute(
                """
                UPDATE vlm_dispatches
                SET state=?, reason=?, quota_reserved=?, finished_at=?,
                    queue_ms=?, inference_ms=?, total_wait_ms=?
                WHERE request_id=? AND state IN ('QUEUED','RUNNING')
                """,
                (
                    state,
                    reason,
                    1 if sent else 0,
                    fields.get("finished_at"),
                    fields.get("queue_ms"),
                    fields.get("inference_ms"),
                    fields.get("total_wait_ms"),
                    request_id,
                ),
            )
            updated = conn.execute("SELECT * FROM vlm_dispatches WHERE request_id=?", (request_id,)).fetchone()
            return dict(updated) if updated else None

        return self.db.write(op)

    def vlm_update(self, request_id: str, **fields) -> None:
        keys = []
        values = []
        for key, value in fields.items():
            keys.append(f"{key}=?")
            values.append(value)
        values.append(request_id)
        self.db.write(lambda conn: conn.execute(f"UPDATE vlm_dispatches SET {', '.join(keys)} WHERE request_id=?", values))

    def list_dispatches(self, task_id: str) -> dict:
        def op(conn):
            ocr = conn.execute("SELECT * FROM ocr_dispatches WHERE task_id=? ORDER BY enqueue_seq", (task_id,)).fetchall()
            vlm = conn.execute("SELECT * FROM vlm_dispatches WHERE task_id=? ORDER BY enqueue_seq", (task_id,)).fetchall()
            return {"ocr": [dict(r) for r in ocr], "vlm": [dict(r) for r in vlm]}

        return self.db.read(op)


def _apply_finalize_row(conn, stage, envelope: dict) -> None:
    task_id = envelope["task_id"]
    cur = conn.execute(
        """
        UPDATE demo_stages
        SET status='COMPLETED', output_ref=?, warnings_json=?, reason=?, queue_ms=?, execution_ms=?,
            finished_at=?, dispatches_json=?, claim_token=NULL
        WHERE task_id=? AND stage_id='FINALIZE' AND stage_revision=? AND status='RUNNING'
        """,
        (
            envelope.get("output_ref"),
            dumps(envelope.get("warnings_json") or []),
            envelope.get("reason"),
            envelope.get("queue_ms"),
            envelope.get("execution_ms"),
            utc_now(),
            dumps(envelope.get("dispatches") or []),
            task_id,
            int(envelope["finalize_stage_revision"]),
        ),
    )
    if cur.rowcount != 1 and stage["status"] == "COMPLETED":
        return
    conn.execute(
        """
        INSERT INTO stage_events (
          event_id, task_id, run_attempt, stage, stage_revision, status, duration_ms,
          warnings_json, payload_ref, created_at
        ) VALUES (?, ?, ?, 'FINALIZE', ?, 'COMPLETED', ?, ?, ?, ?)
        ON CONFLICT(event_id) DO NOTHING
        """,
        (
            envelope.get("event_id"),
            task_id,
            envelope.get("run_attempt"),
            int(envelope["finalize_stage_revision"]),
            envelope.get("execution_ms"),
            dumps(envelope.get("warnings_json") or []),
            envelope.get("output_ref"),
            utc_now(),
        ),
    )


def _maybe_clear_active_run(conn, task_id: str, envelope: dict) -> None:
    row = conn.execute("SELECT active_run FROM tasks WHERE task_id=?", (task_id,)).fetchone()
    if row is None:
        return
    run_id = envelope.get("run_id")
    if run_id and row["active_run"] == run_id:
        conn.execute("UPDATE tasks SET active_run=NULL WHERE task_id=?", (task_id,))


def _vlm_insert(conn, row: dict) -> None:
    conn.execute(
        """
        INSERT INTO vlm_dispatches (
          request_id, task_id, raw_image_id, run_attempt, purpose, stage_id, stage_revision,
          state, priority, enqueue_seq, quota_reserved, queued_at, deadline_at, reason
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            row["request_id"],
            row["task_id"],
            row["raw_image_id"],
            row["run_attempt"],
            row["purpose"],
            row["stage_id"],
            row["stage_revision"],
            row["state"],
            row["priority"],
            row["enqueue_seq"],
            row["quota_reserved"],
            row["queued_at"],
            row.get("deadline_at"),
            row.get("reason"),
        ),
    )


def _insert_stage(conn, row: dict) -> None:
    conn.execute(
        """
        INSERT INTO demo_stages (
          task_id, stage_id, stage_revision, status, prerequisites_json, warnings_json, reason,
          output_ref, queue_ms, execution_ms, dispatches_json, started_at, finished_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            row["task_id"],
            row["stage_id"],
            row["stage_revision"],
            row["status"],
            dumps(row.get("prerequisites") or []),
            dumps(row.get("warnings") or []),
            row.get("reason"),
            row.get("output_ref"),
            row.get("queue_ms"),
            row.get("execution_ms"),
            dumps(row.get("dispatches") or []),
            row.get("started_at"),
            row.get("finished_at"),
        ),
    )


def _task(row) -> dict:
    return {
        "task_id": row["task_id"],
        "caller_id": row["caller_id"],
        "req_digest": row["req_digest"],
        "business_type": row["business_type"],
        "status": row["status"],
        "created_at": row["created_at"],
        "accepted_at": row["accepted_at"],
        "deadline_at": row["deadline_at"],
        "lease_until": row["lease_until"],
        "run_attempt": row["run_attempt"],
        "active_run": row["active_run"],
        "run_mode": row["run_mode"],
        "profile_snapshot": loads(row["profile_snapshot_json"], {}),
        "order_snapshot": loads(row["order_snapshot_json"], None),
        "config": loads(row["config_json"], {}),
        "verification_status": row["verification_status"],
        "meta": loads(row["meta_json"], {}),
    }


def _image(row) -> dict:
    return {
        "raw_image_id": row["raw_image_id"],
        "task_id": row["task_id"],
        "image_index": row["image_index"],
        "asset_ref": row["asset_ref"],
        "normalized_ref": row["normalized_ref"],
        "sha256": row["sha256"],
        "mime": row["mime"],
        "width": row["width"],
        "height": row["height"],
        "encoded_size": row["encoded_size"],
        "exif_orientation": row["exif_orientation"],
        "encoded_to_raw": loads(row["encoded_to_raw_json"], []),
        "quality_status": row["quality_status"],
        "status": row["status"],
    }


def _stage(row) -> dict:
    return {
        "task_id": row["task_id"],
        "stage_id": row["stage_id"],
        "stage_revision": row["stage_revision"],
        "status": row["status"],
        "prerequisites": loads(row["prerequisites_json"], []),
        "input_refs": row["input_refs"],
        "output_ref": row["output_ref"],
        "warnings": loads(row["warnings_json"], []),
        "reason": row["reason"],
        "queue_ms": row["queue_ms"],
        "execution_ms": row["execution_ms"],
        "claim_token": row["claim_token"],
        "run_attempt": row["run_attempt"],
        "started_at": row["started_at"],
        "finished_at": row["finished_at"],
        "dispatches": loads(row["dispatches_json"], []),
    }
