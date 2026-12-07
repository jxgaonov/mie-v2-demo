from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Callable


SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS tasks (
  task_id TEXT PRIMARY KEY,
  caller_id TEXT NOT NULL,
  req_digest TEXT NOT NULL,
  business_type TEXT NOT NULL,
  status TEXT NOT NULL,
  created_at TEXT NOT NULL,
  accepted_at TEXT NOT NULL,
  deadline_at TEXT,
  lease_until TEXT,
  run_attempt INTEGER NOT NULL DEFAULT 0,
  active_run TEXT,
  run_mode TEXT,
  profile_snapshot_json TEXT NOT NULL,
  order_snapshot_json TEXT,
  config_json TEXT NOT NULL,
  verification_status TEXT,
  meta_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS task_images (
  raw_image_id TEXT PRIMARY KEY,
  task_id TEXT NOT NULL REFERENCES tasks(task_id),
  image_index INTEGER NOT NULL,
  asset_ref TEXT NOT NULL,
  normalized_ref TEXT NOT NULL,
  sha256 TEXT NOT NULL,
  mime TEXT NOT NULL,
  width INTEGER NOT NULL,
  height INTEGER NOT NULL,
  encoded_size INTEGER NOT NULL,
  exif_orientation INTEGER NOT NULL,
  encoded_to_raw_json TEXT NOT NULL,
  quality_status TEXT,
  status TEXT NOT NULL,
  UNIQUE (task_id, image_index)
);

CREATE TABLE IF NOT EXISTS demo_stages (
  task_id TEXT NOT NULL,
  stage_id TEXT NOT NULL,
  stage_revision INTEGER NOT NULL,
  status TEXT NOT NULL,
  prerequisites_json TEXT NOT NULL,
  input_refs TEXT,
  output_ref TEXT,
  warnings_json TEXT NOT NULL DEFAULT '[]',
  reason TEXT,
  queue_ms INTEGER,
  execution_ms INTEGER,
  claim_token TEXT,
  run_attempt INTEGER,
  started_at TEXT,
  finished_at TEXT,
  dispatches_json TEXT NOT NULL DEFAULT '[]',
  PRIMARY KEY (task_id, stage_id, stage_revision)
);

CREATE TABLE IF NOT EXISTS stage_events (
  event_id TEXT PRIMARY KEY,
  task_id TEXT NOT NULL,
  raw_image_id TEXT,
  label_id TEXT,
  run_attempt INTEGER,
  stage TEXT NOT NULL,
  stage_revision INTEGER NOT NULL,
  request_id TEXT,
  status TEXT NOT NULL,
  duration_ms INTEGER,
  warnings_json TEXT,
  payload_ref TEXT,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ocr_dispatches (
  request_id TEXT PRIMARY KEY,
  dispatch_key TEXT NOT NULL UNIQUE,
  kind TEXT NOT NULL,
  task_id TEXT NOT NULL,
  raw_image_id TEXT,
  label_id TEXT,
  stage_id TEXT NOT NULL,
  stage_revision INTEGER NOT NULL,
  run_attempt INTEGER NOT NULL,
  state TEXT NOT NULL,
  device TEXT,
  input_ref TEXT,
  enqueue_seq INTEGER NOT NULL,
  queued_at TEXT NOT NULL,
  deadline_at TEXT,
  model_started_at TEXT,
  finished_at TEXT,
  reason TEXT,
  result_ref TEXT,
  queue_ms INTEGER,
  inference_ms INTEGER
);

CREATE TABLE IF NOT EXISTS vlm_dispatches (
  request_id TEXT PRIMARY KEY,
  task_id TEXT NOT NULL,
  raw_image_id TEXT NOT NULL,
  run_attempt INTEGER NOT NULL,
  purpose TEXT NOT NULL,
  stage_id TEXT NOT NULL,
  stage_revision INTEGER NOT NULL,
  state TEXT NOT NULL,
  priority INTEGER NOT NULL,
  enqueue_seq INTEGER NOT NULL,
  quota_reserved INTEGER NOT NULL DEFAULT 1,
  model_started INTEGER NOT NULL DEFAULT 0,
  model_started_at TEXT,
  queued_at TEXT NOT NULL,
  deadline_at TEXT,
  finished_at TEXT,
  reason TEXT,
  result_ref TEXT,
  queue_ms INTEGER,
  inference_ms INTEGER
);

CREATE TABLE IF NOT EXISTS task_results (
  task_id TEXT NOT NULL,
  revision INTEGER NOT NULL,
  response_json TEXT NOT NULL,
  trace_manifest_ref TEXT,
  created_at TEXT NOT NULL,
  PRIMARY KEY (task_id, revision)
);

CREATE TABLE IF NOT EXISTS outbox (
  event_id TEXT PRIMARY KEY,
  dedupe_key TEXT NOT NULL UNIQUE,
  event_type TEXT NOT NULL,
  task_id TEXT NOT NULL,
  payload_json TEXT NOT NULL,
  status TEXT NOT NULL,
  attempt INTEGER NOT NULL DEFAULT 0,
  next_at TEXT,
  lease_until TEXT,
  last_error TEXT
);

CREATE TABLE IF NOT EXISTS review_cases (
  review_id TEXT PRIMARY KEY,
  task_id TEXT NOT NULL,
  base_revision INTEGER NOT NULL,
  target_key TEXT NOT NULL,
  status TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS review_events (
  event_id TEXT PRIMARY KEY,
  review_id TEXT,
  task_id TEXT NOT NULL,
  idempotency_key TEXT NOT NULL UNIQUE,
  base_revision INTEGER NOT NULL,
  target_key TEXT NOT NULL,
  reviewer_id TEXT NOT NULL,
  outcome TEXT NOT NULL,
  corrected_value TEXT,
  evidence_ref TEXT,
  raw_image_id TEXT,
  label_id TEXT,
  field_key TEXT,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS task_jobs (
  job_id TEXT PRIMARY KEY,
  task_id TEXT NOT NULL,
  job_type TEXT NOT NULL,
  status TEXT NOT NULL,
  not_before TEXT,
  lease_until TEXT,
  run_attempt INTEGER NOT NULL DEFAULT 0,
  last_error TEXT,
  UNIQUE (task_id, job_type)
);

CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status, deadline_at);
CREATE INDEX IF NOT EXISTS idx_images_task ON task_images(task_id, image_index);
CREATE INDEX IF NOT EXISTS idx_ocr_queue ON ocr_dispatches(kind, state, deadline_at, enqueue_seq);
CREATE INDEX IF NOT EXISTS idx_vlm_queue ON vlm_dispatches(state, priority, deadline_at, enqueue_seq);
CREATE TABLE IF NOT EXISTS asset_grants (
  asset_id TEXT NOT NULL,
  caller_id TEXT NOT NULL,
  suffix TEXT NOT NULL,
  PRIMARY KEY (asset_id, caller_id)
);

CREATE INDEX IF NOT EXISTS idx_outbox_status ON outbox(status, next_at);
"""

_TASK_COLUMNS = (
    "task_id",
    "caller_id",
    "req_digest",
    "business_type",
    "status",
    "created_at",
    "accepted_at",
    "deadline_at",
    "lease_until",
    "run_attempt",
    "active_run",
    "run_mode",
    "profile_snapshot_json",
    "order_snapshot_json",
    "config_json",
    "verification_status",
    "meta_json",
)


def _ensure_vlm_diagnostics(conn: sqlite3.Connection) -> None:
    have = {row["name"] for row in conn.execute("PRAGMA table_info(vlm_dispatches)")}
    for name, decl in (
        ("total_wait_ms", "INTEGER"),
        ("http_ms", "INTEGER"),
        ("encode_ms", "INTEGER"),
        ("phase", "TEXT"),
        ("http_status", "INTEGER"),
    ):
        if name not in have:
            conn.execute(f"ALTER TABLE vlm_dispatches ADD COLUMN {name} {decl}")
    try:
        conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_vlm_image_quota
            ON vlm_dispatches(task_id, raw_image_id, run_attempt)
            WHERE quota_reserved=1
            """
        )
    except sqlite3.IntegrityError:
        return


def _drop_task_digest_unique(conn: sqlite3.Connection) -> None:
    """旧库把 (caller_id, req_digest) 做成唯一约束，相同图片会无法再收一次。"""
    if not _task_digest_is_unique(conn):
        return
    if conn.in_transaction:
        conn.commit()
    listed = ", ".join(_TASK_COLUMNS)
    conn.execute("PRAGMA foreign_keys=OFF")
    try:
        conn.executescript(
            f"""
            CREATE TABLE tasks_open (
              task_id TEXT PRIMARY KEY,
              caller_id TEXT NOT NULL,
              req_digest TEXT NOT NULL,
              business_type TEXT NOT NULL,
              status TEXT NOT NULL,
              created_at TEXT NOT NULL,
              accepted_at TEXT NOT NULL,
              deadline_at TEXT,
              lease_until TEXT,
              run_attempt INTEGER NOT NULL DEFAULT 0,
              active_run TEXT,
              run_mode TEXT,
              profile_snapshot_json TEXT NOT NULL,
              order_snapshot_json TEXT,
              config_json TEXT NOT NULL,
              verification_status TEXT,
              meta_json TEXT NOT NULL DEFAULT '{{}}'
            );
            INSERT INTO tasks_open ({listed})
            SELECT {listed} FROM tasks;
            DROP TABLE tasks;
            ALTER TABLE tasks_open RENAME TO tasks;
            CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status, deadline_at);
            """
        )
    finally:
        conn.execute("PRAGMA foreign_keys=ON")


def _task_digest_is_unique(conn: sqlite3.Connection) -> bool:
    row = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='tasks'").fetchone()
    sql = " ".join((row[0] or "").split()) if row and row[0] else ""
    if "UNIQUE (caller_id, req_digest)" in sql or "UNIQUE(caller_id, req_digest)" in sql:
        return True
    for index in conn.execute("PRAGMA index_list('tasks')"):
        if not index["unique"]:
            continue
        name = str(index["name"])
        if not name.replace("_", "").isalnum():
            continue
        columns = [item["name"] for item in conn.execute(f"PRAGMA index_info('{name}')")]
        if columns == ["caller_id", "req_digest"]:
            return True
    return False


class Database:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._write = threading.RLock()
        self._seq = 0
        self._seq_lock = threading.Lock()

    def migrate(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._write:
            conn = self._connect()
            try:
                conn.executescript(SCHEMA)
                conn.commit()
                _drop_task_digest_unique(conn)
                _ensure_vlm_diagnostics(conn)
                conn.commit()
            finally:
                conn.close()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), timeout=5, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def write(self, fn: Callable[[sqlite3.Connection], Any]) -> Any:
        with self._write:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                result = fn(conn)
                conn.commit()
                return result
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def read(self, fn: Callable[[sqlite3.Connection], Any]) -> Any:
        conn = self._connect()
        try:
            return fn(conn)
        finally:
            conn.close()

    def next_seq(self) -> int:
        with self._seq_lock:
            self._seq += 1
            return self._seq


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def loads(text: str | None, default: Any) -> Any:
    if not text:
        return default
    return json.loads(text)
