from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

from mie.domain.common import freeze, utc_now

SCHEMA_VERSION = 1
_TMP_SUFFIX = ".json.tmp"


def _safe_name(task_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", task_id)
    return cleaned or "task"


def queue_filename(task_id: str, result_revision: int) -> str:
    return f"{_safe_name(task_id)}-r{int(result_revision)}.json"


class ResultQueue:
    """本机持久化待写结果队列。发布成功即正式文件可读，不依赖 SQLite。"""

    def __init__(self, data_dir: Path) -> None:
        self.root = Path(data_dir) / "pending-results"
        self.failed_dir = self.root / "failed"
        self._wake = threading.Event()
        self.root.mkdir(parents=True, exist_ok=True)
        self.failed_dir.mkdir(parents=True, exist_ok=True)

    def signal(self) -> None:
        self._wake.set()

    def wait_signal(self, timeout: float) -> bool:
        signaled = self._wake.wait(timeout)
        self._wake.clear()
        return signaled

    def publish(self, envelope: dict) -> Path:
        task_id = envelope["task_id"]
        revision = int(envelope["result_revision"])
        path = self.root / queue_filename(task_id, revision)
        if path.exists():
            existing = self.read_path(path)
            if existing and existing.get("claim_token") == envelope.get("claim_token"):
                return path
        data = json.dumps(freeze({**envelope, "schema_version": SCHEMA_VERSION, "published_at": envelope.get("published_at") or utc_now()}), ensure_ascii=False, indent=2).encode("utf-8")
        tmp = path.with_suffix(path.suffix + _TMP_SUFFIX)
        tmp.write_bytes(data)
        tmp.replace(path)
        self.signal()
        return path

    def read_path(self, path: Path) -> dict | None:
        if not path.exists() or path.name.endswith(_TMP_SUFFIX):
            return None
        try:
            body = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(body, dict) or int(body.get("schema_version") or 0) != SCHEMA_VERSION:
            return None
        return body

    def read_task(self, task_id: str, result_revision: int | None = None) -> dict | None:
        if result_revision is not None:
            return self.read_path(self.root / queue_filename(task_id, int(result_revision)))
        best: dict | None = None
        prefix = f"{_safe_name(task_id)}-r"
        for path in self.root.glob(f"{prefix}*.json"):
            if path.name.endswith(_TMP_SUFFIX):
                continue
            item = self.read_path(path)
            if item is None or item.get("task_id") != task_id:
                continue
            if best is None or int(item["result_revision"]) > int(best["result_revision"]):
                best = item
        return best

    def max_pending_revision(self, task_id: str) -> int | None:
        item = self.read_task(task_id)
        return None if item is None else int(item["result_revision"])

    def list_pending(self) -> list[Path]:
        paths = []
        for path in sorted(self.root.glob("*.json")):
            if path.name.endswith(_TMP_SUFFIX) or path.parent != self.root:
                continue
            paths.append(path)
        return paths

    def remove(self, path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass

    def move_failed(self, path: Path, reason: str) -> Path:
        target = self.failed_dir / path.name
        body = self.read_path(path)
        if body is not None:
            body["failed_reason"] = reason
            body["failed_at"] = utc_now()
            target.write_text(json.dumps(freeze(body), ensure_ascii=False, indent=2), encoding="utf-8")
            path.unlink(missing_ok=True)
            return target
        if path.exists():
            path.replace(target)
        return target

    def stats(self) -> dict[str, Any]:
        pending = self.list_pending()
        total_bytes = sum(p.stat().st_size for p in pending if p.exists())
        return {"count": len(pending), "bytes": total_bytes}