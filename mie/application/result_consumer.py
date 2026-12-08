from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

from mie.persistence.result_queue import ResultQueue

_logger = logging.getLogger(__name__)


class ResultConsumer:
    def __init__(self, repo, queue: ResultQueue, *, poll_s: float = 0.5, max_backoff_s: float = 30.0) -> None:
        self.repo = repo
        self.queue = queue
        self.poll_s = poll_s
        self.max_backoff_s = max_backoff_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._failures: dict[str, int] = {}

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="result-consumer", daemon=True)
        self._thread.start()

    def stop(self, grace_s: float = 5.0) -> None:
        self._stop.set()
        self.queue.signal()
        if self._thread:
            self._thread.join(timeout=grace_s)

    def _loop(self) -> None:
        while not self._stop.is_set():
            worked = self.drain_once()
            timeout = self.poll_s if worked else self.poll_s
            self.queue.wait_signal(timeout)

    def drain_once(self) -> bool:
        worked = False
        for path in self.queue.list_pending():
            if self._stop.is_set():
                break
            worked = True
            envelope = self.queue.read_path(path)
            if envelope is None:
                continue
            key = path.name
            try:
                outcome = self.repo.commit_final_result(envelope)
                if outcome in {"committed", "already"}:
                    self.queue.remove(path)
                    self._failures.pop(key, None)
                elif outcome == "stale":
                    self.queue.remove(path)
                    self._failures.pop(key, None)
                else:
                    self._backoff(path, "rejected")
            except Exception as exc:
                _logger.exception("result commit failed for %s", path.name)
                self._backoff(path, str(exc))
        return worked

    def _backoff(self, path: Path, reason: str) -> None:
        key = path.name
        attempt = self._failures.get(key, 0) + 1
        self._failures[key] = attempt
        if attempt >= 8:
            self.queue.move_failed(path, reason)
            self._failures.pop(key, None)
            return
        time.sleep(min(self.max_backoff_s, 0.2 * (2 ** min(attempt, 6))))