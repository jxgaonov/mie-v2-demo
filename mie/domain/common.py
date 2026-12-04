from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np


STAGE_IDS = [
    "RECEIVE",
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
]

# 卡片依赖。SKIPPED 与 FAILED 在执行器里按节点类型分别视为终态。
STAGE_PREREQUISITES = {
    "RECEIVE": [],
    "QUALITY": ["RECEIVE"],
    "DETECT": ["QUALITY"],
    "CROP": ["DETECT"],
    "OCR": ["CROP"],
    "EXTRACT": ["OCR"],
    "PARSEQ": ["EXTRACT"],
    "FIELD_VLM": ["PARSEQ"],
    "STK_CODES": ["CROP"],
    "PPR_CODES": ["CROP"],
    "VERIFY": ["FIELD_VLM", "STK_CODES", "PPR_CODES"],
    "FINALIZE": ["VERIFY"],
}

# 重跑某节点时失效的后续节点。码支路与裁剪不随 OCR 失效。
DOWNSTREAM = {
    "RECEIVE": [s for s in STAGE_IDS if s != "RECEIVE"],
    "QUALITY": ["DETECT", "CROP", "OCR", "EXTRACT", "PARSEQ", "FIELD_VLM", "STK_CODES", "PPR_CODES", "VERIFY", "FINALIZE"],
    "DETECT": ["CROP", "OCR", "EXTRACT", "PARSEQ", "FIELD_VLM", "STK_CODES", "PPR_CODES", "VERIFY", "FINALIZE"],
    "CROP": ["OCR", "EXTRACT", "PARSEQ", "FIELD_VLM", "STK_CODES", "PPR_CODES", "VERIFY", "FINALIZE"],
    "OCR": ["EXTRACT", "PARSEQ", "FIELD_VLM", "VERIFY", "FINALIZE"],
    "EXTRACT": ["PARSEQ", "FIELD_VLM", "VERIFY", "FINALIZE"],
    "PARSEQ": ["FIELD_VLM", "VERIFY", "FINALIZE"],
    "FIELD_VLM": ["VERIFY", "FINALIZE"],
    "STK_CODES": ["VERIFY", "FINALIZE"],
    "PPR_CODES": ["VERIFY", "FINALIZE"],
    "VERIFY": ["FINALIZE"],
    "FINALIZE": [],
}

FIELD_KEYS = [
    "material_name",
    "batch_no",
    "production_date",
    "expiry_date",
    "net_weight",
    "supplier",
]

TERMINAL_STAGE = {"COMPLETED", "SKIPPED", "FAILED", "STALE"}
SUCCESS_STAGE = {"COMPLETED", "SKIPPED"}


class ApiError(Exception):
    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        details: dict | None = None,
        task_id: str | None = None,
        headers: dict | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.retryable = retryable
        self.details = details or {}
        self.task_id = task_id
        self.headers = headers or {}

    def body(self) -> dict:
        return {
            "error": {
                "code": self.code,
                "message": self.message,
                "retryable": self.retryable,
                "details": self.details,
            },
            "task_id": self.task_id,
        }


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def new_id() -> str:
    return str(uuid.uuid4())


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest_of(payload: dict) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def freeze(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): freeze(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [freeze(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return freeze(obj.tolist())
    if isinstance(obj, np.floating):
        value = float(obj)
        if not np.isfinite(value):
            return None
        return value
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, float):
        if not np.isfinite(obj):
            return None
        return obj
    return obj


def warning(code: str, message: str, **extra: Any) -> dict:
    item = {"code": code, "message": message, "retryable": False}
    for key, value in extra.items():
        if value is not None:
            item[key] = value
    return item
