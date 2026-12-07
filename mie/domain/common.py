from __future__ import annotations

import hashlib
import json
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np


# 左侧流程和最终结果 stages 共用这一份。顺序、ID、名称必须一起改。
STAGE_CATALOG = [
    {"stage_id": "RECEIVE", "name": "收图"},
    {"stage_id": "QUALITY", "name": "图片质量"},
    {"stage_id": "DETECT", "name": "标签检测"},
    {"stage_id": "CROP", "name": "标签裁剪"},
    {"stage_id": "OCR", "name": "OCR 识别"},
    {"stage_id": "EXTRACT", "name": "字段抽取"},
    {"stage_id": "PARSEQ", "name": "批次重读"},
    {"stage_id": "FIELD_VLM", "name": "字段补读"},
    {"stage_id": "STK_CODES", "name": "STK 读码"},
    {"stage_id": "PPR_CODES", "name": "PPR 读码"},
    {"stage_id": "VERIFY", "name": "订单核验"},
    {"stage_id": "FINALIZE", "name": "结果合并"},
]

STAGE_IDS = [item["stage_id"] for item in STAGE_CATALOG]

# 卡片依赖。SKIPPED 与 FAILED 在执行器里按节点类型分别视为终态。
STAGE_PREREQUISITES = {
    "RECEIVE": [],
    "QUALITY": ["RECEIVE"],
    "DETECT": ["QUALITY"],
    "CROP": ["DETECT"],
    "OCR": ["CROP"],
    "EXTRACT": ["OCR"],
    "PARSEQ": ["EXTRACT"],
    "FIELD_VLM": ["EXTRACT"],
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
    "PARSEQ": ["VERIFY", "FINALIZE"],
    "FIELD_VLM": ["VERIFY", "FINALIZE"],
    "STK_CODES": ["VERIFY", "FINALIZE"],
    "PPR_CODES": ["VERIFY", "FINALIZE"],
    "VERIFY": ["FINALIZE"],
    "FINALIZE": [],
}

# 展示顺序仍是 STAGE_IDS。执行时先补证，批次重读不挡字段补证。
RUN_ORDER = [
    "QUALITY",
    "DETECT",
    "CROP",
    "OCR",
    "EXTRACT",
    "FIELD_VLM",
    "PARSEQ",
    "STK_CODES",
    "PPR_CODES",
    "VERIFY",
    "FINALIZE",
]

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


def elapsed_ms(started: float) -> float:
    """perf_counter 间隔，保留毫秒小数。未运行的计时不要写成 0。"""
    return round((time.perf_counter() - started) * 1000.0, 3)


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
