"""ONNX Runtime 会话创建：设备模式、启动回退与初始化诊断。"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

_logger = logging.getLogger(__name__)

VALID_DEVICE_MODES = frozenset({"cpu", "cuda"})

FALLBACK_CUDA_PROVIDER_UNAVAILABLE = "cuda_provider_unavailable"
FALLBACK_CUDA_SESSION_INIT_FAILED = "cuda_session_init_failed"
FALLBACK_CUDA_SESSION_CPU_ONLY = "cuda_session_cpu_only"
FALLBACK_CUDA_WARMUP_FAILED = "cuda_warmup_failed"


class OnnxContractError(Exception):
    """预热或契约校验失败；不应归因于 CUDA 并触发设备回退。"""


class OnnxSessionOpenError(Exception):
    def __init__(self, message: str, *, step: str | None = None) -> None:
        super().__init__(message)
        self.step = step


@dataclass(frozen=True)
class OnnxSessionOpenResult:
    session: Any
    model_kind: str
    requested_device: str
    providers: tuple[str, ...]
    ort_version: str
    cuda_device_id: int | None
    fallback_reason: str | None
    failed_step: str | None = None


def parse_onnx_device_mode(raw: str | None, *, env_name: str, default: str = "cpu") -> str:
    if raw is None or raw == "":
        return default
    value = raw.strip().lower()
    if value not in VALID_DEVICE_MODES:
        raise ValueError(f"环境变量 {env_name} 无效：只能是 cpu 或 cuda，当前为 {raw!r}")
    return value


def onnx_device_mode_from_env(name: str, *, default: str = "cpu") -> str:
    import os

    return parse_onnx_device_mode(os.environ.get(name), env_name=name, default=default)


def layout_session_options():
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return options


def open_onnx_inference_session(
    model_path: Path | str,
    *,
    device_mode: str,
    cuda_device_id: int,
    sess_options: Any,
    model_kind: str,
    warmup: Callable[[Any], None] | None = None,
) -> OnnxSessionOpenResult:
    """按设备模式打开会话；CUDA 路径在 EP 缺失、构建、仅 CPU 或预热失败时最多回退一次 CPU。"""
    import onnxruntime as ort

    mode = (device_mode or "cpu").strip().lower()
    if mode not in VALID_DEVICE_MODES:
        raise ValueError(f"device_mode 无效：{device_mode!r}")

    ort_version = str(getattr(ort, "__version__", "unknown"))
    path = Path(model_path)
    cuda_id = int(cuda_device_id)

    if mode == "cpu":
        session = _create_session(ort, path, sess_options, ["CPUExecutionProvider"])
        _run_warmup(session, warmup)
        providers = tuple(session.get_providers())
        return OnnxSessionOpenResult(
            session=session,
            model_kind=model_kind,
            requested_device="cpu",
            providers=providers,
            ort_version=ort_version,
            cuda_device_id=None,
            fallback_reason=None,
        )

    available = list(ort.get_available_providers())
    cuda_providers = _cuda_provider_stack(cuda_id)
    last_step = "cuda_session_create"
    init_error: str | None = None

    if "CUDAExecutionProvider" not in available:
        last_step = "cuda_provider_check"
        session = _create_session(ort, path, sess_options, ["CPUExecutionProvider"])
        _run_warmup(session, warmup)
        return OnnxSessionOpenResult(
            session=session,
            model_kind=model_kind,
            requested_device="cuda",
            providers=tuple(session.get_providers()),
            ort_version=ort_version,
            cuda_device_id=cuda_id,
            fallback_reason=FALLBACK_CUDA_PROVIDER_UNAVAILABLE,
            failed_step=last_step,
        )

    session, fallback, step, err = _try_cuda_session(ort, path, sess_options, cuda_providers, warmup)
    if session is not None:
        return OnnxSessionOpenResult(
            session=session,
            model_kind=model_kind,
            requested_device="cuda",
            providers=tuple(session.get_providers()),
            ort_version=ort_version,
            cuda_device_id=cuda_id,
            fallback_reason=fallback,
            failed_step=step,
        )

    init_error = err
    last_step = step or "cuda_session_create"
    try:
        session = _create_session(ort, path, sess_options, ["CPUExecutionProvider"])
        _run_warmup(session, warmup)
    except OnnxContractError:
        raise
    except Exception as exc:
        detail = init_error or str(exc)
        raise OnnxSessionOpenError(
            f"CUDA 与 CPU 会话均无法完成初始化: {detail}; CPU 重试: {exc}",
            step=last_step,
        ) from exc

    reason = FALLBACK_CUDA_SESSION_INIT_FAILED
    if fallback == FALLBACK_CUDA_WARMUP_FAILED:
        reason = FALLBACK_CUDA_WARMUP_FAILED
    elif fallback == FALLBACK_CUDA_SESSION_CPU_ONLY:
        reason = FALLBACK_CUDA_SESSION_CPU_ONLY
    return OnnxSessionOpenResult(
        session=session,
        model_kind=model_kind,
        requested_device="cuda",
        providers=tuple(session.get_providers()),
        ort_version=ort_version,
        cuda_device_id=cuda_id,
        fallback_reason=reason,
        failed_step=last_step,
    )


def log_onnx_session_ready(result: OnnxSessionOpenResult) -> None:
    cuda_note = ""
    if result.requested_device == "cuda" and result.cuda_device_id is not None:
        uses_cuda = "CUDAExecutionProvider" in result.providers
        cuda_note = f" cuda_device_id={result.cuda_device_id} cuda_active={uses_cuda}"
    downgrade = result.fallback_reason or ""
    step = f" step={result.failed_step}" if result.failed_step else ""
    _logger.info(
        "onnx_session_ready kind=%s requested=%s providers=%s ort=%s downgrade=%s%s%s",
        result.model_kind,
        result.requested_device,
        list(result.providers),
        result.ort_version,
        downgrade,
        cuda_note,
        step,
    )


def _cuda_provider_stack(device_id: int) -> list:
    return [
        ("CUDAExecutionProvider", {"device_id": device_id}),
        "CPUExecutionProvider",
    ]


def _create_session(ort, path: Path, sess_options: Any, providers: list) -> Any:
    session = ort.InferenceSession(str(path), sess_options=sess_options, providers=providers)
    _disable_run_fallback(session)
    return session


def _disable_run_fallback(session: Any) -> None:
    disable = getattr(session, "disable_fallback", None)
    if callable(disable):
        try:
            disable()
        except Exception:
            pass


def _session_uses_cuda(session: Any) -> bool:
    try:
        return "CUDAExecutionProvider" in session.get_providers()
    except Exception:
        return False


def _try_cuda_session(ort, path: Path, sess_options: Any, cuda_providers: list, warmup):
    fallback_reason: str | None = None
    failed_step: str | None = None
    init_error: str | None = None
    try:
        session = _create_session(ort, path, sess_options, cuda_providers)
    except OnnxContractError:
        raise
    except Exception as exc:
        return None, None, "cuda_session_create", str(exc)

    if not _session_uses_cuda(session):
        fallback_reason = FALLBACK_CUDA_SESSION_CPU_ONLY
        failed_step = "cuda_session_providers"
        try:
            _run_warmup(session, warmup)
        except OnnxContractError:
            raise
        except Exception as exc:
            init_error = str(exc)
            return None, FALLBACK_CUDA_WARMUP_FAILED, "cuda_warmup", init_error
        return session, fallback_reason, failed_step, None

    try:
        _run_warmup(session, warmup)
    except OnnxContractError:
        raise
    except Exception as exc:
        init_error = str(exc)
        return None, FALLBACK_CUDA_WARMUP_FAILED, "cuda_warmup", init_error

    return session, fallback_reason, failed_step, None


def _run_warmup(session: Any, warmup: Callable[[Any], None] | None) -> None:
    if warmup is None:
        return
    try:
        warmup(session)
    except OnnxContractError:
        raise
    except Exception as exc:
        if _is_contract_failure(exc):
            raise
        raise


def _is_contract_failure(exc: BaseException) -> bool:
    code = getattr(exc, "code", None)
    if not isinstance(code, str):
        return False
    if code.startswith("DETECTOR_") and code not in {"DETECTOR_INIT_FAILED"}:
        return True
    if code.startswith("LAYOUT_"):
        return True
    return False