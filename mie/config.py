from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent
RESOURCES = PACKAGE_ROOT / "resources"


def _flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return int(raw)


@dataclass
class Settings:
    """进程配置。任务创建后写入配置快照，后续改环境变量不影响已受理任务。"""

    project_root: Path = PROJECT_ROOT
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    db_path: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "mie.sqlite")
    assets_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "assets")
    detector_onnx: Path = field(default_factory=lambda: PROJECT_ROOT / "models" / "best.onnx")
    detector_manifest: Path = field(
        default_factory=lambda: PROJECT_ROOT / "models" / "best.manifest.json"
    )
    engine_mode: str = "auto"
    max_images: int = 4
    max_image_bytes: int = 6 * 1024 * 1024
    max_pixels: int = 12_000_000
    max_request_bytes: int = 32 * 1024 * 1024
    server_budget_ms: int = 1800
    demo_stage_budget_ms: int = 30_000
    demo_run_budget_ms: int = 120_000
    vlm_hard_limit_ms: int = 2000
    commit_reserve_ms: int = 70
    enable_vlm_crop: bool = False
    enable_vlm_fallback_server: bool = True
    enable_parseq: bool = True
    enable_supplier_role_scoring: bool = False
    ocr_first_max_pending: int = 8
    ocr_optional_max_pending: int = 4
    ocr_first_max_inflight_per_task: int = 2
    vlm_queue_max_pending: int = 4
    gpu_max_running: int = 1
    ocr_device: str = "cpu"
    vlm_device: str = "gpu"
    detect_device: str = "gpu"
    detector_device: str = "cpu"
    layout_device: str = "cpu"
    onnx_cuda_device_id: int = 0
    inline_runner: bool = False
    ocr_base_url: str = "http://192.168.2.33:8219"
    vlm_base_url: str = "http://192.168.2.33:11434"
    vlm_model: str = "qwen2.5vl:7b"
    host: str = "127.0.0.1"
    port: int = 8080
    caller_header: str = "X-Caller-Id"
    default_caller: str = "demo-pda"
    work_long_side: int = 960
    detect_input: int = 640
    detect_score: float = 0.25
    detect_max_candidates: int = 12
    prompt_version: str = "field-vlm-2026-12"
    ocr_strong_fallback: bool = True
    profile_version: str = "preparation-demo-1"
    resources_dir: Path = field(default_factory=lambda: RESOURCES)
    geometry_profile: Path = field(default_factory=lambda: RESOURCES / "geometry_profile.json")
    quality_profile: Path = field(default_factory=lambda: RESOURCES / "quality_profile.json")
    preparation_profile: Path = field(default_factory=lambda: RESOURCES / "preparation_demo.json")
    receiving_profile: Path = field(default_factory=lambda: RESOURCES / "receiving_demo.json")
    layout_mode: str = "off"
    layout_model: Path = field(default_factory=lambda: PROJECT_ROOT / "models" / "layout.onnx")
    layout_manifest: Path = field(default_factory=lambda: PROJECT_ROOT / "models" / "layout.manifest.json")
    layout_max_ms: int = 50
    ocr_signature: str = ""
    ocr_http_jpeg_quality: int = 85
    ocr_http_transport: str = "binary"
    uie_base_url: str = ""
    parseq_base_url: str = ""
    field_semantics: Path = field(default_factory=lambda: PROJECT_ROOT / "config" / "field_semantics.json")

    @classmethod
    def from_env(cls) -> Settings:
        root = Path(os.environ.get("MIE_DATA_DIR", PROJECT_ROOT / "data"))
        resources = Path(os.environ.get("MIE_RESOURCES_DIR", RESOURCES))
        layout_mode = os.environ.get("MIE_LAYOUT_MODE", "off").strip().lower()
        if layout_mode not in {"off", "shadow", "enforce"}:
            layout_mode = "off"
        ocr_http_transport = os.environ.get("MIE_OCR_HTTP_TRANSPORT", "binary").strip().lower()
        if ocr_http_transport not in {"binary", "json"}:
            ocr_http_transport = "binary"
        from mie.adapters.ort_session import onnx_device_mode_from_env

        detector_device = onnx_device_mode_from_env("MIE_DETECTOR_DEVICE", default="cpu")
        layout_device = onnx_device_mode_from_env("MIE_LAYOUT_DEVICE", default="cpu")
        return cls(
            data_dir=root,
            db_path=Path(os.environ.get("MIE_DB_PATH", root / "mie.sqlite")),
            assets_dir=Path(os.environ.get("MIE_ASSETS_DIR", root / "assets")),
            detector_onnx=Path(os.environ.get("MIE_DETECTOR_ONNX", PROJECT_ROOT / "models" / "best.onnx")),
            detector_manifest=Path(
                os.environ.get("MIE_DETECTOR_MANIFEST", PROJECT_ROOT / "models" / "best.manifest.json")
            ),
            engine_mode=os.environ.get("MIE_ENGINE_MODE", "auto"),
            max_images=_int("MIE_MAX_IMAGES", 4),
            server_budget_ms=_int("MIE_SERVER_BUDGET_MS", 1800),
            demo_stage_budget_ms=_int("MIE_STAGE_BUDGET_MS", 30_000),
            demo_run_budget_ms=_int("MIE_RUN_BUDGET_MS", 120_000),
            vlm_hard_limit_ms=_int("MIE_VLM_HARD_LIMIT_MS", 2000),
            commit_reserve_ms=_int("MIE_COMMIT_RESERVE_MS", 70),
            enable_vlm_crop=_flag("MIE_ENABLE_VLM_CROP", False),
            enable_vlm_fallback_server=_flag("MIE_ENABLE_VLM_FALLBACK", True),
            enable_parseq=_flag("MIE_ENABLE_PARSEQ", True),
            enable_supplier_role_scoring=_flag("MIE_ENABLE_ROLE_SCORING", False),
            ocr_first_max_pending=_int("MIE_OCR_FIRST_MAX_PENDING", 8),
            ocr_optional_max_pending=_int("MIE_OCR_OPTIONAL_MAX_PENDING", 4),
            ocr_first_max_inflight_per_task=_int("MIE_OCR_FIRST_INFLIGHT", 2),
            vlm_queue_max_pending=_int("MIE_VLM_QUEUE_MAX", 4),
            gpu_max_running=_int("MIE_GPU_MAX_RUNNING", 1),
            ocr_device=os.environ.get("MIE_OCR_DEVICE", "cpu"),
            inline_runner=_flag("MIE_INLINE_RUNNER", False),
            ocr_base_url=os.environ.get("MIE_OCR_BASE_URL", "http://192.168.2.33:8219"),
            vlm_base_url=os.environ.get("MIE_VLM_BASE_URL", "http://192.168.2.33:11434"),
            vlm_model=os.environ.get("MIE_VLM_MODEL", "qwen2.5vl:7b"),
            host=os.environ.get("MIE_HOST", "127.0.0.1"),
            port=_int("MIE_PORT", 8080),
            work_long_side=_int("MIE_WORK_LONG_SIDE", 960),
            detect_input=_int("MIE_DETECT_INPUT", 640),
            detect_score=float(os.environ.get("MIE_DETECT_SCORE", "0.25")),
            detect_max_candidates=_int("MIE_DETECT_MAX_CANDIDATES", 12),
            prompt_version=os.environ.get("MIE_PROMPT_VERSION", "field-vlm-2026-12"),
            ocr_strong_fallback=_flag("MIE_OCR_STRONG_FALLBACK", True),
            resources_dir=resources,
            geometry_profile=Path(os.environ.get("MIE_GEOMETRY_PROFILE", resources / "geometry_profile.json")),
            quality_profile=Path(os.environ.get("MIE_QUALITY_PROFILE", resources / "quality_profile.json")),
            preparation_profile=Path(os.environ.get("MIE_PREPARATION_PROFILE", resources / "preparation_demo.json")),
            receiving_profile=Path(os.environ.get("MIE_RECEIVING_PROFILE", resources / "receiving_demo.json")),
            layout_mode=layout_mode,
            layout_model=Path(os.environ.get("MIE_LAYOUT_MODEL", PROJECT_ROOT / "models" / "layout.onnx")),
            layout_manifest=Path(os.environ.get("MIE_LAYOUT_MANIFEST", PROJECT_ROOT / "models" / "layout.manifest.json")),
            layout_max_ms=_int("MIE_LAYOUT_MAX_MS", 50),
            ocr_signature=os.environ.get("MIE_OCR_SIGNATURE", ""),
            ocr_http_jpeg_quality=_int("MIE_OCR_HTTP_JPEG_QUALITY", 85),
            ocr_http_transport=ocr_http_transport,
            uie_base_url=os.environ.get("MIE_UIE_BASE_URL", ""),
            parseq_base_url=os.environ.get("MIE_PARSEQ_BASE_URL", ""),
            field_semantics=Path(os.environ.get("MIE_FIELD_SEMANTICS", PROJECT_ROOT / "config" / "field_semantics.json")),
            detector_device=detector_device,
            layout_device=layout_device,
            onnx_cuda_device_id=_int("MIE_ONNX_CUDA_DEVICE_ID", 0),
        )

    def detector_pair(self) -> tuple[Path, Path]:
        """ONNX 与清单成对使用。模型文件存在时，缺失清单不能再回退成两类默认。"""
        return self.detector_onnx, self.detector_manifest

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.assets_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        (self.data_dir / "tasks").mkdir(parents=True, exist_ok=True)
        (self.data_dir / "pending-results").mkdir(parents=True, exist_ok=True)
        (self.data_dir / "pending-results" / "failed").mkdir(parents=True, exist_ok=True)
