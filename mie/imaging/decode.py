from __future__ import annotations

import base64
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from mie.domain.common import ApiError, sha256_bytes
from mie.imaging.geometry import exif_matrix


JPEG = b"\xff\xd8\xff"
PNG = b"\x89PNG\r\n\x1a\n"


def strict_b64decode(value: str) -> bytes:
    if not isinstance(value, str) or not value.strip():
        raise ApiError(400, "INVALID_REQUEST", "图片 Base64 为空")
    compact = "".join(value.split())
    try:
        return base64.b64decode(compact, validate=True)
    except Exception as exc:
        raise ApiError(400, "IMAGE_DECODE_FAILED", "Base64 无法严格解码", details={"reason": str(exc)}) from exc


def sniff_mime(data: bytes) -> str:
    if data.startswith(PNG):
        return "image/png"
    if data.startswith(JPEG):
        return "image/jpeg"
    return ""


def decode_image(data: bytes, *, max_bytes: int, max_pixels: int, image_index: int) -> dict:
    if len(data) > max_bytes:
        raise ApiError(
            413,
            "IMAGE_LIMIT_EXCEEDED",
            "单图超过解码字节上限",
            details={"image_index": image_index, "limit_bytes": max_bytes, "actual_bytes": len(data)},
        )
    mime = sniff_mime(data)
    if not mime:
        raise ApiError(
            415,
            "UNSUPPORTED_IMAGE_TYPE",
            "仅支持 JPEG 与 PNG",
            details={"image_index": image_index},
        )
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            orientation = 1
            try:
                orientation = int(im.getexif().get(274, 1) or 1)
            except Exception:
                orientation = 1
            width, height = im.size
            if width * height > max_pixels:
                raise ApiError(
                    413,
                    "IMAGE_LIMIT_EXCEEDED",
                    "单图像素超过上限",
                    details={"image_index": image_index, "width": width, "height": height, "limit_pixels": max_pixels},
                )
            matrix, raw_w, raw_h = exif_matrix(orientation, width, height)
            normalized = ImageOps.exif_transpose(im)
            if normalized.mode not in ("RGB", "L"):
                normalized = normalized.convert("RGB")
            else:
                normalized = normalized.convert("RGB")
            rgb = np.array(normalized)
    except ApiError:
        raise
    except Exception as exc:
        raise ApiError(
            400,
            "IMAGE_DECODE_FAILED",
            "图像头或像素无法展开",
            details={"image_index": image_index, "reason": str(exc)},
        ) from exc
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return {
        "mime": mime,
        "encoded_size": len(data),
        "sha256": sha256_bytes(data),
        "exif_orientation": orientation,
        "encoded_width": width,
        "encoded_height": height,
        "width": int(bgr.shape[1]),
        "height": int(bgr.shape[0]),
        "encoded_to_raw": matrix,
        "raw_size_expected": [raw_w, raw_h],
        "bgr": bgr,
    }


def bgr_to_png(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise ApiError(500, "SERVICE_UNAVAILABLE", "PNG 编码失败", retryable=True)
    return buf.tobytes()


def load_bgr(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ApiError(500, "SERVICE_UNAVAILABLE", "资产无法解码", details={"path": path.name})
    return image


def save_png(path: Path, bgr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise ApiError(500, "SERVICE_UNAVAILABLE", "写入图像失败", retryable=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(buf.tobytes())
    tmp.replace(path)
