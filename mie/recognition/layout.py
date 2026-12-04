"""版式模型共用的栅格和双头前向。训练与线上必须走同一套实现。"""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np


PREPROCESS_VERSION = "layout-raster-v1"
INPUT_H = 128
INPUT_W = 256


def rasterize(roi_bgr: np.ndarray, polygons: list) -> tuple[np.ndarray, np.ndarray]:
    """灰度等比例居中到 128×256，空白填 0。OCR 多边形在同一栅格里填 1。"""
    if roi_bgr is None or getattr(roi_bgr, "size", 0) == 0:
        raise ValueError("empty roi")
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY) if roi_bgr.ndim == 3 else roi_bgr
    gray = gray.astype(np.float32)
    if float(gray.max(initial=0.0)) > 1.5:
        gray /= 255.0
    label = _letterbox(gray, nearest=False)
    mask = np.zeros(gray.shape[:2], np.uint8)
    for poly in polygons or []:
        pts = np.asarray(poly, np.float32)
        if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] < 2:
            continue
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
    ocr = _letterbox(mask.astype(np.float32), nearest=True)
    ocr = (ocr > 0.5).astype(np.float32)
    return (
        np.ascontiguousarray(label.reshape(1, 1, INPUT_H, INPUT_W), dtype=np.float32),
        np.ascontiguousarray(ocr.reshape(1, 1, INPUT_H, INPUT_W), dtype=np.float32),
    )


def _letterbox(image: np.ndarray, *, nearest: bool) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(INPUT_W / max(width, 1), INPUT_H / max(height, 1))
    resized_w = max(1, int(round(width * scale)))
    resized_h = max(1, int(round(height * scale)))
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_AREA
    resized = cv2.resize(image, (resized_w, resized_h), interpolation=interp).astype(np.float32)
    canvas = np.zeros((INPUT_H, INPUT_W), np.float32)
    left = (INPUT_W - resized_w) // 2
    top = (INPUT_H - resized_h) // 2
    canvas[top : top + resized_h, left : left + resized_w] = resized
    return canvas


def init_weights(seed: int) -> dict:
    rng = np.random.default_rng(seed)

    def conv(cin: int, cout: int) -> tuple[np.ndarray, np.ndarray]:
        weight = rng.normal(0, np.sqrt(2 / (cin * 9)), size=(cout, cin, 3, 3)).astype(np.float32)
        bias = np.zeros(cout, np.float32)
        return weight, bias

    def branch(cin: int) -> dict:
        w1, b1 = conv(cin, 4)
        w2, b2 = conv(4, 8)
        w3, b3 = conv(8, 8)
        return {"w1": w1, "b1": b1, "w2": w2, "b2": b2, "w3": w3, "b3": b3}

    return {
        "image": branch(1),
        "ocr": branch(1),
        "head_a": rng.normal(0, 0.01, size=(256, 1)).astype(np.float32),
        "bias_a": np.zeros(1, np.float32),
        "head_c": rng.normal(0, 0.01, size=(512, 1)).astype(np.float32),
        "bias_c": np.zeros(1, np.float32),
    }


def save_weights(path: Path, weights: dict) -> None:
    arrays = {}
    for branch in ("image", "ocr"):
        for key, value in weights[branch].items():
            arrays[f"{branch}_{key}"] = value
    arrays["head_a"] = weights["head_a"]
    arrays["bias_a"] = weights["bias_a"]
    arrays["head_c"] = weights["head_c"]
    arrays["bias_c"] = weights["bias_c"]
    np.savez(path, **arrays)


def load_weights(path: Path) -> dict:
    data = np.load(path)

    def branch(name: str) -> dict:
        return {key: data[f"{name}_{key}"] for key in ("w1", "b1", "w2", "b2", "w3", "b3")}

    return {
        "image": branch("image"),
        "ocr": branch("ocr"),
        "head_a": data["head_a"],
        "bias_a": data["bias_a"],
        "head_c": data["head_c"],
        "bias_c": data["bias_c"],
    }


def forward(label: np.ndarray, ocr: np.ndarray, weights: dict) -> tuple[np.ndarray, np.ndarray]:
    image = _branch(label, weights["image"]).reshape(1, -1)
    text = _branch(ocr, weights["ocr"]).reshape(1, -1)
    logit_a = image @ weights["head_a"] + weights["bias_a"]
    fused = np.concatenate([image, text], axis=1)
    logit_c = fused @ weights["head_c"] + weights["bias_c"]
    return logit_a.reshape(1, 1).astype(np.float32), logit_c.reshape(1, 1).astype(np.float32)


def features(label: np.ndarray, ocr: np.ndarray, weights: dict) -> tuple[np.ndarray, np.ndarray]:
    image = _branch(label, weights["image"]).reshape(-1).astype(np.float32)
    text = _branch(ocr, weights["ocr"]).reshape(-1).astype(np.float32)
    return image, np.concatenate([image, text]).astype(np.float32)


def fit_heads(pairs_a: list[tuple[np.ndarray, int]], pairs_c: list[tuple[np.ndarray, int]], weights: dict, *, steps: int, lr: float, seed: int) -> dict:
    fitted = {
        "image": weights["image"],
        "ocr": weights["ocr"],
        "head_a": weights["head_a"],
        "bias_a": weights["bias_a"],
        "head_c": weights["head_c"],
        "bias_c": weights["bias_c"],
    }
    fitted["head_a"], fitted["bias_a"] = _fit_linear(pairs_a, 256, steps, lr, seed)
    fitted["head_c"], fitted["bias_c"] = _fit_linear(pairs_c, 512, steps, lr, seed + 1)
    return fitted


def sigmoid(value: np.ndarray | float) -> np.ndarray:
    clipped = np.clip(np.asarray(value, np.float32), -20, 20)
    return 1.0 / (1.0 + np.exp(-clipped))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _branch(tensor: np.ndarray, pack: dict) -> np.ndarray:
    value = _conv_s2(tensor, pack["w1"], pack["b1"])
    value = _conv_s2(value, pack["w2"], pack["b2"])
    value = _conv_s2(value, pack["w3"], pack["b3"])
    return _pool(value)


def _conv_s2(tensor: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    padded = np.pad(tensor, ((0, 0), (0, 0), (1, 1), (1, 1)))
    count, _cin, height, width = tensor.shape
    out_h, out_w = height // 2, width // 2
    patches = np.stack(
        [padded[:, :, ky : ky + out_h * 2 : 2, kx : kx + out_w * 2 : 2] for ky in range(3) for kx in range(3)],
        axis=2,
    )
    columns = np.moveaxis(patches, (1, 2), (-2, -1)).reshape(count, out_h, out_w, -1)
    mixed = columns @ weight.reshape(weight.shape[0], -1).T
    mixed = np.maximum(mixed + bias.reshape(1, 1, 1, -1), 0)
    return np.moveaxis(mixed, -1, 1).astype(np.float32)


def _pool(tensor: np.ndarray) -> np.ndarray:
    count, channels, height, width = tensor.shape
    grouped = tensor.reshape(count, channels, 4, height // 4, 8, width // 8)
    return grouped.mean(axis=(3, 5)).astype(np.float32)


def _fit_linear(pairs: list[tuple[np.ndarray, int]], dim: int, steps: int, lr: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    weight = rng.normal(0, 0.01, size=(dim, 1)).astype(np.float32)
    bias = np.zeros(1, np.float32)
    if not pairs:
        return weight, bias
    features_x = np.stack([item[0] for item in pairs]).astype(np.float32)
    target = np.asarray([item[1] for item in pairs], np.float32).reshape(-1, 1)
    for _ in range(max(1, steps)):
        logit = features_x @ weight + bias
        prob = 1.0 / (1.0 + np.exp(-np.clip(logit, -20, 20)))
        grad = (prob - target) / len(target)
        weight = weight - lr * (features_x.T @ grad)
        bias = bias - lr * grad.sum(axis=0)
    return weight.astype(np.float32), bias.reshape(1).astype(np.float32)
