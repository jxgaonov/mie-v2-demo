"""用离线版式记录训练双头模型，并核对发布包。"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from mie.adapters.layout import manifest_problem
from mie.config import Settings
from mie.imaging.decode import load_bgr
from mie.imaging.geometry import apply_polygon
from mie.imaging.labels import build_visible_mask, refine_boundary, warp_safe_roi
from mie.recognition.layout import (
    PREPROCESS_VERSION,
    export_onnx,
    features,
    fit_heads,
    forward,
    init_weights,
    load_weights,
    rasterize,
    save_weights,
    sha256_file,
    sigmoid,
)


def fit_release(
    dataset: Path,
    out_dir: Path,
    images: Path,
    *,
    geometry_path: Path | None = None,
    max_false_admit: float | None = None,
    min_coverage: float | None = None,
    min_samples: int | None = None,
    seed: int = 20261204,
    steps: int = 40,
    lr: float = 0.4,
    release_id: str | None = None,
    onnx: bool = False,
) -> dict:
    records = _read_jsonl(Path(dataset) / "records.jsonl")
    geometry = json.loads(Path(geometry_path or Settings.from_env().geometry_profile).read_text(encoding="utf-8"))
    weights = init_weights(seed)
    prepared = []
    skipped = 0
    for record in records:
        roi = _roi(record, Path(images), geometry)
        if roi is None:
            skipped += 1
            continue
        image, polygons = roi
        label, ocr = rasterize(image, polygons)
        feat_a, feat_c = features(label, ocr, weights)
        prepared.append({
            "split": record.get("split") or "train",
            "a": record.get("layout_support"),
            "c": record.get("structure_complete"),
            "feat_a": feat_a,
            "feat_c": feat_c,
            "label": label,
            "ocr": ocr,
            "ocr_signature": record.get("ocr_signature"),
            "geometry_profile_version": record.get("geometry_profile_version"),
        })
    train_a = [(item["feat_a"], int(item["a"])) for item in prepared if item["split"] == "train" and item["a"] in (0, 1)]
    train_c = [(item["feat_c"], int(item["c"])) for item in prepared if item["split"] == "train" and item["c"] in (0, 1)]
    weights = fit_heads(train_a, train_c, weights, steps=steps, lr=lr, seed=seed)
    scored = []
    for item in prepared:
        logit_a, logit_c = forward(item["label"], item["ocr"], weights)
        scored.append({
            **{key: item[key] for key in ("split", "a", "c", "ocr_signature", "geometry_profile_version")},
            "sa": float(sigmoid(logit_a).reshape(-1)[0]),
            "sc": float(sigmoid(logit_c).reshape(-1)[0]),
        })
    flags = (max_false_admit, min_coverage, min_samples)
    calibration = None
    if all(flag is not None for flag in flags):
        validation = [item for item in scored if item["split"] == "val"]
        calibration = _calibrate(validation, float(max_false_admit), float(min_coverage), int(min_samples))
    signatures = sorted({item["ocr_signature"] for item in prepared if item.get("ocr_signature")})
    geometries = sorted({item["geometry_profile_version"] for item in prepared if item.get("geometry_profile_version")})
    enforce = bool(calibration) and bool(signatures) and bool(geometries)
    dataset_digest = hashlib.sha256((Path(dataset) / "records.jsonl").read_bytes()).hexdigest()
    report = {
        "seed": seed,
        "steps": steps,
        "lr": lr,
        "prepared": len(prepared),
        "skipped": skipped,
        "train_a": len(train_a),
        "train_c": len(train_c),
        "head_metrics": {
            "a": _head_metrics([item for item in scored if item["split"] == "val"], "a", "sa"),
            "c": _head_metrics([item for item in scored if item["split"] == "val"], "c", "sc"),
        },
        "test_metrics": {
            "a": _head_metrics([item for item in scored if item["split"] in {"test", "holdout"}], "a", "sa"),
            "c": _head_metrics([item for item in scored if item["split"] in {"test", "holdout"}], "c", "sc"),
        },
        "calibration": calibration,
        "enforce_allowed": enforce,
    }
    ref_a, ref_c = forward(*_reference_inputs(), weights)
    report["reference_logits"] = {"a": float(ref_a.reshape(-1)[0]), "c": float(ref_c.reshape(-1)[0])}
    report["onnx_exported"] = bool(onnx)
    calibration_digest = hashlib.sha256(json.dumps(report, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    manifest = {
        "schema_version": 1,
        "release_id": release_id or f"layout-{dataset_digest[:12]}",
        "model_sha256": "",
        "model_file": "layout.onnx" if onnx else "layout.npz",
        "preprocess_version": PREPROCESS_VERSION,
        "inputs": {"label_image": [1, 1, 128, 256], "ocr_map": [1, 1, 128, 256]},
        "outputs": {"layout_supported_logit": [1, 1], "structure_complete_logit": [1, 1]},
        "compatibility": {"ocr_signatures": signatures, "geometry_profile_versions": geometries},
        "thresholds": {"a": calibration["a"], "c": calibration["c"]} if enforce else None,
        "enforce_allowed": enforce,
        "dataset_digest": dataset_digest,
        "calibration_digest": calibration_digest,
        "seed": seed,
    }
    _publish(Path(out_dir), weights, manifest, report, onnx=onnx)
    return {"ok": True, "manifest": manifest, "report": report}


def verify_release(bundle: Path) -> dict:
    bundle = Path(bundle)
    manifest = json.loads((bundle / "layout.manifest.json").read_text(encoding="utf-8"))
    report = json.loads((bundle / "eval-report.json").read_text(encoding="utf-8"))
    model = bundle / (manifest.get("model_file") or "layout.npz")
    problem = manifest_problem(manifest, model)
    if problem:
        return {"ok": False, "reason": problem, "onnx_compared": False}
    expected = report.get("reference_logits") or {}
    label, ocr = _reference_inputs()
    if model.suffix.lower() == ".onnx":
        try:
            import onnxruntime as ort

            session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
            outputs = session.run(None, {"label_image": label, "ocr_map": ocr})
            onnx_a, onnx_c = float(np.asarray(outputs[0]).reshape(-1)[0]), float(np.asarray(outputs[1]).reshape(-1)[0])
        except Exception as exc:
            return {"ok": False, "reason": "ONNX_MISMATCH", "onnx_compared": False, "detail": str(exc)}
        if abs(onnx_a - float(expected.get("a"))) > 1e-4 or abs(onnx_c - float(expected.get("c"))) > 1e-4:
            return {"ok": False, "reason": "REFERENCE_MISMATCH", "onnx_compared": True}
        if not np.isfinite([onnx_a, onnx_c]).all():
            return {"ok": False, "reason": "LAYOUT_INFERENCE_FAILED", "onnx_compared": True}
        if not (bundle / "layout.npz").is_file():
            return {"ok": True, "reason": None, "onnx_compared": False, "enforce_allowed": bool(manifest.get("enforce_allowed"))}
        npz_a, npz_c = forward(label, ocr, load_weights(bundle / "layout.npz"))
        if abs(float(npz_a.reshape(-1)[0]) - onnx_a) > 1e-4 or abs(float(npz_c.reshape(-1)[0]) - onnx_c) > 1e-4:
            return {"ok": False, "reason": "ONNX_MISMATCH", "onnx_compared": True}
        return {"ok": True, "reason": None, "onnx_compared": True, "enforce_allowed": bool(manifest.get("enforce_allowed"))}
    weights = load_weights(model)
    logit_a, logit_c = forward(label, ocr, weights)
    if abs(float(logit_a.reshape(-1)[0]) - float(expected.get("a"))) > 1e-4:
        return {"ok": False, "reason": "REFERENCE_MISMATCH", "onnx_compared": False}
    if abs(float(logit_c.reshape(-1)[0]) - float(expected.get("c"))) > 1e-4:
        return {"ok": False, "reason": "REFERENCE_MISMATCH", "onnx_compared": False}
    if not np.isfinite(logit_a).all() or not np.isfinite(logit_c).all():
        return {"ok": False, "reason": "LAYOUT_INFERENCE_FAILED", "onnx_compared": False}
    compared = False
    onnx_path = bundle / "layout.onnx"
    if onnx_path.is_file():
        try:
            import onnxruntime as ort

            session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            outputs = session.run(None, {"label_image": label, "ocr_map": ocr})
            if abs(float(np.asarray(outputs[0]).reshape(-1)[0]) - float(logit_a.reshape(-1)[0])) > 1e-4:
                return {"ok": False, "reason": "ONNX_MISMATCH", "onnx_compared": True}
            if abs(float(np.asarray(outputs[1]).reshape(-1)[0]) - float(logit_c.reshape(-1)[0])) > 1e-4:
                return {"ok": False, "reason": "ONNX_MISMATCH", "onnx_compared": True}
            compared = True
        except Exception as exc:
            return {"ok": False, "reason": "ONNX_MISMATCH", "onnx_compared": False, "detail": str(exc)}
    return {"ok": True, "reason": None, "onnx_compared": compared, "enforce_allowed": bool(manifest.get("enforce_allowed"))}


def _publish(dest: Path, weights: dict, manifest: dict, report: dict, *, onnx: bool = False) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f"{dest.name}.partial"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        npz = tmp / "layout.npz"
        save_weights(npz, weights)
        model = npz
        if onnx:
            model = tmp / "layout.onnx"
            export_onnx(model, weights)
            _assert_onnx_matches(model, weights)
        manifest = dict(manifest)
        manifest["model_file"] = model.name
        manifest["model_sha256"] = sha256_file(model)
        (tmp / "layout.manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (tmp / "eval-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    if dest.exists():
        shutil.rmtree(dest)
    tmp.rename(dest)


def _assert_onnx_matches(model: Path, weights: dict) -> None:
    """发布前先用同一组输入核对 ONNX 与训练权重的分数，差超 1e-4 直接失败。"""
    import onnxruntime as ort

    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    names = {item.name for item in session.get_inputs()}
    if names != {"label_image", "ocr_map"}:
        raise RuntimeError(f"ONNX_INPUTS_UNEXPECTED {sorted(names)}")
    samples = [_reference_inputs()]
    blank = np.zeros((1, 1, 128, 256), np.float32)
    samples.append((blank, blank))
    for label, ocr in samples:
        outputs = session.run(None, {"label_image": label, "ocr_map": ocr})
        logit_a, logit_c = forward(label, ocr, weights)
        if abs(float(np.asarray(outputs[0]).reshape(-1)[0]) - float(logit_a.reshape(-1)[0])) > 1e-4:
            raise RuntimeError("ONNX_MISMATCH head_a")
        if abs(float(np.asarray(outputs[1]).reshape(-1)[0]) - float(logit_c.reshape(-1)[0])) > 1e-4:
            raise RuntimeError("ONNX_MISMATCH head_c")


def _roi(record: dict, images: Path, geometry: dict):
    path = _under(images, record.get("image_path") or "")
    if path is None:
        return None
    try:
        image = load_bgr(path)
    except Exception:
        return None
    polygon = record.get("polygon_raw") or []
    if len(polygon) < 3:
        return None
    height, width = image.shape[:2]
    refined = refine_boundary(image, polygon, geometry)
    outer = refined.get("polygon_raw") or polygon
    mask = build_visible_mask(width, height, outer, [], [])
    warped = warp_safe_roi(image, outer, mask, geometry)
    if warped.get("crop_status") != "READY":
        return None
    polygons = []
    size = warped.get("roi_size_px") or [1, 1]
    for block in record.get("blocks") or []:
        if not (block.get("text") or "").strip():
            continue
        poly = block.get("polygon_roi")
        if not poly and block.get("polygon_raw"):
            poly = apply_polygon(warped["raw_to_roi"], block["polygon_raw"])
        if not poly and block.get("region"):
            x1, y1, x2, y2 = block["region"]
            poly = [[x1 * size[0], y1 * size[1]], [x2 * size[0], y1 * size[1]], [x2 * size[0], y2 * size[1]], [x1 * size[0], y2 * size[1]]]
        if poly and len(poly) >= 3:
            polygons.append(poly)
    return warped["image"], polygons


def _calibrate(rows: list[dict], max_false: float, min_coverage: float, min_samples: int):
    labeled = [row for row in rows if row["a"] in (0, 1) and row["c"] in (0, 1)]
    if len(labeled) < min_samples:
        return None
    positives = [row for row in labeled if row["a"] == 1 and row["c"] == 1]
    negatives = [row for row in labeled if not (row["a"] == 1 and row["c"] == 1)]
    if not positives or not negatives:
        return None
    per_head_ready = all(_has_both(rows, key) for key in ("a", "c"))
    if not per_head_ready:
        return None
    best = None
    grid = [float(value) for value in np.linspace(0.05, 0.95, 19)]
    for threshold_a in grid:
        for threshold_c in grid:
            admitted = [row for row in labeled if row["sa"] >= threshold_a and row["sc"] >= threshold_c]
            true_n = sum(1 for row in admitted if row["a"] == 1 and row["c"] == 1)
            false_n = len(admitted) - true_n
            false_rate = false_n / len(negatives)
            recall = true_n / len(positives)
            if false_rate <= max_false and recall >= min_coverage:
                rank = (true_n, -false_rate, -threshold_a, -threshold_c)
                if best is None or rank > best[0]:
                    best = (rank, threshold_a, threshold_c, {"false_admit_rate": false_rate, "coverage": recall, "correct_admits": true_n})
    if best is None:
        return None
    return {"a": best[1], "c": best[2], **best[3]}


def _has_both(rows: list[dict], key: str) -> bool:
    labels = [row[key] for row in rows if row[key] in (0, 1)]
    return 0 in labels and 1 in labels


def _head_metrics(rows: list[dict], key: str, score_key: str) -> dict:
    labeled = [row for row in rows if row[key] in (0, 1)]
    positives = [row for row in labeled if row[key] == 1]
    negatives = [row for row in labeled if row[key] == 0]
    return {"positives": len(positives), "negatives": len(negatives), "labeled": len(labeled)}


def _reference_inputs():
    image = np.full((24, 40, 3), 180, np.uint8)
    return rasterize(image, [[[4, 4], [36, 4], [36, 20], [4, 20]]])


def _under(root: Path, rel: str) -> Path | None:
    text = (rel or "").replace("\\", "/").strip()
    if not text or text.startswith("/") or ".." in text.split("/"):
        return None
    path = (root / text).resolve()
    root = root.resolve()
    if path != root and root not in path.parents:
        return None
    return path if path.is_file() else None


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m mie.tools.layout_train")
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("fit")
    fit.add_argument("--dataset", required=True)
    fit.add_argument("--images", required=True)
    fit.add_argument("--out", required=True)
    fit.add_argument("--geometry", default="")
    fit.add_argument("--max-false-admit", type=float)
    fit.add_argument("--min-coverage", type=float)
    fit.add_argument("--min-samples", type=int)
    fit.add_argument("--seed", type=int, default=20261204)
    fit.add_argument("--steps", type=int, default=40, help="线性头训练步数")
    fit.add_argument("--lr", type=float, default=0.4, help="线性头学习率")
    fit.add_argument("--onnx", action="store_true", help="同时导出 layout.onnx，发布清单指向该模型")
    verify = sub.add_parser("verify-release")
    verify.add_argument("--bundle", required=True)
    args = parser.parse_args()
    if args.command == "fit":
        result = fit_release(
            Path(args.dataset),
            Path(args.out),
            Path(args.images),
            geometry_path=Path(args.geometry) if args.geometry else None,
            max_false_admit=args.max_false_admit,
            min_coverage=args.min_coverage,
            min_samples=args.min_samples,
            seed=args.seed,
            steps=args.steps,
            lr=args.lr,
            onnx=args.onnx,
        )
        print(json.dumps({"ok": True, "enforce_allowed": result["manifest"]["enforce_allowed"], "release_id": result["manifest"]["release_id"]}, ensure_ascii=False, indent=2))
        return
    result = verify_release(Path(args.bundle))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    sys.exit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
