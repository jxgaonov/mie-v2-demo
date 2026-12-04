"""把已复核的 X-AnyLabeling 样本导出成检测集，并在本机训练 YOLO。

默认使用三类：supplier=0、stk=1、ppr=2。训练产物写到 models/detect/<profile>/，
不覆盖现有 models/best.onnx。确认要给演示服务使用时再加 --install。

图片目录和样本表必须显式传入，脚本不再内置样例批次。

示例：
  py -3.11 scripts/train_detect.py --images <图片目录> --meta <sample_meta.csv> --export-only
  py -3.11 scripts/train_detect.py --images <图片目录> --meta <sample_meta.csv> --epochs 30 --device cpu
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mie.tools.annotations import export_samples  # noqa: E402
from mie.tools.dataset import CLASS_PROFILES  # noqa: E402
from mie.tools.xany import import_xany  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="导出检测集并在本机训练 YOLO")
    parser.add_argument("--images", type=Path, required=True, help="底图目录")
    parser.add_argument("--annotations", type=Path, default=None, help="默认与图片目录相同，JSON 放在图片旁边")
    parser.add_argument("--meta", type=Path, required=True, help="样本元数据 CSV")
    parser.add_argument("--samples", type=Path, default=ROOT / "data" / "samples.jsonl")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--class-profile", choices=sorted(CLASS_PROFILES), default="three-role")
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--project", type=Path, default=ROOT / "runs" / "detect")
    parser.add_argument("--name", default=None)
    parser.add_argument("--export-only", action="store_true", help="只导出检测集，不训练")
    parser.add_argument("--install", action="store_true", help="把 onnx 和清单装到 models/best.onnx")
    args = parser.parse_args()

    images = args.images.resolve()
    annotations = (args.annotations or args.images).resolve()
    dataset = (args.dataset or (ROOT / "data" / "detect" / args.class_profile)).resolve()
    names = CLASS_PROFILES[args.class_profile]["names"]
    run_name = args.name or args.class_profile

    report = import_xany(
        images,
        annotations,
        args.samples,
        meta_path=args.meta,
    )
    if not report["ok"]:
        _fail("导入未通过", report.get("blocking") or report.get("review") or [])
    print(f"导入 {report['sample_count']} 个样本 -> {args.samples}")

    exported = export_samples(
        args.samples,
        "detect",
        dataset,
        class_profile=args.class_profile,
        images=images,
    )
    if not exported["ok"]:
        _fail("检测集导出未通过", exported.get("errors") or [])
    _require_splits(dataset)
    yaml_path = _absolute_yaml(dataset, names)
    print(f"检测集 {exported['exported']} 张，排除 {exported['excluded']} 张 -> {dataset}")
    if args.export_only:
        return

    try:
        from ultralytics import YOLO
    except ImportError:
        print("未安装 ultralytics。检测集已导出，安装后可去掉 --export-only 再训练：")
        print("  py -3.11 -m pip install ultralytics")
        sys.exit(2)

    model = YOLO(args.weights)
    trained = model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(args.project),
        name=run_name,
        exist_ok=True,
        workers=0,
    )
    best = Path(trained.save_dir) / "weights" / "best.pt"
    if not best.is_file():
        sys.exit(f"训练结束但没有找到 {best}")
    onnx_src = Path(YOLO(str(best)).export(format="onnx", imgsz=args.imgsz, opset=12))
    dest_dir = ROOT / "models" / "detect" / args.class_profile
    dest_dir.mkdir(parents=True, exist_ok=True)
    onnx_dest = dest_dir / "best.onnx"
    shutil.copy2(onnx_src, onnx_dest)
    manifest = _manifest(args.class_profile, names, args.imgsz)
    manifest["model_sha256"] = hashlib.sha256(onnx_dest.read_bytes()).hexdigest()
    manifest_path = dest_dir / "best.manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"模型 {onnx_dest}")
    print(f"清单 {manifest_path}")
    if args.install:
        shutil.copy2(onnx_dest, ROOT / "models" / "best.onnx")
        shutil.copy2(manifest_path, ROOT / "models" / "best.manifest.json")
        print("已安装到 models/best.onnx")
    print("启动演示前设置：")
    print(f"  $env:MIE_DETECTOR_ONNX=\"{onnx_dest}\"")
    print(f"  $env:MIE_DETECTOR_MANIFEST=\"{manifest_path}\"")
    if args.imgsz != 640:
        print(f"  $env:MIE_DETECT_INPUT=\"{args.imgsz}\"")


def _require_splits(dataset: Path) -> None:
    missing = []
    for split in ("train", "val"):
        images = list((dataset / "images" / split).glob("*"))
        images = [item for item in images if item.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}]
        if not images:
            missing.append(split)
    if missing:
        sys.exit(f"检测集缺少 {', '.join(missing)} 图片。审核表里要有对应 split，且样本为 APPROVED。")


def _absolute_yaml(dataset: Path, names: list[str]) -> Path:
    lines = [
        f"path: {dataset.as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
    ]
    lines.extend(f"  {index}: {name}" for index, name in enumerate(names))
    path = dataset / "data.yaml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _manifest(profile: str, names: list[str], imgsz: int) -> dict:
    return {
        "model_id": f"detect-{profile}",
        "file": "best.onnx",
        "input_size": imgsz,
        "color_space": "RGB",
        "layout": "NCHW",
        "letterbox": True,
        "normalized": True,
        "pad_value": 114,
        "score_threshold": 0.25,
        "iou_threshold": 0.5,
        "max_candidates": 12,
        "embedded_nms": False,
        "box_format": "cxcywh",
        "output_coord": "model_cxcywh",
        "classes": names,
    }


def _fail(title: str, rows: list) -> None:
    print(title)
    for item in rows[:12]:
        print(f"  {item.get('code')}: {item.get('message')}")
    sys.exit(1)


if __name__ == "__main__":
    main()
