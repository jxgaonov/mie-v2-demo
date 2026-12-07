from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mie.imaging.geometry import point_in_polygon, polygon_inside_image, self_intersects
from mie.tools.dataset import (
    CLASS_PROFILES,
    assign_splits,
    export_detect,
    export_eval,
    export_layout,
    export_uie,
    replay_ocr,
)
from mie.tools.xany import import_xany


ROLES = {"supplier": 0, "stk": 1, "ppr": 2}
_COVERAGE_KEYS = {"detect", "fields", "codes"}
_COVERAGE_VALUES = {"COMPLETE", "PARTIAL", "ABSENT", "NOT_ANNOTATED"}
_SPLITS = {"train", "val", "test", "holdout"}
_READABILITY = {"READABLE", "UNREADABLE", "ABSENT", "ROLE_UNCERTAIN", "NOT_ANNOTATED", "AMBIGUOUS"}


def validate_samples(path: Path) -> list[dict]:
    return validate_loaded(_read_jsonl(path))


def validate_loaded(samples: list[dict]) -> list[dict]:
    errors = []
    seen_ids = set()
    usable = []
    for sample in samples:
        sid = sample.get("sample_id") or "<missing>"
        if not isinstance(sample.get("sample_id"), str) or not sample.get("sample_id"):
            errors.append(_err(sid, None, "BAD_SAMPLE_ID", "缺少样本编号"))
        elif sid in seen_ids:
            errors.append(_err(sid, None, "DUPLICATE_SAMPLE_ID", "样本编号重复"))
        else:
            seen_ids.add(sid)
            usable.append(sample)
        version = sample.get("schema_version")
        if version not in (None, 1):
            errors.append(_err(sid, None, "BAD_VERSION", "不支持的样本版本"))
        image = sample.get("image") or {}
        rel = image.get("path") or ""
        if rel and _unsafe_rel(str(rel)):
            errors.append(_err(sid, None, "PATH_ESCAPE", "图片路径越出数据集根目录"))
        width = image.get("width")
        height = image.get("height")
        sha = image.get("sha256") or ""
        if len(sha) != 64 or any(ch not in "0123456789abcdef" for ch in sha):
            errors.append(_err(sid, None, "BAD_SHA256", "图像 SHA-256 不合法"))
        coverage = sample.get("annotation_coverage")
        if coverage is not None:
            if not isinstance(coverage, dict) or any(key not in _COVERAGE_KEYS or value not in _COVERAGE_VALUES for key, value in coverage.items()):
                errors.append(_err(sid, None, "BAD_COVERAGE", "标注覆盖状态不合法"))
        split = sample.get("split")
        if split is not None and split not in _SPLITS:
            errors.append(_err(sid, None, "BAD_SPLIT", "数据划分不合法"))
        if not isinstance(width, int) or not isinstance(height, int) or isinstance(width, bool) or isinstance(height, bool):
            errors.append(_err(sid, None, "BAD_SIZE", "缺少图像宽高"))
            continue
        instance_ids = set()
        for inst in sample.get("instances") or []:
            iid = inst.get("instance_id")
            if iid in instance_ids:
                errors.append(_err(sid, iid, "DUPLICATE_INSTANCE", "实例编号重复"))
            instance_ids.add(iid)
            for name in ("visible_regions", "occluded_regions", "ambiguous_regions"):
                for region in inst.get(name) or []:
                    outer = region.get("outer") or []
                    if self_intersects(outer) or not polygon_inside_image(outer, width, height):
                        errors.append(_err(sid, iid, "BAD_POLYGON", f"{name} 越界或自交"))
                    for hole in region.get("holes") or []:
                        if not hole or not all(point_in_polygon(p[0], p[1], outer) for p in hole):
                            errors.append(_err(sid, iid, "BAD_HOLE", "内洞不在外轮廓内"))
            blocks = {block["block_id"]: block for block in inst.get("blocks") or []}
            if len(blocks) != len(inst.get("blocks") or []):
                errors.append(_err(sid, iid, "DUPLICATE_BLOCK", "文字块编号重复"))
            for block in inst.get("blocks") or []:
                poly = block.get("polygon_raw") or []
                if poly and (self_intersects(poly) or not polygon_inside_image(poly, width, height)):
                    errors.append(_err(sid, iid, "BAD_POLYGON", "文字块越界或自交"))
            for anchor in inst.get("anchors") or []:
                if anchor.get("block_id") not in blocks:
                    errors.append(_err(sid, iid, "BAD_ANCHOR", f"锚点 {anchor.get('key')} 没有对应文字块"))
            for field in inst.get("fields") or []:
                readability = field.get("readability")
                if readability is not None and readability not in _READABILITY:
                    errors.append(_err(sid, iid, "BAD_FIELD", f"字段 {field.get('key')} 的可读状态不合法"))
                rebuilt = []
                for span in field.get("spans") or []:
                    block = blocks.get(span.get("block_id"))
                    if block is None:
                        errors.append(_err(sid, iid, "BAD_SPAN", f"字段 {field.get('key')} 引用了不存在的文字块"))
                        continue
                    text = block.get("text") or ""
                    start, end = span.get("start"), span.get("end")
                    chars = list(text)
                    if not isinstance(start, int) or not isinstance(end, int) or start < 0 or end > len(chars) or start >= end:
                        errors.append(_err(sid, iid, "BAD_SPAN", f"字段 {field.get('key')} 的字符区间无效"))
                        continue
                    rebuilt.append("".join(chars[start:end]))
                if rebuilt and field.get("value_raw") not in (None, "") and "".join(rebuilt) != field.get("value_raw"):
                    errors.append(_err(sid, iid, "SPAN_MISMATCH", f"字段 {field.get('key')} 无法由区间还原"))
        for code in sample.get("codes") or []:
            quad = code.get("quad_raw") or code.get("polygon_raw") or []
            if len(quad) != 4 or not polygon_inside_image(quad, width, height):
                errors.append(_err(sid, code.get("code_id"), "BAD_CODE_QUAD", "码四角无效"))
            owner = code.get("instance_id")
            if owner and owner not in instance_ids:
                errors.append(_err(sid, owner, "BAD_CODE_OWNER", "码没有归属到实例"))
    _split_of, split_errors, _missing = assign_splits(usable)
    errors.extend(split_errors)
    return errors


def export_samples(
    path: Path,
    target: str,
    out_dir: Path,
    *,
    class_profile: str = "three-role",
    images: Path | None = None,
    spec: Path | None = None,
    ocr_observations: Path | None = None,
    review: Path | None = None,
) -> dict:
    if target == "templates":
        return {
            "ok": False,
            "errors": [_err(None, None, "TEMPLATE_EXPORT_RETIRED", "模板导出已停用，请改用 --target layout")],
            "exported": 0,
            "excluded": 0,
        }
    samples = _read_jsonl(path)
    errors = validate_samples(path)
    if errors:
        return {"ok": False, "errors": errors, "exported": 0, "excluded": len({item["sample_id"] for item in errors})}
    if target == "detect" and class_profile not in CLASS_PROFILES:
        return {"ok": False, "errors": [_err(None, None, "BAD_PROFILE", "未知检测类别配置")], "exported": 0, "excluded": 0}
    split_of, split_errors, missing = assign_splits(samples)
    if split_errors:
        return {"ok": False, "errors": split_errors, "exported": 0, "excluded": 0}
    if target == "detect":
        result = export_detect(samples, out_dir, split_of, class_profile=class_profile, images=images, missing_splits=missing)
    elif target == "layout":
        if review is None:
            return {"ok": False, "errors": [_err(None, None, "REVIEW_MISSING", "版式导出需要 --review")], "exported": 0, "excluded": 0}
        result = export_layout(samples, out_dir, split_of, review, ocr_observations)
    elif target == "eval":
        result = export_eval(samples, out_dir, split_of)
    elif target == "uie":
        result = export_uie(samples, out_dir, split_of, ocr_observations)
    else:
        raise SystemExit(f"未知导出目标 {target}")
    excluded = result.get("excluded") or []
    return {
        "ok": result.get("ok", False),
        "errors": result.get("errors") or [],
        "exported": result.get("exported", 0),
        "excluded": len(excluded) if isinstance(excluded, list) else excluded,
        "manifest": result.get("manifest"),
    }


def _unsafe_rel(rel: str) -> bool:
    raw = rel.replace("\\", "/")
    if raw.startswith("/") or raw.startswith("../") or "/../" in f"/{raw}" or raw == "..":
        return True
    return len(raw) >= 2 and raw[1] == ":"


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _err(sample_id, instance_id, code, message) -> dict:
    return {"sample_id": sample_id, "instance_id": instance_id, "code": code, "message": message}


def main() -> None:
    parser = argparse.ArgumentParser(prog="mie-annotations")
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate")
    validate.add_argument("jsonl")
    export = sub.add_parser("export")
    export.add_argument("jsonl")
    export.add_argument("--target", required=True, choices=["detect", "segment", "templates", "layout", "uie", "eval"])
    export.add_argument("--out", required=True)
    export.add_argument("--class-profile", default="three-role", choices=sorted(CLASS_PROFILES))
    export.add_argument("--images")
    export.add_argument("--spec")
    export.add_argument("--ocr-observations")
    export.add_argument("--review")
    incoming = sub.add_parser("import-xany")
    incoming.add_argument("--images", required=True)
    incoming.add_argument("--annotations", required=True)
    incoming.add_argument("--meta")
    incoming.add_argument("--out", required=True)
    incoming.add_argument("--aliases")
    incoming.add_argument("--detect-migration", action="store_true")
    incoming.add_argument("--tool-version", default="")
    replay = sub.add_parser("replay-ocr")
    replay.add_argument("jsonl")
    replay.add_argument("--images", required=True)
    replay.add_argument("--out", required=True)
    replay.add_argument("--ocr-url", default="")
    replay.add_argument("--ocr-signature", default="")
    replay.add_argument("--geometry", default="")
    args = parser.parse_args()
    if args.command == "validate":
        errors = validate_samples(Path(args.jsonl))
        print(json.dumps({"ok": not errors, "errors": errors}, ensure_ascii=False, indent=2))
        sys.exit(0 if not errors else 1)
    if args.command == "import-xany":
        report = import_xany(
            Path(args.images),
            Path(args.annotations),
            Path(args.out),
            meta_path=Path(args.meta) if args.meta else None,
            aliases_path=Path(args.aliases) if args.aliases else None,
            detect_migration=args.detect_migration,
            tool_version=args.tool_version,
        )
        print(json.dumps({key: report[key] for key in ("ok", "sample_count", "blocking", "review", "info")}, ensure_ascii=False, indent=2))
        sys.exit(0 if report["ok"] else 1)
    if args.command == "replay-ocr":
        samples = _read_jsonl(Path(args.jsonl))
        rows = replay_ocr(
            samples,
            Path(args.images),
            ocr_url=args.ocr_url,
            ocr_signature=args.ocr_signature,
            geometry_path=Path(args.geometry) if args.geometry else None,
        )
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        failed = [row for row in rows if row.get("ocr_status") == "FAILED" or row.get("crop_reason") in {"IMAGE_MISSING", "SIZE_MISMATCH"}]
        print(json.dumps({"ok": not failed, "observations": len(rows), "failed": len(failed)}, ensure_ascii=False, indent=2))
        sys.exit(0 if not failed else 1)
    if args.target == "segment":
        print(json.dumps({"ok": False, "message": "分割导出尚未实现；检测、版式、UIE 和评测可以导出"}, ensure_ascii=False))
        sys.exit(2)
    if args.target == "templates":
        print(json.dumps({
            "ok": False,
            "code": "TEMPLATE_EXPORT_RETIRED",
            "message": "模板导出已停用，请改用 --target layout，并用 layout_review.jsonl 提供版式监督",
        }, ensure_ascii=False))
        sys.exit(2)
    result = export_samples(
        Path(args.jsonl),
        args.target,
        Path(args.out),
        class_profile=args.class_profile,
        images=Path(args.images) if args.images else None,
        spec=Path(args.spec) if args.spec else None,
        ocr_observations=Path(args.ocr_observations) if args.ocr_observations else None,
        review=Path(args.review) if args.review else None,
    )
    print(json.dumps({key: result[key] for key in ("ok", "exported", "excluded", "errors")}, ensure_ascii=False, indent=2))
    sys.exit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
