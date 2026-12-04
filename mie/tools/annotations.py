from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from mie.imaging.geometry import point_in_polygon, polygon_bounds, polygon_inside_image, self_intersects


ROLES = {"supplier": 0, "stk": 1, "ppr": 2}


def validate_samples(path: Path) -> list[dict]:
    errors = []
    samples = _read_jsonl(path)
    seen_ids = set()
    for sample in samples:
        sid = sample.get("sample_id") or "<missing>"
        if sid in seen_ids:
            errors.append(_err(sid, None, "DUPLICATE_SAMPLE_ID", "样本编号重复"))
        seen_ids.add(sid)
        image = sample.get("image") or {}
        width = image.get("width")
        height = image.get("height")
        sha = image.get("sha256") or ""
        if len(sha) != 64 or any(ch not in "0123456789abcdef" for ch in sha):
            errors.append(_err(sid, None, "BAD_SHA256", "图像 SHA-256 不合法"))
        if not isinstance(width, int) or not isinstance(height, int):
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
            for field in inst.get("fields") or []:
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
    return errors


def export_samples(path: Path, target: str, out_dir: Path) -> dict:
    samples = _read_jsonl(path)
    errors = validate_samples(path)
    if errors:
        return {"ok": False, "errors": errors, "exported": 0, "excluded": len({item["sample_id"] for item in errors})}
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for sample in samples:
        key = _group_key(sample)
        groups[key].append(sample["sample_id"])
    split_of = {}
    for index, key in enumerate(sorted(groups)):
        bucket = ("train", "val", "test")[index % 3]
        for sample_id in groups[key]:
            split_of[sample_id] = bucket
    exported = 0
    excluded = []
    if target == "detect":
        exported, excluded = _export_detect(samples, out_dir, split_of)
    elif target == "templates":
        exported = _export_templates(samples, out_dir)
    elif target == "eval":
        exported = _export_eval(samples, out_dir, split_of)
    else:
        raise SystemExit(f"未知导出目标 {target}")
    manifest = {
        "target": target,
        "exported": exported,
        "excluded": excluded,
        "splits": split_of,
        "classes": ROLES,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"ok": True, "errors": [], "exported": exported, "excluded": len(excluded), "manifest": manifest}


def _export_detect(samples: list[dict], out_dir: Path, split_of: dict) -> tuple[int, list]:
    exported = 0
    excluded = []
    lines = ["path: .", "names:"]
    for name, index in ROLES.items():
        lines.append(f"  {index}: {name}")
    (out_dir / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for sample in samples:
        if sample.get("review_status") != "APPROVED":
            excluded.append({"sample_id": sample.get("sample_id"), "reason": "NOT_APPROVED"})
            continue
        unknown = [inst.get("instance_id") for inst in sample.get("instances") or [] if inst.get("role") not in ROLES]
        if unknown:
            excluded.append({"sample_id": sample.get("sample_id"), "reason": "UNKNOWN_ROLE", "instances": unknown})
            continue
        rows = []
        width = sample["image"]["width"]
        height = sample["image"]["height"]
        for inst in sample["instances"]:
            points = []
            for region in inst.get("visible_regions") or []:
                points.extend(region.get("outer") or [])
            if not points:
                continue
            x1, y1, x2, y2 = polygon_bounds(points)
            cx = ((x1 + x2) / 2) / width
            cy = ((y1 + y2) / 2) / height
            bw = (x2 - x1) / width
            bh = (y2 - y1) / height
            rows.append(f"{ROLES[inst['role']]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        split = split_of[sample["sample_id"]]
        folder = out_dir / split
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{sample['sample_id']}.txt").write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
        exported += 1
    (out_dir / "excluded.json").write_text(json.dumps(excluded, ensure_ascii=False, indent=2), encoding="utf-8")
    return exported, excluded


def _export_templates(samples: list[dict], out_dir: Path) -> int:
    templates = []
    for sample in samples:
        if sample.get("review_status") != "APPROVED":
            continue
        for inst in sample.get("instances") or []:
            if not inst.get("template_id"):
                continue
            templates.append({
                "template_id": inst["template_id"],
                "role": inst.get("role"),
                "sample_id": sample["sample_id"],
                "anchors": inst.get("role_basis") or [],
                "fields": inst.get("fields") or [],
            })
    (out_dir / "templates.json").write_text(json.dumps({"templates": templates}, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(templates)


def _export_eval(samples: list[dict], out_dir: Path, split_of: dict) -> int:
    kept = [sample for sample in samples if split_of.get(sample["sample_id"]) == "test" or sample.get("review_status") == "APPROVED"]
    (out_dir / "eval.jsonl").write_text("".join(json.dumps(sample, ensure_ascii=False) + "\n" for sample in kept), encoding="utf-8")
    return len(kept)


def _group_key(sample: dict) -> str:
    group = sample.get("group") or {}
    return "|".join([
        str(group.get("capture_batch") or ""),
        str(group.get("material") or ""),
        str(group.get("supplier") or ""),
        str(sample.get("sample_id") or ""),
    ]) if not group.get("capture_batch") else "|".join([
        str(group.get("capture_batch") or ""),
        str(group.get("material") or ""),
        str(group.get("supplier") or ""),
    ])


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
    export.add_argument("--target", required=True, choices=["detect", "segment", "templates", "uie", "eval"])
    export.add_argument("--out", required=True)
    args = parser.parse_args()
    path = Path(args.jsonl)
    if args.command == "validate":
        errors = validate_samples(path)
        print(json.dumps({"ok": not errors, "errors": errors}, ensure_ascii=False, indent=2))
        sys.exit(0 if not errors else 1)
    if args.target in {"segment", "uie"}:
        print(json.dumps({"ok": False, "message": "该导出目标与检测集共用校验；请使用 detect、templates 或 eval"}, ensure_ascii=False))
        sys.exit(2)
    result = export_samples(path, args.target, Path(args.out))
    print(json.dumps({key: result[key] for key in ("ok", "exported", "excluded", "errors")}, ensure_ascii=False, indent=2))
    sys.exit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
