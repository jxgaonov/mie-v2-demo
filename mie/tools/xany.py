"""把 X-AnyLabeling 原生 JSON 收成 MIE 样本 JSONL。"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path

from PIL import Image, ImageOps

from mie.imaging.geometry import polygon_area, polygon_bounds, polygon_inside_image, self_intersects


ROLE_ALIASES = {
    "supplier": "supplier",
    "stk": "stk",
    "ppr": "ppr",
    "label_unknown": "label_unknown",
    "tpx": "tpx",
    "supplier_label": "supplier",
    "tpx_label": "tpx",
}
FIELD_LABELS = {
    "field_material_name": "material_name",
    "field_batch_no": "batch_no",
    "field_production_date": "production_date",
    "field_expiry_date": "expiry_date",
    "field_net_weight": "net_weight",
    "field_supplier": "supplier",
}
OBS_LABELS = {
    "obs_manufacturer": "obs_manufacturer",
    "obs_shelf_life": "obs_shelf_life",
    "obs_measured_weight": "obs_measured_weight",
}
PREDEFINED_CLASSES = [
    "supplier",
    "stk",
    "ppr",
    "label_unknown",
    "tpx",
    "qr",
    "occluded",
    "ambiguous",
    "anchor_header",
    "anchor_material",
    "anchor_batch",
    "anchor_production_date",
    "anchor_expiry_date",
    "anchor_weight",
    "anchor_supplier",
    "field_material_name",
    "field_batch_no",
    "field_production_date",
    "field_expiry_date",
    "field_net_weight",
    "field_supplier",
    "obs_manufacturer",
    "obs_shelf_life",
    "obs_measured_weight",
    "text",
]
DETECT_CLASSES = ["supplier", "stk", "ppr"]
ALLOWED_ROLES = {"supplier", "stk", "ppr", "tpx", "label_unknown"}
COVERAGE_KEYS = {"detect", "fields", "codes"}
COVERAGE_VALUES = {"COMPLETE", "PARTIAL", "ABSENT", "NOT_ANNOTATED"}
REVIEW_VALUES = {"APPROVED", "NEEDS_REVIEW", "NOT_ANNOTATED", "CHECKED", "REJECTED", "PENDING"}
SPLIT_VALUES = {"train", "val", "test", "holdout"}
_ANCHOR_RE = re.compile(r"^anchor_[a-z0-9_]+$")
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
_META_COLUMNS = (
    "image_relpath",
    "sample_id",
    "physical_item_id",
    "capture_batch",
    "supplier",
    "split",
    "review_status",
    "coverage",
    "image_sha256",
    "annotation_sha256",
    "group_id",
    "template_id",
    "baseline_eligible",
    "field_status",
    "holdout",
    "composition",
)


def import_xany(
    images_dir: Path,
    annotations_dir: Path,
    out_path: Path,
    *,
    meta_path: Path | None = None,
    aliases_path: Path | None = None,
    detect_migration: bool = False,
    tool_version: str = "",
) -> dict:
    """配对底图和原生 JSON。有阻断错误时不写 JSONL，只留报告。"""
    images_dir = images_dir.resolve()
    annotations_dir = annotations_dir.resolve()
    aliases = _load_aliases(aliases_path)
    blocking: list[dict] = []
    review: list[dict] = []
    info: list[dict] = []
    if not images_dir.is_dir():
        blocking.append(_issue(None, None, "BAD_META", "图片目录不存在", file=str(images_dir)))
    if not annotations_dir.is_dir():
        blocking.append(_issue(None, None, "BAD_META", "标注目录不存在", file=str(annotations_dir)))
    meta, meta_errors = _load_meta(meta_path) if meta_path else ({}, [])
    blocking.extend(meta_errors)
    if blocking and (not images_dir.is_dir() or not annotations_dir.is_dir()):
        report = _report(False, blocking, review, info, [])
        _write_report(out_path, report)
        return report

    images = _index_files(images_dir, _IMAGE_SUFFIXES, blocking, "图片")
    annotations = _index_files(annotations_dir, {".json"}, blocking, "标注")
    _flag_basename_collisions(images, annotations, blocking)

    samples = []
    seen_ids: set[str] = set()
    image_rels = sorted(images)
    paired_json = set()
    for rel in image_rels:
        image_path = images[rel]
        ann_rel, ann_path, pair_issue = _pair_annotation(rel, image_path, annotations)
        if pair_issue:
            blocking.append(pair_issue)
            continue
        row = meta.get(rel)
        if ann_path is None:
            sample, notes = _unlabeled_sample(rel, image_path, row, tool_version)
            if sample is None:
                blocking.extend(notes)
                continue
            info.extend(notes)
            _take_sample(sample, samples, seen_ids, blocking)
            continue
        paired_json.add(ann_rel)
        sample, issues = _convert_file(
            rel,
            image_path,
            ann_rel,
            ann_path,
            row,
            aliases,
            detect_migration=detect_migration,
            tool_version=tool_version,
        )
        for item in issues:
            if item["severity"] == "blocking":
                blocking.append(item)
            elif item["severity"] == "review":
                review.append(item)
            else:
                info.append(item)
        if sample is None:
            continue
        if any(item["severity"] == "review" and item["code"] == "MISSING_GROUP" and item.get("image") == rel for item in issues):
            if sample.get("review_status") == "APPROVED":
                sample["review_status"] = "NEEDS_REVIEW"
        _take_sample(sample, samples, seen_ids, blocking)

    for rel, path in sorted(annotations.items()):
        if rel in paired_json:
            continue
        blocking.append(_issue(None, rel, "IMAGE_MISSING", "标注没有配对底图", file=path.name))

    if not blocking and samples:
        from mie.tools.annotations import validate_loaded

        for item in validate_loaded(samples):
            blocking.append({
                "file": None,
                "image": (samples and item.get("sample_id")) or None,
                "shape_index": None,
                "group_id": None,
                "sample_id": item.get("sample_id"),
                "code": item.get("code"),
                "message": item.get("message"),
                "severity": "blocking",
            })

    written = []
    if blocking:
        if out_path.exists():
            out_path.unlink()
    else:
        samples.sort(key=lambda item: (item["image"]["path"], item["sample_id"]))
        _write_jsonl(out_path, samples)
        written = [
            {
                "sample_id": item["sample_id"],
                "image": item["image"]["path"],
                "review_status": item.get("review_status"),
                "instances": len(item.get("instances") or []),
            }
            for item in samples
        ]
    report = _report(not blocking, blocking, review, info, written)
    _write_report(out_path, report)
    return report


def _take_sample(sample: dict, samples: list[dict], seen_ids: set[str], blocking: list[dict]) -> None:
    sid = sample.get("sample_id")
    if sid in seen_ids:
        blocking.append(_issue(sid, sample["image"]["path"], "DUPLICATE_SAMPLE_ID", "样本编号重复"))
        return
    seen_ids.add(sid)
    samples.append(sample)


def _convert_file(
    rel: str,
    image_path: Path,
    ann_rel: str,
    ann_path: Path,
    row: dict | None,
    aliases: dict[str, str],
    *,
    detect_migration: bool,
    tool_version: str,
) -> tuple[dict | None, list[dict]]:
    issues: list[dict] = []
    try:
        payload = json.loads(ann_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return None, [_issue(None, rel, "BAD_JSON", f"标注 JSON 无法读取: {exc}", file=ann_rel, severity="blocking")]
    if not isinstance(payload, dict):
        return None, [_issue(None, rel, "BAD_JSON", "标注 JSON 必须是对象", file=ann_rel, severity="blocking")]
    payload.pop("imageData", None)
    width = payload.get("imageWidth")
    height = payload.get("imageHeight")
    actual = _image_facts(image_path)
    if actual is None:
        return None, [_issue(None, rel, "BAD_SIZE", "底图无法解码", file=ann_rel, severity="blocking")]
    sha, pixel_w, pixel_h = actual
    if not isinstance(width, int) or not isinstance(height, int) or isinstance(width, bool) or isinstance(height, bool):
        return None, [_issue(None, rel, "BAD_SIZE", "标注缺少整数宽高", file=ann_rel, severity="blocking")]
    if (pixel_w, pixel_h) != (width, height):
        return None, [_issue(
            None,
            rel,
            "SIZE_MISMATCH",
            f"标注尺寸 {width}x{height} 与转正后底图 {pixel_w}x{pixel_h} 不一致",
            file=ann_rel,
            severity="blocking",
        )]
    image_meta, group_meta = _meta_for(row)
    meta_issues = _check_hashes(image_meta, rel, sha, ann_path, ann_rel)
    if any(item["code"] == "HASH_MISMATCH" for item in meta_issues):
        return None, meta_issues
    issues.extend(meta_issues)

    shapes = payload.get("shapes") or []
    if not isinstance(shapes, list):
        return None, [_issue(None, rel, "BAD_JSON", "shapes 必须是数组", file=ann_rel, severity="blocking")]
    prepared = []
    for index, shape in enumerate(shapes):
        if not isinstance(shape, dict):
            issues.append(_issue(None, rel, "BAD_POLYGON", "形状不是对象", file=ann_rel, shape_index=index, severity="blocking"))
            continue
        kind, value = _classify(str(shape.get("label") or "").strip(), aliases)
        if kind == "unknown":
            issues.append(_issue(None, rel, "UNKNOWN_LABEL", f"未登记标签 {shape.get('label')}", file=ann_rel, shape_index=index, severity="blocking"))
            continue
        points = _shape_points(shape)
        if points is None:
            issues.append(_issue(None, rel, "BAD_POLYGON", "形状坐标无效", file=ann_rel, shape_index=index, group_id=shape.get("group_id"), severity="blocking"))
            continue
        if polygon_area(points) <= 1e-6 or self_intersects(points) or not polygon_inside_image(points, width, height):
            code = "BAD_CODE_QUAD" if kind == "qr" else "BAD_POLYGON"
            issues.append(_issue(None, rel, code, "形状越界、自交或面积为零", file=ann_rel, shape_index=index, group_id=shape.get("group_id"), severity="blocking"))
            continue
        if kind == "qr" and len(points) != 4:
            issues.append(_issue(None, rel, "BAD_CODE_QUAD", "码需要四个角点", file=ann_rel, shape_index=index, group_id=shape.get("group_id"), severity="blocking"))
            continue
        group_id = _group_number(shape.get("group_id"))
        if shape.get("group_id") not in (None, "") and group_id is None:
            issues.append(_issue(None, rel, "BAD_GROUP", "group_id 必须是整数", file=ann_rel, shape_index=index, severity="blocking"))
            continue
        prepared.append({
            "index": index,
            "kind": kind,
            "value": value,
            "points": points,
            "group_id": group_id,
            "description": _description(shape),
            "difficult": _as_bool(shape.get("difficult")),
            "fragment": _fragment(shape),
            "shape": shape,
        })

    if any(item["severity"] == "blocking" for item in issues):
        return None, issues

    _assign_migration_groups(prepared, detect_migration, rel, ann_rel, issues)
    if any(item["severity"] == "blocking" for item in issues):
        return None, issues

    mains: dict[int, dict] = {}
    for item in prepared:
        if item["kind"] != "role":
            continue
        gid = item["group_id"]
        if gid is None:
            continue
        if gid in mains:
            issues.append(_issue(None, rel, "DUPLICATE_MAIN", "同一群组有两个主轮廓", file=ann_rel, shape_index=item["index"], group_id=gid, severity="blocking"))
            continue
        mains[gid] = item
    if any(item["code"] == "DUPLICATE_MAIN" for item in issues):
        return None, issues

    for item in prepared:
        if item["kind"] == "role":
            continue
        gid = item["group_id"]
        if gid is None:
            issues.append(_issue(
                None,
                rel,
                "MISSING_GROUP",
                "字段、锚点、码或遮挡缺少群组",
                file=ann_rel,
                shape_index=item["index"],
                severity="review",
            ))
            continue
        if gid not in mains:
            issues.append(_issue(None, rel, "ORPHAN_SHAPE", "子形状没有同组主轮廓", file=ann_rel, shape_index=item["index"], group_id=gid, severity="blocking"))
    if any(item["severity"] == "blocking" for item in issues):
        return None, issues

    composition = _parse_composition((group_meta or {}).get("*") or image_meta)
    instances = []
    codes = []
    for gid in sorted(mains):
        main = mains[gid]
        members = [item for item in prepared if item["group_id"] == gid and item["kind"] != "role"]
        instance, instance_codes, instance_issues = _build_instance(
            gid,
            main,
            members,
            group_meta.get(str(gid), {}) if group_meta else {},
            composition,
            rel,
            ann_rel,
        )
        issues.extend(instance_issues)
        instances.append(instance)
        codes.extend(instance_codes)
        if main["value"] == "label_unknown":
            issues.append(_issue(None, rel, "UNCONFIRMED_TARGET", "存在未能确认角色的贴纸", file=ann_rel, shape_index=main["index"], group_id=gid, severity="info"))

    review_status = _review_status(image_meta, payload.get("checked"), issues)
    coverage = _coverage(image_meta, instances, bool(shapes), issues)
    if any(item["code"] == "AMBIGUOUS_FIELD" for item in issues) and coverage.get("fields") == "COMPLETE":
        coverage["fields"] = "PARTIAL"
    sample_id = (image_meta.get("sample_id") or "").strip() or _default_sample_id(rel, False)
    group = {
        "capture_batch": (image_meta.get("capture_batch") or "").strip(),
        "physical_item_id": (image_meta.get("physical_item_id") or "").strip(),
        "supplier": (image_meta.get("supplier") or "").strip(),
    }
    sample = {
        "schema_version": 1,
        "sample_id": sample_id,
        "review_status": review_status,
        "image": {
            "path": rel,
            "width": width,
            "height": height,
            "sha256": sha,
            "coord_space": "raw_exif_applied",
        },
        "group": group,
        "annotation_coverage": coverage,
        "instances": instances,
        "codes": codes,
        "source": {
            "tool": "X-AnyLabeling",
            "tool_version": str(payload.get("version") or tool_version or ""),
            "annotation_file": ann_rel,
            "annotation_sha256": _sha256(ann_path),
            "checked": payload.get("checked") if isinstance(payload.get("checked"), bool) else None,
        },
    }
    split = (image_meta.get("split") or "").strip().lower()
    holdout = _optional_bool(image_meta.get("holdout")) if image_meta else None
    if split:
        if split not in SPLIT_VALUES:
            issues.append(_issue(sample_id, rel, "BAD_META", f"无法识别的 split {split}", file=ann_rel, severity="blocking"))
        else:
            sample["split"] = split
    if holdout is True:
        if sample.get("split") not in (None, "holdout"):
            issues.append(_issue(sample_id, rel, "SPLIT_CONFLICT", "holdout 与 split 冲突", file=ann_rel, severity="blocking"))
        else:
            sample["holdout"] = True
            sample["split"] = "holdout"
    if not shapes and review_status == "APPROVED" and coverage.get("detect") == "COMPLETE":
        issues.append(_issue(sample_id, rel, "CONFIRMED_EMPTY", "已确认图中没有检测目标", file=ann_rel, severity="info"))
    elif not shapes:
        issues.append(_issue(sample_id, rel, "EMPTY_UNCONFIRMED", "标注文件没有形状", file=ann_rel, severity="info"))
    if any(item["severity"] == "blocking" for item in issues):
        return None, issues
    for item in issues:
        if item.get("sample_id") is None:
            item["sample_id"] = sample_id
    return sample, issues


def _build_instance(gid: int, main: dict, members: list[dict], group_row: dict, composition: dict, rel: str, ann_rel: str):
    issues = []
    texts = [item for item in members if item["kind"] in {"anchor", "field", "text", "obs"}]
    blocks = []
    for offset, item in enumerate(texts, start=1):
        blocks.append({
            "block_id": f"G{gid}-B{offset:02d}",
            "text": item["description"],
            "polygon_raw": item["points"],
            "shape_index": item["index"],
            "label": item["shape"].get("label"),
        })
    by_index = {item["index"]: block for item, block in zip(texts, blocks)}
    anchors = []
    for item in texts:
        if item["kind"] != "anchor":
            continue
        anchors.append({"key": item["value"], "block_id": by_index[item["index"]]["block_id"]})
    fields = _fields_from_shapes(gid, texts, by_index, composition, rel, ann_rel, issues)
    occluded = [{"outer": item["points"], "holes": []} for item in members if item["kind"] == "occluded"]
    ambiguous = [{"outer": item["points"], "holes": []} for item in members if item["kind"] == "ambiguous"]
    codes = []
    code_offset = 0
    for item in members:
        if item["kind"] != "qr":
            continue
        code_offset += 1
        codes.append({
            "code_id": f"G{gid}-C{code_offset:02d}",
            "instance_id": f"G{gid}",
            "quad_raw": item["points"],
            "payload": item["description"],
            "difficult": item["difficult"],
            "shape_index": item["index"],
        })
    x1, y1, x2, y2 = polygon_bounds(main["points"])
    instance = {
        "instance_id": f"G{gid}",
        "role": main["value"],
        "bbox_raw": [_num(x1), _num(y1), _num(x2), _num(y2)],
        "visible_regions": [{"outer": main["points"], "holes": []}],
        "occluded_regions": occluded,
        "ambiguous_regions": ambiguous,
        "anchors": anchors,
        "blocks": blocks,
        "fields": fields,
        "difficult": main["difficult"],
    }
    if main["fragment"]:
        instance["fragment"] = True
    template_id = (group_row.get("template_id") or "").strip()
    if template_id:
        instance["template_id"] = template_id
    eligible = _optional_bool(group_row.get("baseline_eligible"))
    if eligible is not None:
        instance["baseline_eligible"] = eligible
    status = (group_row.get("field_status") or "").strip().upper()
    if status:
        instance["field_status"] = status
        if status in {"UNREADABLE", "ABSENT", "ROLE_UNCERTAIN", "NOT_ANNOTATED"}:
            for field in fields:
                if field.get("readability") == "READABLE":
                    field["readability"] = status
    return instance, codes, issues


def _fields_from_shapes(gid, texts, by_index, composition, rel, ann_rel, issues):
    grouped: dict[str, list] = {}
    for item in texts:
        if item["kind"] == "field":
            grouped.setdefault(item["value"], []).append(item)
        elif item["kind"] == "obs":
            grouped.setdefault(item["value"], []).append(item)
    fields = []
    for key, items in grouped.items():
        ordered = composition.get(key)
        if ordered:
            wanted = []
            for index in ordered:
                match = next((item for item in items if item["index"] == index), None)
                if match is None:
                    issues.append(_issue(None, rel, "BAD_META", f"归并关系引用了不存在的形状 {index}", file=ann_rel, severity="blocking"))
                    return []
                wanted.append(match)
            fields.append(_field_record(key, wanted, by_index, composed=True))
            continue
        if len(items) > 1:
            issues.append(_issue(
                None,
                rel,
                "AMBIGUOUS_FIELD",
                f"字段 {key} 有多个框且没有归并关系，未自动拼接",
                file=ann_rel,
                group_id=gid,
                severity="review",
            ))
            fields.append({
                "key": key,
                "value_raw": "",
                "readability": "AMBIGUOUS",
                "spans": [],
                "shape_indexes": [item["index"] for item in items],
            })
            continue
        fields.append(_field_record(key, items, by_index, composed=False))
    return fields


def _field_record(key: str, items: list[dict], by_index: dict, *, composed: bool) -> dict:
    parts = []
    spans = []
    difficult = False
    for item in items:
        text = item["description"]
        difficult = difficult or item["difficult"]
        if text:
            spans.append({"block_id": by_index[item["index"]]["block_id"], "start": 0, "end": len(text)})
            parts.append(text)
    readability = "UNREADABLE" if difficult else "READABLE"
    if not parts and difficult:
        readability = "UNREADABLE"
    record = {
        "key": key,
        "value_raw": "".join(parts),
        "readability": readability,
        "spans": spans,
    }
    if composed:
        record["composed"] = True
    return record


def _assign_migration_groups(prepared, detect_migration: bool, rel: str, ann_rel: str, issues: list[dict]) -> None:
    ungrouped = [item for item in prepared if item["kind"] == "role" and item["group_id"] is None]
    if not ungrouped:
        return
    if not detect_migration:
        for item in ungrouped:
            issues.append(_issue(
                None,
                rel,
                "UNGROUPED_MAIN",
                "主轮廓没有群组。旧检测框请使用检测迁移模式",
                file=ann_rel,
                shape_index=item["index"],
                severity="blocking",
            ))
        return
    used = {item["group_id"] for item in prepared if item["group_id"] is not None}
    nxt = 1
    for item in ungrouped:
        while nxt in used:
            nxt += 1
        item["group_id"] = nxt
        used.add(nxt)
        nxt += 1


def _unlabeled_sample(rel, image_path, row, tool_version: str):
    issues = []
    facts = _image_facts(image_path)
    if facts is None:
        return None, [_issue(None, rel, "BAD_SIZE", "底图无法解码", severity="blocking")]
    sha, width, height = facts
    image_meta, _group = _meta_for(row)
    issues.extend(_check_hashes(image_meta, rel, sha, None, None))
    review = (image_meta.get("review_status") or "").strip().upper()
    if review == "APPROVED":
        issues.append(_issue(None, rel, "ANNOTATION_MISSING", "审核为通过但没有标注文件", file=rel, severity="blocking"))
    if any(item["severity"] == "blocking" for item in issues):
        return None, issues
    sample_id = (image_meta.get("sample_id") or "").strip() or _default_sample_id(rel, False)
    sample = {
        "schema_version": 1,
        "sample_id": sample_id,
        "review_status": review or "NOT_ANNOTATED",
        "image": {"path": rel, "width": width, "height": height, "sha256": sha, "coord_space": "raw_exif_applied"},
        "group": {
            "capture_batch": (image_meta.get("capture_batch") or "").strip(),
            "physical_item_id": (image_meta.get("physical_item_id") or "").strip(),
            "supplier": (image_meta.get("supplier") or "").strip(),
        },
        "annotation_coverage": {"detect": "NOT_ANNOTATED", "fields": "NOT_ANNOTATED"},
        "instances": [],
        "codes": [],
        "source": {"tool": "X-AnyLabeling", "tool_version": tool_version, "annotation_file": "", "annotation_sha256": "", "checked": None},
    }
    issues.append(_issue(sample_id, rel, "UNLABELED", "底图还没有标注", severity="info"))
    return sample, issues


def _review_status(image_meta: dict, checked, issues: list[dict]) -> str:
    status = (image_meta.get("review_status") or "").strip().upper()
    if not status:
        if checked is True:
            issues.append(_issue(None, None, "CHECKED_ONLY", "只有 checked，不能当作各项都已标全", severity="info"))
            status = "CHECKED"
        else:
            status = "PENDING"
    return status


def _coverage(image_meta: dict, instances: list[dict], has_shapes: bool, issues: list[dict]) -> dict:
    parsed = image_meta.get("_coverage") or {}
    if parsed:
        return dict(parsed)
    if not has_shapes:
        return {"detect": "ABSENT", "fields": "ABSENT"}
    detect = "COMPLETE" if instances else "PARTIAL"
    field_count = sum(len(item.get("fields") or []) for item in instances)
    fields = "PARTIAL" if field_count else "ABSENT"
    if any(item["code"] == "AMBIGUOUS_FIELD" for item in issues):
        fields = "PARTIAL"
    return {"detect": detect, "fields": fields}


def _check_hashes(image_meta, rel, sha, ann_path, ann_rel):
    issues = []
    expect_image = (image_meta.get("image_sha256") or "").strip().lower()
    if expect_image and expect_image != sha:
        issues.append(_issue(None, rel, "HASH_MISMATCH", "底图 SHA-256 与审核表不一致", file=ann_rel, severity="blocking"))
    expect_ann = (image_meta.get("annotation_sha256") or "").strip().lower()
    if expect_ann:
        actual = _sha256(ann_path) if ann_path else ""
        if expect_ann != actual:
            issues.append(_issue(None, rel, "HASH_MISMATCH", "标注 SHA-256 与审核表不一致", file=ann_rel, severity="blocking"))
    return issues


def _meta_for(row: dict | None) -> tuple[dict, dict]:
    if not row:
        return {}, {}
    return row.get("image") or {}, row.get("groups") or {}


def _load_meta(path: Path | None):
    if path is None:
        return {}, []
    if not path.is_file():
        return {}, [_issue(None, None, "BAD_META", "找不到批次元数据", file=str(path), severity="blocking")]
    issues = []
    grouped: dict[str, dict] = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "image_relpath" not in reader.fieldnames:
            return {}, [_issue(None, None, "BAD_META", "元数据缺少 image_relpath 列", file=path.name, severity="blocking")]
        for line_no, raw in enumerate(reader, start=2):
            rel = (raw.get("image_relpath") or "").strip().replace("\\", "/")
            if not rel:
                issues.append(_issue(None, None, "BAD_META", f"第 {line_no} 行缺少图片路径", file=path.name, severity="blocking"))
                continue
            if _unsafe_rel(rel):
                issues.append(_issue(None, rel, "PATH_ESCAPE", "元数据图片路径越出批次根目录", file=path.name, severity="blocking"))
                continue
            cleaned = {key: (raw.get(key) or "").strip() for key in _META_COLUMNS if key != "image_relpath"}
            coverage_text = cleaned.get("coverage") or ""
            if coverage_text:
                try:
                    cleaned["_coverage"] = _parse_coverage(coverage_text)
                except ValueError as exc:
                    issues.append(_issue(None, rel, "BAD_META", str(exc), file=path.name, severity="blocking"))
                    continue
            review = cleaned.get("review_status") or ""
            if review and review.upper() not in REVIEW_VALUES:
                issues.append(_issue(None, rel, "BAD_META", f"无法识别的审核状态 {review}", file=path.name, severity="blocking"))
                continue
            if review:
                cleaned["review_status"] = review.upper()
            bucket = grouped.setdefault(rel, {"image": {}, "groups": {}})
            gid = cleaned.get("group_id") or ""
            if gid:
                if not _group_number(gid):
                    issues.append(_issue(None, rel, "BAD_META", f"元数据 group_id 无效: {gid}", file=path.name, severity="blocking"))
                    continue
                gid = str(_group_number(gid))
                if gid in bucket["groups"]:
                    issues.append(_issue(None, rel, "BAD_META", f"重复的群组元数据 {gid}", file=path.name, severity="blocking"))
                    continue
                bucket["groups"][gid] = cleaned
            if not bucket["image"]:
                bucket["image"] = cleaned
            else:
                for key in ("sample_id", "physical_item_id", "capture_batch", "supplier", "split", "review_status", "coverage", "image_sha256", "annotation_sha256", "holdout"):
                    old = bucket["image"].get(key) or ""
                    new = cleaned.get(key) or ""
                    if old and new and old != new:
                        issues.append(_issue(None, rel, "BAD_META", f"同一图片的 {key} 不一致", file=path.name, severity="blocking"))
    return grouped, issues


def _parse_coverage(text: str) -> dict:
    found = {}
    for part in text.split(";"):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            key, value = part.split("=", 1)
        elif "_" in part:
            key, value = part.split("_", 1)
        else:
            raise ValueError(f"无法解析覆盖状态 {part}")
        key = key.strip().lower()
        value = value.strip().upper()
        if key not in COVERAGE_KEYS or value not in COVERAGE_VALUES:
            raise ValueError(f"无法解析覆盖状态 {part}")
        found[key] = value
    if not found:
        raise ValueError("覆盖状态为空")
    return found


def _parse_composition(image_meta: dict) -> dict[str, list[int]]:
    text = (image_meta or {}).get("composition") or ""
    found = {}
    if not text.strip():
        return found
    for part in text.split(";"):
        part = part.strip()
        if not part or ":" not in part:
            continue
        key, indexes = part.split(":", 1)
        key = FIELD_LABELS.get(key.strip(), key.strip())
        try:
            found[key] = [int(item) for item in indexes.split("+") if item.strip()]
        except ValueError:
            continue
    return found


def _load_aliases(path: Path | None) -> dict[str, str]:
    aliases = dict(ROLE_ALIASES)
    if path is None:
        return aliases
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SystemExit("别名文件必须是 JSON 对象")
    for key, value in payload.items():
        if value not in ALLOWED_ROLES:
            raise SystemExit(f"别名 {key} 指向了未登记角色 {value}")
        aliases[str(key)] = str(value)
    return aliases


def _index_files(root: Path, suffixes: set[str], blocking: list[dict], kind: str) -> dict[str, Path]:
    found = {}
    if not root.is_dir():
        return found
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in suffixes:
            continue
        rel = path.relative_to(root).as_posix()
        if _unsafe_rel(rel):
            blocking.append(_issue(None, rel, "PATH_ESCAPE", f"{kind}路径越出根目录", file=path.name, severity="blocking"))
            continue
        found[rel] = path
    return found


def _flag_basename_collisions(images: dict[str, Path], annotations: dict[str, Path], blocking: list[dict]) -> None:
    by_name: dict[str, list[str]] = {}
    for rel in images:
        by_name.setdefault(Path(rel).name, []).append(rel)
    flat_json = {}
    for rel in annotations:
        flat_json.setdefault(Path(rel).name, []).append(rel)
    for name, rels in by_name.items():
        if len(rels) < 2:
            continue
        stem = Path(name).stem + ".json"
        flat = flat_json.get(stem) or []
        if len(flat) == 1 and "/" not in flat[0] and "\\" not in flat[0]:
            blocking.append(_issue(None, name, "NAME_CONFLICT", "多个子目录有同名图片，平铺 JSON 会互相覆盖", file=stem, severity="blocking"))


def _pair_annotation(rel: str, image_path: Path, annotations: dict[str, Path]):
    stem_json = str(Path(rel).with_suffix(".json")).replace("\\", "/")
    if stem_json in annotations:
        return stem_json, annotations[stem_json], None
    filename = Path(rel).stem + ".json"
    matches = [key for key in annotations if Path(key).name == filename]
    if len(matches) == 1:
        return matches[0], annotations[matches[0]], None
    if len(matches) > 1:
        return None, None, _issue(None, rel, "NAME_CONFLICT", "同名标注对应了多张图片", file=filename, severity="blocking")
    return None, None, None


def _classify(label: str, aliases: dict[str, str]):
    if label in aliases:
        role = aliases[label]
        if role not in ALLOWED_ROLES:
            return "unknown", None
        return "role", role
    if label in FIELD_LABELS:
        return "field", FIELD_LABELS[label]
    if label in OBS_LABELS:
        return "obs", label
    if label == "qr":
        return "qr", None
    if label == "occluded":
        return "occluded", None
    if label == "ambiguous":
        return "ambiguous", None
    if label == "text":
        return "text", None
    if _ANCHOR_RE.match(label):
        return "anchor", label
    return "unknown", None


def _shape_points(shape: dict):
    raw = shape.get("points")
    if not isinstance(raw, list) or len(raw) < 2:
        return None
    points = []
    for point in raw:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            return None
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) for value in point[:2]):
            return None
        points.append([_num(point[0]), _num(point[1])])
    shape_type = shape.get("shape_type") or ("rectangle" if len(points) == 2 else "polygon")
    if shape_type not in {"rectangle", "polygon"}:
        return None
    if shape_type == "rectangle" and len(points) == 2:
        (x1, y1), (x2, y2) = points
        left, right = min(x1, x2), max(x1, x2)
        top, bottom = min(y1, y2), max(y1, y2)
        return [[left, top], [right, top], [right, bottom], [left, bottom]]
    if len(points) < 3:
        return None
    return points


def _description(shape: dict) -> str:
    value = shape.get("description")
    if value in (None, ""):
        attrs = shape.get("attributes") or {}
        if isinstance(attrs, dict):
            value = attrs.get("description") or attrs.get("text") or ""
    return "" if value is None else str(value)


def _fragment(shape: dict) -> bool:
    flags = shape.get("flags") or {}
    if isinstance(flags, dict) and _as_bool(flags.get("fragment")):
        return True
    return False


def _group_number(value):
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and re.fullmatch(r"-?\d+", value.strip()):
        return int(value.strip())
    return None


def _image_facts(path: Path):
    sha = _sha256(path)
    try:
        with Image.open(path) as image:
            upright = ImageOps.exif_transpose(image)
            width, height = upright.size
    except (OSError, ValueError):
        return None
    return sha, int(width), int(height)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _default_sample_id(rel: str, _unique: bool) -> str:
    return str(Path(rel).with_suffix("")).replace("\\", "/").replace("/", "__")


def _unsafe_rel(rel: str) -> bool:
    raw = rel.replace("\\", "/")
    if raw.startswith("/") or raw.startswith("../") or "/../" in f"/{raw}" or raw == "..":
        return True
    return len(raw) >= 2 and raw[1] == ":"


def _num(value) -> int | float:
    number = float(value)
    if abs(number - round(number)) < 1e-6:
        return int(round(number))
    return round(number, 4)


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value == 1
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return False


def _optional_bool(value):
    if value is None or str(value).strip() == "":
        return None
    return _as_bool(value)


def _issue(sample_id, image, code, message, *, file=None, shape_index=None, group_id=None, severity="blocking") -> dict:
    return {
        "file": file,
        "image": image,
        "shape_index": shape_index,
        "group_id": group_id,
        "sample_id": sample_id,
        "code": code,
        "message": message,
        "severity": severity,
    }


def _report(ok: bool, blocking, review, info, written) -> dict:
    return {
        "ok": ok,
        "sample_count": len(written),
        "blocking": [_public_issue(item) for item in blocking],
        "review": [_public_issue(item) for item in review],
        "info": [_public_issue(item) for item in info],
        "samples": written,
    }


def _public_issue(item: dict) -> dict:
    return {key: item.get(key) for key in ("file", "image", "shape_index", "group_id", "sample_id", "code", "message")}


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows), encoding="utf-8")


def _write_report(out_path: Path, report: dict) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_path = out_path.with_name(out_path.stem + ".import_report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report["report"] = str(report_path)
