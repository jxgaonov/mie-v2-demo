"""从已校验样本划分数据集，并写出检测、版式、UIE 和评测产物。"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

from mie.domain.common import FIELD_KEYS
from mie.imaging.decode import load_bgr
from mie.imaging.geometry import apply_polygon, polygon_bounds
from mie.imaging.labels import build_visible_mask, refine_boundary, warp_safe_roi
from mie.recognition import _group_lines, _join_line


LINE_BUILDER_VERSION = "lines-v1"
CLASS_PROFILES = {
    "three-role": {
        "names": ["supplier", "stk", "ppr"],
        "accept": {"supplier": "supplier", "stk": "stk", "ppr": "ppr"},
    },
    "two-role": {
        "names": ["supplier", "tpx"],
        "accept": {"supplier": "supplier", "stk": "tpx", "ppr": "tpx", "tpx": "tpx"},
    },
}
def _field_prompt(key: str) -> str:
    from mie.semantics import standard_prompt

    return standard_prompt(key)
_SKIP_FIELD = {"UNREADABLE", "ABSENT", "ROLE_UNCERTAIN", "NOT_ANNOTATED", "AMBIGUOUS"}
_LAYOUT_SUPPORT = {"SUPPORTED": 1, "UNSUPPORTED": 0}
_STRUCTURE_REVIEW = {"VISIBLE_COMPLETE": 1, "INCOMPLETE": 0, "OCR_GAP": 0, "TRUNCATED": 0}


def assign_splits(samples: list[dict]) -> tuple[dict[str, str], list[dict], list[str]]:
    """实物、重复图和同批连拍进入同一个 split。显式划分冲突则整组失败。"""
    ids = [sample.get("sample_id") for sample in samples]
    if any(not isinstance(item, str) or not item for item in ids) or len(ids) != len(set(ids)):
        return {}, [], []
    parent = {item: item for item in ids}
    declared: dict[str, str] = {}
    errors = []
    for sample in samples:
        sid = sample["sample_id"]
        split = sample.get("split")
        holdout = sample.get("holdout") is True
        if holdout and split not in (None, "", "holdout"):
            errors.append(_err(sid, "SPLIT_CONFLICT", "holdout 与 split 冲突"))
            continue
        if holdout:
            declared[sid] = "holdout"
        elif split:
            declared[sid] = split

    def find(item: str) -> str:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: str, right: str) -> None:
        ra, rb = find(left), find(right)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    def link(groups: dict[str, list[str]]) -> None:
        for members in groups.values():
            head = members[0]
            for other in members[1:]:
                union(head, other)

    by_item, by_sha, by_batch = defaultdict(list), defaultdict(list), defaultdict(list)
    for sample in samples:
        sid = sample["sample_id"]
        group = sample.get("group") or {}
        if group.get("physical_item_id"):
            by_item[str(group["physical_item_id"])].append(sid)
        sha = (sample.get("image") or {}).get("sha256")
        if sha:
            by_sha[str(sha)].append(sid)
        if group.get("capture_batch"):
            by_batch[str(group["capture_batch"])].append(sid)
    link(by_item)
    link(by_sha)
    link(by_batch)

    components: dict[str, list[str]] = defaultdict(list)
    for sid in ids:
        components[find(sid)].append(sid)
    split_of = {}
    auto = 0
    ordered = sorted(components, key=lambda key: min(components[key]))
    for key in ordered:
        members = sorted(components[key])
        chosen = {declared[item] for item in members if item in declared}
        if len(chosen) > 1:
            errors.append(_err(members[0], "SPLIT_CONFLICT", "同一实物或连拍被分到了不同 split: " + ",".join(members)))
            continue
        if len(chosen) == 1:
            bucket = next(iter(chosen))
        else:
            bucket = ("train", "val", "test")[auto % 3]
            auto += 1
        for sid in members:
            split_of[sid] = bucket
    present = set(split_of.values())
    missing = [name for name in ("train", "val", "test") if name not in present]
    return split_of, errors, missing


def publish_tree(dest: Path, fill) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f"{dest.name}.partial"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        payload = fill(tmp)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    if not payload.get("ok", True):
        shutil.rmtree(tmp, ignore_errors=True)
        return payload
    if dest.exists():
        if dest.is_dir():
            shutil.rmtree(dest)
        else:
            dest.unlink()
    tmp.rename(dest)
    return payload


def export_detect(samples: list[dict], out_dir: Path, split_of: dict, *, class_profile: str, images: Path | None, missing_splits: list[str]) -> dict:
    profile = CLASS_PROFILES[class_profile]

    def fill(tmp: Path) -> dict:
        exported = 0
        excluded = []
        negatives = []
        for name in ("train", "val", "test", "holdout"):
            (tmp / "images" / name).mkdir(parents=True, exist_ok=True)
            (tmp / "labels" / name).mkdir(parents=True, exist_ok=True)
        for sample in samples:
            decision = _detect_decision(sample, profile)
            if decision["exclude"]:
                excluded.append({"sample_id": sample.get("sample_id"), "reason": decision["reason"], "instances": decision["instances"]})
                continue
            bucket = split_of[sample["sample_id"]]
            label_path = tmp / "labels" / bucket / f"{_file_stem(sample['sample_id'])}.txt"
            label_path.write_text(decision["text"], encoding="utf-8")
            if images is not None:
                copied = _copy_image(sample, images, tmp / "images" / bucket)
                if not copied:
                    label_path.unlink(missing_ok=True)
                    excluded.append({"sample_id": sample.get("sample_id"), "reason": "IMAGE_MISSING", "instances": []})
                    continue
            if decision["negative"]:
                negatives.append(sample["sample_id"])
            exported += 1
        _write_data_yaml(tmp / "data.yaml", profile["names"])
        (tmp / "classes.txt").write_text("\n".join(profile["names"]) + "\n", encoding="utf-8")
        (tmp / "excluded.json").write_text(json.dumps(excluded, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        manifest = {
            "target": "detect",
            "class_profile": class_profile,
            "classes": {name: index for index, name in enumerate(profile["names"])},
            "role_map": profile["accept"],
            "exported": exported,
            "excluded": excluded,
            "negatives": negatives,
            "splits": split_of,
            "missing_splits": missing_splits,
            "images_copied": images is not None,
        }
        (tmp / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {"ok": True, "exported": exported, "excluded": excluded, "manifest": manifest}

    return publish_tree(out_dir, fill)


def export_templates(samples: list[dict], out_dir: Path, spec_path: Path, observations_path: Path | None) -> dict:
    spec, error = _read_spec(spec_path)
    if error:
        return {"ok": False, "errors": [_err(None, "BAD_SPEC", error)], "exported": 0, "excluded": []}
    observations = _read_jsonl(observations_path) if observations_path else []

    def fill(tmp: Path) -> dict:
        bundle, used = _compile_templates(spec, samples, observations)
        manifest = {
            "target": "templates",
            "exported": len(bundle["templates"]),
            "excluded": used["excluded"],
            "sample_counts": {item["template_id"]: item["baseline"]["sample_count"] for item in bundle["templates"]},
            "observations": len(observations),
        }
        (tmp / "templates.json").write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (tmp / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {"ok": True, "exported": len(bundle["templates"]), "excluded": used["excluded"], "manifest": manifest}

    return publish_tree(out_dir, fill)


def export_uie(samples: list[dict], out_dir: Path, split_of: dict, observations_path: Path | None = None) -> dict:
    """UIE 训练集：content 用 OCR 回放的全行文本，字段 span 在文本里定位。"""
    observations = _read_jsonl(observations_path) if observations_path else []
    ocr_index = _ocr_index(observations)

    def fill(tmp: Path) -> dict:
        buckets = {name: [] for name in ("train", "val", "test", "holdout")}
        excluded = []
        for sample in samples:
            if sample.get("review_status") != "APPROVED":
                excluded.append({"sample_id": sample.get("sample_id"), "reason": "NOT_APPROVED"})
                continue
            rows = _uie_rows(sample, ocr_index)
            if not rows:
                excluded.append({"sample_id": sample.get("sample_id"), "reason": "NO_FIELD_TRUTH"})
                continue
            buckets[split_of[sample["sample_id"]]].extend(rows)
        exported = 0
        for name, rows in buckets.items():
            if not rows:
                continue
            _write_jsonl(tmp / f"{name}.jsonl", rows)
            exported += len(rows)
        manifest = {"target": "uie", "exported": exported, "excluded": excluded, "splits": split_of}
        (tmp / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {"ok": True, "exported": exported, "excluded": excluded, "manifest": manifest}

    return publish_tree(out_dir, fill)


def export_eval(samples: list[dict], out_dir: Path, split_of: dict) -> dict:
    def fill(tmp: Path) -> dict:
        kept = []
        for sample in samples:
            bucket = split_of.get(sample.get("sample_id"))
            if bucket not in {"test", "holdout"} or sample.get("review_status") != "APPROVED":
                continue
            difficult = [item.get("instance_id") for item in sample.get("instances") or [] if item.get("difficult") or item.get("fragment")]
            kept.append({
                "sample_id": sample["sample_id"],
                "eval_split": bucket,
                "schema_version": sample.get("schema_version"),
                "difficulty": {"instances": difficult},
                "expected": _expected(sample),
                "sample": sample,
            })
        _write_jsonl(tmp / "eval.jsonl", kept)
        versions = sorted({str(item.get("schema_version")) for item in kept})
        manifest = {
            "target": "eval",
            "exported": len(kept),
            "excluded": [],
            "schema_versions": versions,
            "splits": {item["sample_id"]: item["eval_split"] for item in kept},
        }
        (tmp / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {"ok": True, "exported": len(kept), "excluded": [], "manifest": manifest}

    return publish_tree(out_dir, fill)


def export_layout(samples: list[dict], out_dir: Path, split_of: dict, review_path: Path, observations_path: Path | None) -> dict:
    """离线版式监督。未复核的结构不记成负例，字段值不写入训练集。"""
    reviews = _read_jsonl(review_path)
    observations = _read_jsonl(observations_path) if observations_path else []
    review_of = {}
    for row in reviews:
        review_of[(row.get("sample_id"), _as_int(row.get("group_id")))] = row
    obs_of = {(row.get("sample_id"), row.get("instance_id")): row for row in observations}

    def fill(tmp: Path) -> dict:
        rows = []
        excluded = []
        for sample in samples:
            digest = _canonical_sha(sample)
            image_sha = (sample.get("image") or {}).get("sha256")
            for inst in sample.get("instances") or []:
                group_id = _instance_group(inst)
                review = review_of.get((sample.get("sample_id"), group_id))
                if review is None:
                    excluded.append({"sample_id": sample.get("sample_id"), "instance_id": inst.get("instance_id"), "reason": "NO_LAYOUT_REVIEW"})
                    continue
                if review.get("annotation_sha256") and review.get("annotation_sha256") != digest:
                    excluded.append({"sample_id": sample.get("sample_id"), "instance_id": inst.get("instance_id"), "reason": "HASH_MISMATCH"})
                    continue
                if review.get("image_sha256") and review.get("image_sha256") != image_sha:
                    excluded.append({"sample_id": sample.get("sample_id"), "instance_id": inst.get("instance_id"), "reason": "HASH_MISMATCH"})
                    continue
                observation = obs_of.get((sample.get("sample_id"), inst.get("instance_id")))
                if not observation:
                    excluded.append({"sample_id": sample.get("sample_id"), "instance_id": inst.get("instance_id"), "reason": "OCR_OBSERVATION_MISSING"})
                    continue
                support = _LAYOUT_SUPPORT.get(review.get("layout_support"))
                structure = _STRUCTURE_REVIEW.get(review.get("structure_review")) if "structure_review" in review else None
                if review.get("structure_review") in (None, ""):
                    structure = None
                if support is None and structure is None:
                    excluded.append({"sample_id": sample.get("sample_id"), "instance_id": inst.get("instance_id"), "reason": "NO_SUPERVISION"})
                    continue
                polygon = ((inst.get("visible_regions") or [{}])[0].get("outer")) or []
                rows.append({
                    "sample_id": sample.get("sample_id"),
                    "instance_id": inst.get("instance_id"),
                    "group_id": group_id,
                    "split": split_of.get(sample.get("sample_id")),
                    "image_path": (sample.get("image") or {}).get("path"),
                    "image_sha256": image_sha,
                    "layout_family": review.get("layout_family"),
                    "layout_support": support,
                    "structure_complete": structure,
                    "polygon_raw": polygon,
                    "ocr_signature": observation.get("ocr_signature"),
                    "geometry_profile_version": observation.get("geometry_profile_version"),
                    "blocks": [
                        {
                            "text": block.get("text") or "",
                            "confidence": block.get("confidence"),
                            "polygon_raw": block.get("polygon_raw"),
                            "polygon_roi": block.get("polygon_roi"),
                            "region": block.get("region"),
                        }
                        for block in observation.get("blocks") or []
                    ],
                })
        _write_jsonl(tmp / "records.jsonl", rows)
        manifest = {
            "target": "layout",
            "exported": len(rows),
            "excluded": excluded,
            "preprocess_version": "layout-raster-v1",
        }
        (tmp / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {"ok": True, "exported": len(rows), "excluded": excluded, "manifest": manifest}

    return publish_tree(out_dir, fill)


def replay_ocr(
    samples: list[dict],
    images_dir: Path,
    *,
    reader=None,
    ocr_url: str = "",
    ocr_signature: str = "",
    geometry_path: Path | None = None,
) -> list[dict]:
    """对已复核、可作基线的供应商贴纸跑实际裁剪和当前 OCR，不用人工框数充当 OCR 块数。"""
    geometry = _load_geometry(geometry_path)
    rows = []
    for sample in samples:
        if sample.get("review_status") != "APPROVED":
            continue
        image_path = _resolve_under(images_dir, (sample.get("image") or {}).get("path") or "")
        for inst in sample.get("instances") or []:
            if not _baseline_instance(inst):
                continue
            rows.append(_replay_instance(sample, inst, image_path, geometry, reader=reader, ocr_url=ocr_url, ocr_signature=ocr_signature))
    return rows


def _replay_instance(sample, inst, image_path, geometry, *, reader, ocr_url: str, ocr_signature: str) -> dict:
    base = {
        "sample_id": sample.get("sample_id"),
        "instance_id": inst.get("instance_id"),
        "template_id": inst.get("template_id"),
        "role": inst.get("role"),
        "image_sha256": (sample.get("image") or {}).get("sha256"),
        "geometry_profile_version": geometry.get("version"),
        "line_builder_version": LINE_BUILDER_VERSION,
        "ocr_signature": ocr_signature or None,
        "crop_status": "UNAVAILABLE",
        "ocr_status": "UNAVAILABLE",
        "block_count": None,
        "line_count": None,
        "anchors": [],
        "blocks": [],
    }
    if image_path is None or not image_path.is_file():
        base["crop_reason"] = "IMAGE_MISSING"
        return base
    try:
        bgr = load_bgr(image_path)
    except Exception:
        base["crop_reason"] = "IMAGE_MISSING"
        return base
    height, width = bgr.shape[:2]
    expected = sample.get("image") or {}
    if expected.get("width") != width or expected.get("height") != height:
        base["crop_reason"] = "SIZE_MISMATCH"
        return base
    outer = ((inst.get("visible_regions") or [{}])[0].get("outer")) or []
    if len(outer) < 3:
        base["crop_reason"] = "MISSING_BOX"
        return base
    refined = refine_boundary(bgr, outer, geometry)
    polygon = refined.get("polygon_raw") or outer
    occluders = [item.get("outer") or [] for item in inst.get("occluded_regions") or []]
    ambiguous = [item.get("outer") or [] for item in inst.get("ambiguous_regions") or []]
    mask = build_visible_mask(width, height, polygon, occluders, ambiguous)
    warped = warp_safe_roi(bgr, polygon, mask, geometry)
    base["geometry_source"] = refined.get("geometry_source")
    base["crop_status"] = warped.get("crop_status")
    base["crop_reason"] = warped.get("reason")
    if warped.get("crop_status") != "READY":
        return base
    raw_to_roi = warped["raw_to_roi"]
    body = apply_polygon(raw_to_roi, polygon)
    base["roi_size_px"] = warped.get("roi_size_px")
    base["anchors"] = [_anchor_observation(anchor, inst, raw_to_roi, body, None) for anchor in inst.get("anchors") or []]
    blocks, notes, status = _run_ocr(warped["image"], raw_to_roi, warped["roi_to_raw"], reader=reader, ocr_url=ocr_url)
    base["ocr_status"] = status
    if status != "OK":
        base["ocr_notes"] = notes
        return base
    prepared = []
    for block in blocks:
        item = dict(block)
        item["polygon_raw"] = block.get("polygon_roi") or block.get("polygon_raw") or [[0, 0], [1, 0], [1, 1]]
        prepared.append(item)
    lines = _group_lines(prepared)
    base["block_count"] = len([item for item in prepared if (item.get("text") or "").strip()])
    base["line_count"] = len(lines)
    base["blocks"] = [
        {
            "text": item.get("text") or "",
            "confidence": item.get("confidence"),
            "line_id": item.get("line_id"),
            "polygon_roi": item.get("polygon_raw"),
            "region": _norm_region(item["polygon_raw"], polygon_bounds(body)) if _bounds_ok(body) else None,
        }
        for item in prepared
    ]
    base["anchors"] = [
        _anchor_observation(anchor, inst, raw_to_roi, body, prepared)
        for anchor in inst.get("anchors") or []
    ]
    return base


def _run_ocr(roi, raw_to_roi, roi_to_raw, *, reader, ocr_url: str):
    if reader is not None:
        blocks, notes = reader(roi, raw_to_roi, roi_to_raw)
        return blocks or [], notes or [], "OK"
    if not ocr_url:
        return [], [], "UNAVAILABLE"
    from types import SimpleNamespace

    from mie.adapters import _call_ocr_http

    settings = SimpleNamespace(
        ocr_base_url=ocr_url,
        demo_stage_budget_ms=30_000,
        ocr_http_jpeg_quality=85,
        ocr_http_transport="binary",
    )
    blocks, notes, _timings = _call_ocr_http(settings, roi, roi_to_raw)
    failed = any((item.get("code") == "OCR_ENGINE_ERROR") for item in notes or [])
    return blocks or [], notes or [], "FAILED" if failed else "OK"


def _anchor_observation(anchor, inst, raw_to_roi, body, ocr_blocks):
    block = next((item for item in inst.get("blocks") or [] if item.get("block_id") == anchor.get("block_id")), None)
    region = None
    if block and block.get("polygon_raw") and _bounds_ok(body):
        try:
            mapped = apply_polygon(raw_to_roi, block["polygon_raw"])
            region = _round_region(_norm_region(mapped, polygon_bounds(body)))
        except (ValueError, ZeroDivisionError):
            region = None
    matched = None
    ocr_region = None
    text = (block or {}).get("text") or ""
    if ocr_blocks and text:
        token = text.casefold()
        for item in ocr_blocks:
            if token and token in (item.get("text") or "").casefold():
                matched = text
                if _bounds_ok(body):
                    ocr_region = _round_region(_norm_region(item["polygon_raw"], polygon_bounds(body)))
                break
    return {
        "key": anchor.get("key"),
        "annotation_region": region,
        "ocr_region": ocr_region,
        "matched": matched is not None,
        "matched_text": matched,
    }


def _compile_templates(spec: dict, samples: list[dict], observations: list[dict]) -> tuple[dict, dict]:
    by_template = defaultdict(list)
    for sample in samples:
        if sample.get("review_status") != "APPROVED":
            continue
        for inst in sample.get("instances") or []:
            if inst.get("template_id") and inst.get("baseline_eligible") is True and not inst.get("difficult"):
                by_template[inst["template_id"]].append((sample, inst))
    obs_by_template = defaultdict(list)
    for item in observations:
        if item.get("template_id"):
            obs_by_template[item["template_id"]].append(item)
    compiled = []
    excluded = []
    for template in spec.get("templates") or []:
        tid = template["template_id"]
        instances = by_template.get(tid) or []
        obs = [item for item in obs_by_template.get(tid) or [] if item.get("ocr_status") == "OK" and isinstance(item.get("block_count"), int)]
        anchors = []
        for anchor in template.get("anchors") or []:
            region = anchor.get("region")
            source = "spec" if region else None
            if region is None:
                region, source = _median_anchor_region(anchor.get("key"), instances, obs_by_template.get(tid) or [])
            anchors.append({
                "key": anchor.get("key"),
                "aliases": list(anchor.get("aliases") or []),
                "region": _round_region(region) if region else None,
                "required": bool(anchor.get("required", False)),
                "region_source": source,
            })
        fields = {}
        for key, rule in (template.get("fields") or {}).items():
            item = {
                "anchor": rule.get("anchor"),
                "relation": rule.get("relation") or "same_line_right",
                "exclude_anchors": list(rule.get("exclude_anchors") or []),
            }
            if rule.get("value_region"):
                item["value_region"] = _round_region(rule["value_region"])
                item["region_source"] = "spec"
            else:
                region, source = _median_field_region(key, instances, obs_by_template.get(tid) or [])
                if region:
                    item["value_region"] = _round_region(region)
                    item["region_source"] = source
            fields[key] = item
        counts = [item["block_count"] for item in obs]
        lines = [item["line_count"] for item in obs if isinstance(item.get("line_count"), int)]
        baseline = dict(template.get("baseline") or {})
        baseline["version"] = baseline.get("version") or f"{tid}-baseline-1"
        baseline["sample_count"] = len(instances)
        baseline["block_count"] = [min(counts), max(counts)] if counts else None
        baseline["line_count"] = [min(lines), max(lines)] if lines else None
        compiled.append({
            "template_id": tid,
            "version": str(template.get("version") or "1"),
            "role": template.get("role"),
            "anchors": anchors,
            "fields": fields,
            "baseline": baseline,
        })
        if not instances:
            excluded.append({"template_id": tid, "reason": "NO_BASELINE_SAMPLE"})
    compatibility = dict(spec.get("compatibility") or {})
    compatibility.setdefault("line_builder_version", LINE_BUILDER_VERSION)
    compatibility.setdefault("coord_space", "rectified_label_body_normalized")
    bundle = {
        "schema_version": 2,
        "bundle_version": spec.get("bundle_version") or "unpublished",
        "compatibility": compatibility,
        "templates": compiled,
    }
    return bundle, {"excluded": excluded}


def _median_anchor_region(key, instances, observations):
    regions = []
    for item in observations:
        if item.get("crop_status") != "READY":
            continue
        for anchor in item.get("anchors") or []:
            if anchor.get("key") == key and anchor.get("annotation_region"):
                regions.append(anchor["annotation_region"])
    if regions:
        return _median_region(regions), "replay"
    raw = []
    for _sample, inst in instances:
        bbox = inst.get("bbox_raw")
        block_id = next((item.get("block_id") for item in inst.get("anchors") or [] if item.get("key") == key), None)
        block = next((item for item in inst.get("blocks") or [] if item.get("block_id") == block_id), None)
        if bbox and block and block.get("polygon_raw"):
            raw.append(_norm_region(block["polygon_raw"], bbox))
    if raw:
        return _median_region(raw), "annotation_bbox"
    return None, None


def _median_field_region(key, instances, observations):
    del observations
    raw = []
    for _sample, inst in instances:
        bbox = inst.get("bbox_raw")
        field = next((item for item in inst.get("fields") or [] if item.get("key") == key and item.get("readability") == "READABLE"), None)
        if not bbox or not field:
            continue
        block_ids = [span.get("block_id") for span in field.get("spans") or []]
        points = []
        for block in inst.get("blocks") or []:
            if block.get("block_id") in block_ids:
                points.extend(block.get("polygon_raw") or [])
        if points:
            raw.append(_norm_region(points, bbox))
    if raw:
        return _median_region(raw), "annotation_bbox"
    return None, None


def _uie_rows(sample: dict, ocr_index: dict | None = None) -> list[dict]:
    rows = []
    for inst in sample.get("instances") or []:
        observation = (ocr_index or {}).get((sample.get("sample_id"), inst.get("instance_id")))
        content, char_map, by_id, regions = _uie_content(inst, observation)
        if not content:
            continue
        for field in inst.get("fields") or []:
            key = field.get("key")
            if key not in FIELD_KEYS:
                continue
            if field.get("readability") in _SKIP_FIELD:
                continue
            value = field.get("value_raw") or ""
            if not value:
                continue
            if by_id:
                span = _locate_in_ocr(content, char_map, by_id, regions, value, _annotation_center(inst, field))
            else:
                span = _content_span(char_map, field.get("spans") or [], value)
            if span is None:
                continue
            start, end = span
            if content[start:end] != value:
                continue
            rows.append({
                "content": content,
                "prompt": _field_prompt(key),
                "result_list": [{"text": value, "start": start, "end": end}],
                "sample_id": sample.get("sample_id"),
                "instance_id": inst.get("instance_id"),
                "field": key,
            })
    return rows


def _ocr_index(observations: list[dict] | None) -> dict:
    index = {}
    for row in observations or []:
        if row.get("ocr_status") != "OK" or not row.get("blocks"):
            continue
        index[(row.get("sample_id"), row.get("instance_id"))] = row
    return index


def _uie_content(inst: dict, observation: dict | None):
    """优先用 OCR 回放块重建 content；没有回放时退回标注块。"""
    if observation:
        blocks = [
            {
                **block,
                "block_id": block.get("block_id") or "O%03d" % index,
                "polygon_raw": block.get("polygon_roi") or block.get("polygon_raw"),
            }
            for index, block in enumerate(observation.get("blocks") or [])
        ]
        content, char_map = _serialize_lines(blocks)
        by_id = {block["block_id"]: block for block in blocks if block.get("block_id")}
        regions = {
            block_id: block.get("region") or _polygon_region(block.get("polygon_raw"))
            for block_id, block in by_id.items()
        }
        if content:
            return content, char_map, by_id, regions
    content, char_map = _serialize_blocks(inst.get("blocks") or [])
    return content, char_map, {}, {}


def _serialize_blocks(blocks: list[dict]) -> tuple[str, list]:
    usable = []
    for block in blocks:
        if not (block.get("text") or "").strip():
            continue
        if not block.get("polygon_raw"):
            continue
        usable.append(block)
    return _serialize_lines(usable)


def _serialize_lines(blocks: list[dict]) -> tuple[str, list]:
    usable = [block for block in blocks if (block.get("text") or "").strip() and block.get("polygon_raw")]
    if not usable:
        return "", []
    lines = _group_lines(usable)
    parts = []
    char_map = []
    for index, line in enumerate(lines):
        if index:
            parts.append("\n")
            char_map.append(None)
        text, local = _join_line(line["blocks"])
        parts.append(text)
        char_map.extend(local)
    return "".join(parts), char_map


def _polygon_region(points) -> list[float] | None:
    if not points:
        return None
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return [min(xs), min(ys), max(xs), max(ys)]


def _annotation_center(inst: dict, field: dict):
    """字段标注块在整个标签范围内的归一化中心，用来消歧重复值。"""
    block_ids = [span.get("block_id") for span in field.get("spans") or []]
    block = next((item for item in inst.get("blocks") or [] if item.get("block_id") in block_ids), None)
    outer = ((inst.get("visible_regions") or [{}])[0].get("outer")) or []
    if not block or len(outer) < 3:
        return None
    poly = block.get("polygon_raw") or []
    if len(poly) < 3:
        return None
    xs = [point[0] for point in outer]
    ys = [point[1] for point in outer]
    left, top, right, bottom = min(xs), min(ys), max(xs), max(ys)
    box = _polygon_region(poly)
    return (
        ((box[0] + box[2]) / 2.0 - left) / max(1.0, right - left),
        ((box[1] + box[3]) / 2.0 - top) / max(1.0, bottom - top),
    )


def _tolerant_spans(content: str, value: str) -> list[tuple[int, int]]:
    """在 content 里找 value，允许字与字之间夹空格/换行（OCR 会把一行拆成多块）。"""
    spans = []
    total = len(value)
    if not total:
        return spans
    for start, char in enumerate(content):
        if char != value[0]:
            continue
        cursor = start
        matched = 0
        while matched < total and cursor < len(content):
            if content[cursor] == value[matched]:
                matched += 1
                cursor += 1
            elif content[cursor] in " \t\u00a0\r\n":
                cursor += 1
            else:
                break
        if matched == total:
            spans.append((start, cursor))
    return spans


def _locate_in_ocr(content: str, char_map: list, by_id: dict, regions: dict, value: str, target):
    hits = _tolerant_spans(content, value)
    if not hits:
        return None
    if len(hits) == 1:
        return hits[0]
    return _best_hit(hits, char_map, regions, target)


def _best_hit(hits, char_map, regions, target):
    if target is None:
        return hits[0]
    best = None
    for start, end in hits:
        marks = [char_map[index] for index in range(start, min(end, len(char_map))) if index < len(char_map) and char_map[index]]
        centers = [regions.get(mark[0]) for mark in marks]
        centers = [region for region in centers if region]
        if not centers:
            continue
        cx = sum((region[0] + region[2]) / 2.0 for region in centers) / len(centers)
        cy = sum((region[1] + region[3]) / 2.0 for region in centers) / len(centers)
        distance = ((cx - target[0]) ** 2 + (cy - target[1]) ** 2) ** 0.5
        if best is None or distance < best[0]:
            best = (distance, (start, end))
    return best[1] if best else hits[0]


def _content_span(char_map: list, spans: list[dict], value: str):
    if not spans:
        return None
    needed = []
    for span in spans:
        block_id = span.get("block_id")
        start, end = span.get("start"), span.get("end")
        if not isinstance(start, int) or not isinstance(end, int):
            return None
        needed.extend((block_id, offset) for offset in range(start, end))
    if not needed:
        return None
    positions = []
    cursor = 0
    for mark in needed:
        while cursor < len(char_map) and char_map[cursor] != mark:
            cursor += 1
        if cursor >= len(char_map):
            return None
        positions.append(cursor)
        cursor += 1
    start, end = positions[0], positions[-1] + 1
    return start, end


def _detect_decision(sample: dict, profile: dict) -> dict:
    sid = sample.get("sample_id")
    if sample.get("split") == "holdout" or sample.get("holdout") is True:
        return {"exclude": True, "reason": "HOLDOUT", "instances": [], "text": "", "negative": False}
    if sample.get("review_status") != "APPROVED":
        return {"exclude": True, "reason": "NOT_APPROVED", "instances": [], "text": "", "negative": False}
    instances = sample.get("instances") or []
    if not instances:
        coverage = (sample.get("annotation_coverage") or {}).get("detect")
        if coverage == "COMPLETE":
            return {"exclude": False, "reason": None, "instances": [], "text": "", "negative": True}
        return {"exclude": True, "reason": "UNCONFIRMED_EMPTY", "instances": [], "text": "", "negative": False}
    unknown = [item.get("instance_id") for item in instances if profile["accept"].get(item.get("role")) is None]
    if unknown:
        return {"exclude": True, "reason": "UNKNOWN_ROLE", "instances": unknown, "text": "", "negative": False}
    difficult = [item.get("instance_id") for item in instances if item.get("difficult") or item.get("fragment")]
    if difficult:
        return {"exclude": True, "reason": "DIFFICULT", "instances": difficult, "text": "", "negative": False}
    width = sample["image"]["width"]
    height = sample["image"]["height"]
    rows = []
    missing = []
    for inst in instances:
        points = []
        for region in inst.get("visible_regions") or []:
            points.extend(region.get("outer") or [])
        if len(points) < 3:
            missing.append(inst.get("instance_id"))
            continue
        x1, y1, x2, y2 = polygon_bounds(points)
        bw = (x2 - x1) / width
        bh = (y2 - y1) / height
        if bw <= 0 or bh <= 0:
            missing.append(inst.get("instance_id"))
            continue
        name = profile["accept"][inst["role"]]
        index = profile["names"].index(name)
        cx = ((x1 + x2) / 2) / width
        cy = ((y1 + y2) / 2) / height
        rows.append(f"{index} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    if missing:
        return {"exclude": True, "reason": "MISSING_BOX", "instances": missing, "text": "", "negative": False}
    return {"exclude": False, "reason": None, "instances": [], "text": ("\n".join(rows) + "\n") if rows else "", "negative": False}


def _expected(sample: dict) -> list[dict]:
    rows = []
    for inst in sample.get("instances") or []:
        rows.append({
            "instance_id": inst.get("instance_id"),
            "role": inst.get("role"),
            "fields": [
                {"key": field.get("key"), "value_raw": field.get("value_raw"), "readability": field.get("readability")}
                for field in inst.get("fields") or []
            ],
        })
    return rows


def _baseline_instance(inst: dict) -> bool:
    return bool(inst.get("template_id")) and inst.get("baseline_eligible") is True and not inst.get("difficult") and inst.get("role") == "supplier"


def _copy_image(sample: dict, images: Path, dest_dir: Path) -> bool:
    source = _resolve_under(images, (sample.get("image") or {}).get("path") or "")
    if source is None or not source.is_file():
        return False
    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest_dir / f"{_file_stem(sample['sample_id'])}{source.suffix.lower()}")
    return True


def _resolve_under(root: Path, rel: str) -> Path | None:
    if not rel:
        return None
    raw = rel.replace("\\", "/")
    if raw.startswith("/") or raw.startswith("../") or "/../" in f"/{raw}" or (len(raw) >= 2 and raw[1] == ":"):
        return None
    path = (root / raw).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError:
        return None
    return path


def _read_spec(path: Path):
    if path is None or not path.is_file():
        return None, "模板导出需要 --spec"
    try:
        spec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"模板规格无法读取: {exc}"
    templates = spec.get("templates") if isinstance(spec, dict) else None
    if not isinstance(templates, list) or not templates:
        return None, "模板规格缺少 templates"
    seen = set()
    for item in templates:
        tid = item.get("template_id") if isinstance(item, dict) else None
        if not tid or tid in seen:
            return None, "模板 ID 缺失或重复"
        seen.add(tid)
    return spec, None


def _write_data_yaml(path: Path, names: list[str]) -> None:
    lines = ["path: .", "train: images/train", "val: images/val", "test: images/test", "names:"]
    for index, name in enumerate(names):
        lines.append(f"  {index}: {name}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _median_region(regions: list[list[float]]) -> list[float]:
    return [_median([float(item[index]) for item in regions]) for index in range(4)]


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def _norm_region(points, bounds) -> list[float]:
    x1, y1, x2, y2 = polygon_bounds(points)
    bx1, by1, bx2, by2 = bounds
    width = max(float(bx2) - float(bx1), 1e-6)
    height = max(float(by2) - float(by1), 1e-6)
    return [(float(x1) - float(bx1)) / width, (float(y1) - float(by1)) / height, (float(x2) - float(bx1)) / width, (float(y2) - float(by1)) / height]


def _round_region(region) -> list[float]:
    return [round(float(value), 4) for value in region]


def _bounds_ok(points) -> bool:
    if not points or len(points) < 2:
        return False
    x1, y1, x2, y2 = polygon_bounds(points)
    return x2 > x1 and y2 > y1


def _file_stem(sample_id: str) -> str:
    return str(sample_id).replace("\\", "_").replace("/", "_").replace(":", "_")


def _load_geometry(path: Path | None) -> dict:
    from mie.config import Settings

    chosen = Path(path) if path else Settings.from_env().geometry_profile
    return json.loads(chosen.read_text(encoding="utf-8"))


def _instance_group(inst: dict) -> int | None:
    return _as_int(inst.get("group_id")) if inst.get("group_id") not in (None, "") else _group_from_instance(inst.get("instance_id"))


def _group_from_instance(instance_id) -> int | None:
    text = str(instance_id or "")
    if text.startswith("G") and text[1:].isdigit():
        return int(text[1:])
    return _as_int(instance_id)


def _as_int(value) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _canonical_sha(sample: dict) -> str:
    raw = json.dumps(sample, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows), encoding="utf-8")


def _err(sample_id, code, message) -> dict:
    return {"sample_id": sample_id, "instance_id": None, "code": code, "message": message}
