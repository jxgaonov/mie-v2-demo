from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from mie.tools.annotations import export_samples, validate_samples
from mie.tools.dataset import replay_ocr
from mie.tools.xany import DETECT_CLASSES, PREDEFINED_CLASSES, ROLE_ALIASES, import_xany


ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "labeling" / "xany" / "batch-01"


def test_label_files_match_the_importer_contract():
    classes = (BATCH / "classes.txt").read_text(encoding="utf-8").splitlines()
    detect = (BATCH / "classes_detect.txt").read_text(encoding="utf-8").splitlines()
    aliases = json.loads((BATCH / "label_aliases.json").read_text(encoding="utf-8"))
    assert classes == PREDEFINED_CLASSES
    assert detect == DETECT_CLASSES
    assert aliases == ROLE_ALIASES


def test_shipped_batch_imports_and_exports(tmp_path: Path):
    _render_batch_images()
    out = tmp_path / "samples.jsonl"
    report = import_xany(BATCH / "images", BATCH / "xany", out, meta_path=BATCH / "sample_meta.csv", aliases_path=BATCH / "label_aliases.json")
    assert report["ok"], report["blocking"]
    again = import_xany(BATCH / "images", BATCH / "xany", tmp_path / "samples-again.jsonl", meta_path=BATCH / "sample_meta.csv")
    assert again["ok"]
    assert out.read_bytes() == (tmp_path / "samples-again.jsonl").read_bytes()
    samples = {item["sample_id"]: item for item in _read(out)}
    supplier = samples["A001"]["instances"][0]
    assert supplier["role"] == "supplier"
    assert supplier["bbox_raw"] == [160, 240, 960, 720]
    assert supplier["template_id"] == "SUP-A-V1"
    assert supplier["fields"][0]["key"] == "batch_no"
    assert supplier["fields"][0]["spans"] == [{"block_id": "G1-B02", "start": 0, "end": 5}]
    assert samples["A001"]["image"]["coord_space"] == "raw_exif_applied"
    roles = [item["role"] for item in samples["B002"]["instances"]]
    assert roles == ["supplier", "stk", "ppr"]
    assert [item["payload"] for item in samples["B002"]["codes"]] == ["SUP-QR-1", "STK-1008"]
    assert samples["B002"]["instances"][1]["occluded_regions"]
    assert samples["C003"]["instances"][0]["difficult"] is True
    assert validate_samples(out) == []

    detected = export_samples(out, "detect", tmp_path / "detect", class_profile="three-role", images=BATCH / "images")
    assert detected["ok"]
    yaml_text = (tmp_path / "detect" / "data.yaml").read_text(encoding="utf-8")
    assert "train: images/train" in yaml_text
    assert "val: images/val" in yaml_text
    assert "test: images/test" in yaml_text
    label = (tmp_path / "detect" / "labels" / "train" / "A001.txt").read_text(encoding="utf-8").strip()
    assert label == "0 0.350000 0.400000 0.500000 0.400000"
    assert (tmp_path / "detect" / "images" / "train" / "A001.png").is_file()
    excluded = json.loads((tmp_path / "detect" / "excluded.json").read_text(encoding="utf-8"))
    assert any(item["sample_id"] == "C003" and item["reason"] == "DIFFICULT" for item in excluded)
    assert not (tmp_path / "detect" / "labels" / "test" / "C003.txt").exists()
    b002 = (tmp_path / "detect" / "labels" / "val" / "B002.txt").read_text(encoding="utf-8").strip().splitlines()
    assert [line.split()[0] for line in b002] == ["0", "1", "2"]

    evaluated = export_samples(out, "eval", tmp_path / "eval")
    assert evaluated["ok"]
    eval_ids = [json.loads(line)["sample_id"] for line in (tmp_path / "eval" / "eval.jsonl").read_text(encoding="utf-8").splitlines()]
    assert eval_ids == ["C003"]

    retired = export_samples(out, "templates", tmp_path / "templates", spec=BATCH / "template_specs.json")
    assert not retired["ok"]
    assert retired["errors"][0]["code"] == "TEMPLATE_EXPORT_RETIRED"
    review = tmp_path / "layout_review.jsonl"
    review.write_text(json.dumps({
        "sample_id": "A001",
        "group_id": 1,
        "layout_family": "SUP-A-L01",
        "layout_support": "SUPPORTED",
        "structure_review": "VISIBLE_COMPLETE",
    }, ensure_ascii=False) + "\n", encoding="utf-8")
    observed = tmp_path / "layout_ocr.jsonl"
    observed.write_text(json.dumps({
        "sample_id": "A001",
        "instance_id": "G1",
        "ocr_signature": "ocr-test",
        "geometry_profile_version": "geometry-demo-1",
        "blocks": [{"text": "批次号", "confidence": 0.95, "polygon_roi": [[8, 8], [40, 8], [40, 20], [8, 20]]}],
    }, ensure_ascii=False) + "\n", encoding="utf-8")
    laid = export_samples(out, "layout", tmp_path / "layout", review=review, ocr_observations=observed)
    assert laid["ok"], laid
    record = json.loads((tmp_path / "layout" / "records.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert record["layout_support"] == 1
    assert record["structure_complete"] == 1
    assert record["layout_family"] == "SUP-A-L01"
    assert "00123" not in (tmp_path / "layout" / "records.jsonl").read_text(encoding="utf-8")


def test_two_point_rectangle_and_detect_migration_keep_tpx(tmp_path: Path):
    images, annotations = tmp_path / "images", tmp_path / "xany"
    images.mkdir()
    annotations.mkdir()
    _png(images / "old.png", 400, 300)
    (annotations / "old.json").write_text(json.dumps({
        "imageWidth": 400,
        "imageHeight": 300,
        "shapes": [{
            "label": "tpx_label",
            "shape_type": "rectangle",
            "points": [[10, 20], [110, 160]],
            "description": "",
            "difficult": False,
        }],
    }), encoding="utf-8")
    _meta(tmp_path / "meta.csv", "old.png,old,PACK-1,B1,SUP,train,APPROVED,detect_complete;fields_absent")
    blocked = import_xany(images, annotations, tmp_path / "no.jsonl", meta_path=tmp_path / "meta.csv")
    assert not blocked["ok"]
    assert any(item["code"] == "UNGROUPED_MAIN" for item in blocked["blocking"])
    assert not (tmp_path / "no.jsonl").exists()

    report = import_xany(images, annotations, tmp_path / "samples.jsonl", meta_path=tmp_path / "meta.csv", detect_migration=True)
    assert report["ok"], report["blocking"]
    sample = _read(tmp_path / "samples.jsonl")[0]
    assert sample["instances"][0]["role"] == "tpx"
    assert sample["instances"][0]["bbox_raw"] == [10, 20, 110, 160]
    three = export_samples(tmp_path / "samples.jsonl", "detect", tmp_path / "three", class_profile="three-role")
    two = export_samples(tmp_path / "samples.jsonl", "detect", tmp_path / "two", class_profile="two-role")
    assert any(item["reason"] == "UNKNOWN_ROLE" for item in json.loads((tmp_path / "three" / "excluded.json").read_text(encoding="utf-8")))
    assert not list((tmp_path / "three" / "labels").rglob("old.txt"))
    label = next((tmp_path / "two" / "labels").rglob("old.txt")).read_text(encoding="utf-8")
    assert label.startswith("1 ")
    assert three["ok"] and two["ok"]


def test_import_blocks_bad_geometry_names_and_hashes(tmp_path: Path):
    images, annotations = tmp_path / "images", tmp_path / "xany"
    (images / "a").mkdir(parents=True)
    (images / "b").mkdir()
    annotations.mkdir()
    _png(images / "a" / "same.png", 40, 40)
    _png(images / "b" / "same.png", 40, 40)
    (annotations / "same.json").write_text(_box_json(40, 40), encoding="utf-8")
    report = import_xany(images, annotations, tmp_path / "samples.jsonl")
    assert any(item["code"] == "NAME_CONFLICT" for item in report["blocking"])
    assert not (tmp_path / "samples.jsonl").exists()

    images2, ann2 = tmp_path / "images2", tmp_path / "xany2"
    images2.mkdir()
    ann2.mkdir()
    _png(images2 / "bad.png", 30, 20)
    (ann2 / "bad.json").write_text(_box_json(10, 10), encoding="utf-8")
    (ann2 / "bad.json").write_text(json.dumps({
        "imageWidth": 10,
        "imageHeight": 10,
        "shapes": [{
            "label": "supplier",
            "group_id": 1,
            "points": [[0, 0], [8, 8]],
            "shape_type": "rectangle",
            "description": "",
            "difficult": False,
        }, {
            "label": "supplier",
            "group_id": 1,
            "points": [[1, 1], [6, 6]],
            "shape_type": "rectangle",
            "description": "",
            "difficult": False,
        }],
    }), encoding="utf-8")
    sized = import_xany(images2, ann2, tmp_path / "sized.jsonl")
    assert any(item["code"] == "SIZE_MISMATCH" for item in sized["blocking"])

    _png(images2 / "pair.png", 80, 60)
    (ann2 / "pair.json").write_text(json.dumps({
        "imageWidth": 80,
        "imageHeight": 60,
        "shapes": [
            {"label": "supplier", "group_id": 1, "points": [[5, 5], [40, 40]], "shape_type": "rectangle", "description": "", "difficult": False},
            {"label": "anchor_batch", "group_id": 9, "points": [[8, 8], [20, 16]], "shape_type": "rectangle", "description": "批次号", "difficult": False},
        ],
    }), encoding="utf-8")
    orphan = import_xany(images2, ann2, tmp_path / "orphan.jsonl")
    assert any(item["code"] == "ORPHAN_SHAPE" for item in orphan["blocking"])

    meta = tmp_path / "escape.csv"
    meta.write_text("image_relpath,sample_id\n../secret.png,S\n", encoding="utf-8")
    escaped = import_xany(images2, ann2, tmp_path / "escape.jsonl", meta_path=meta)
    assert any(item["code"] == "PATH_ESCAPE" for item in escaped["blocking"])


def test_ambiguous_fields_are_not_concatenated_and_checked_is_not_approval(tmp_path: Path):
    images, annotations = tmp_path / "images", tmp_path / "xany"
    images.mkdir()
    annotations.mkdir()
    _png(images / "dup.png", 200, 120)
    (annotations / "dup.json").write_text(json.dumps({
        "imageWidth": 200,
        "imageHeight": 120,
        "checked": True,
        "shapes": [
            {"label": "supplier", "group_id": 1, "points": [[10, 10], [180, 100]], "shape_type": "rectangle", "description": "", "difficult": False},
            {"label": "field_batch_no", "group_id": 1, "points": [[20, 20], [60, 40]], "shape_type": "rectangle", "description": "001", "difficult": False},
            {"label": "field_batch_no", "group_id": 1, "points": [[70, 20], [120, 40]], "shape_type": "rectangle", "description": "23", "difficult": False},
        ],
    }), encoding="utf-8")
    report = import_xany(images, annotations, tmp_path / "samples.jsonl")
    assert report["ok"]
    assert any(item["code"] == "AMBIGUOUS_FIELD" for item in report["review"])
    sample = _read(tmp_path / "samples.jsonl")[0]
    assert sample["review_status"] == "CHECKED"
    field = sample["instances"][0]["fields"][0]
    assert field["readability"] == "AMBIGUOUS"
    assert field["value_raw"] == ""
    assert "00123" not in json.dumps(field, ensure_ascii=False)


def test_detect_negatives_missing_boxes_and_linked_splits(tmp_path: Path):
    empty = _approved("E", [])
    empty["annotation_coverage"] = {"detect": "COMPLETE", "fields": "ABSENT"}
    pending = _approved("P", [])
    pending["review_status"] = "PENDING"
    pending["annotation_coverage"] = {"detect": "COMPLETE", "fields": "ABSENT"}
    missing = _approved("M", [{
        "instance_id": "G1",
        "role": "supplier",
        "visible_regions": [],
        "occluded_regions": [],
        "ambiguous_regions": [],
        "blocks": [],
        "fields": [],
    }])
    hard = _approved("H", [_box_instance("supplier")])
    hard["instances"][0]["difficult"] = True
    linked = []
    for index, (sid, batch, item) in enumerate((("L1", "B1", "P1"), ("L2", "B1", "P2"), ("L3", "B2", "P2")), start=1):
        sample = _approved(sid, [_box_instance("supplier")])
        sample["group"] = {"capture_batch": batch, "physical_item_id": item, "supplier": "S"}
        sample["image"]["sha256"] = f"{index:064x}"
        linked.append(sample)
    conflict_a = _approved("C1", [_box_instance("stk")])
    conflict_b = _approved("C2", [_box_instance("ppr")])
    conflict_a["group"]["capture_batch"] = "SAME"
    conflict_b["group"]["capture_batch"] = "SAME"
    conflict_a["image"]["sha256"] = "ab" * 32
    conflict_b["image"]["sha256"] = "cd" * 32
    conflict_a["split"] = "train"
    conflict_b["split"] = "test"
    path = tmp_path / "samples.jsonl"
    path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in [empty, pending, missing, hard, *linked]), encoding="utf-8")
    exported = export_samples(path, "detect", tmp_path / "out", class_profile="three-role")
    assert exported["ok"]
    assert exported["manifest"]["splits"]["L1"] == exported["manifest"]["splits"]["L2"] == exported["manifest"]["splits"]["L3"]
    negatives = list((tmp_path / "out" / "labels").rglob("E.txt"))
    assert len(negatives) == 1
    assert negatives[0].read_text(encoding="utf-8") == ""
    assert not list((tmp_path / "out" / "labels").rglob("P.txt"))
    assert not list((tmp_path / "out" / "labels").rglob("M.txt"))
    assert not list((tmp_path / "out" / "labels").rglob("H.txt"))
    reasons = {item["sample_id"]: item["reason"] for item in json.loads((tmp_path / "out" / "excluded.json").read_text(encoding="utf-8"))}
    assert reasons["P"] == "NOT_APPROVED"
    assert reasons["M"] == "MISSING_BOX"
    assert reasons["H"] == "DIFFICULT"
    bad = tmp_path / "bad.jsonl"
    bad.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in (conflict_a, conflict_b)), encoding="utf-8")
    failed = export_samples(bad, "detect", tmp_path / "bad-out")
    assert not failed["ok"]
    assert any(item["code"] == "SPLIT_CONFLICT" for item in failed["errors"])
    assert not (tmp_path / "bad-out").exists()


def test_uie_recomputes_spans_on_serialized_text(tmp_path: Path):
    sample = _approved("U", [_box_instance("supplier")])
    sample["instances"][0]["blocks"] = [
        {"block_id": "B1", "text": "批次号：00123", "polygon_raw": [[0, 0], [100, 0], [100, 20], [0, 20]]},
        {"block_id": "B2", "text": "订单号：00123", "polygon_raw": [[0, 40], [120, 40], [120, 60], [0, 60]]},
    ]
    sample["instances"][0]["fields"] = [{
        "key": "batch_no",
        "value_raw": "00123",
        "readability": "READABLE",
        "spans": [{"block_id": "B1", "start": 4, "end": 9}],
    }, {
        "key": "batch_no",
        "value_raw": "00123",
        "readability": "UNREADABLE",
        "spans": [{"block_id": "B2", "start": 4, "end": 9}],
    }]
    path = tmp_path / "samples.jsonl"
    path.write_text(json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8")
    exported = export_samples(path, "uie", tmp_path / "uie")
    assert exported["ok"]
    parsed = []
    for file in (tmp_path / "uie").glob("*.jsonl"):
        parsed.extend(json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line.strip())
    assert len(parsed) == 1
    assert parsed[0]["content"] == "批次号：00123\n订单号：00123"
    assert parsed[0]["prompt"] == "批次号"
    assert parsed[0]["result_list"] == [{"text": "00123", "start": 4, "end": 9}]


def test_layout_export_masks_unlabeled_structure_and_retires_templates(tmp_path: Path):
    sample = _approved("T", [_box_instance("supplier")])
    inst = sample["instances"][0]
    inst["blocks"] = [{"block_id": "B2", "text": "SECRET-00123", "polygon_raw": [[20, 40], [120, 40], [120, 70], [20, 70]]}]
    inst["fields"] = [{"key": "batch_no", "value_raw": "SECRET-00123", "readability": "READABLE", "spans": [{"block_id": "B2", "start": 0, "end": 12}]}]
    path = tmp_path / "samples.jsonl"
    path.write_text(json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8")
    retired = export_samples(path, "templates", tmp_path / "old")
    assert retired["errors"][0]["code"] == "TEMPLATE_EXPORT_RETIRED"
    review = tmp_path / "review.jsonl"
    review.write_text("\n".join([
        json.dumps({"sample_id": "T", "group_id": 1, "layout_support": "SUPPORTED"}),
    ]) + "\n", encoding="utf-8")
    obs = tmp_path / "ocr.jsonl"
    obs.write_text(json.dumps({
        "sample_id": "T",
        "instance_id": "G1",
        "ocr_signature": "ocr-test",
        "blocks": [{"text": "批次号", "confidence": 0.4, "polygon_roi": [[1, 1], [8, 1], [8, 4], [1, 4]]}],
    }) + "\n", encoding="utf-8")
    exported = export_samples(path, "layout", tmp_path / "layout", review=review, ocr_observations=obs)
    assert exported["ok"], exported
    record = json.loads((tmp_path / "layout" / "records.jsonl").read_text(encoding="utf-8"))
    assert record["layout_support"] == 1
    assert record["structure_complete"] is None
    assert "SECRET-00123" not in (tmp_path / "layout" / "records.jsonl").read_text(encoding="utf-8")


def test_replay_uses_ocr_blocks_instead_of_annotation_blocks(tmp_path: Path):
    _png(tmp_path / "shot.png", 320, 240, (250, 250, 250))
    sample = _approved("R", [_box_instance("supplier")])
    sample["image"] = {"path": "shot.png", "width": 320, "height": 240, "sha256": "ab" * 32, "coord_space": "raw_exif_applied"}
    inst = sample["instances"][0]
    inst["template_id"] = "SUP-A-V1"
    inst["baseline_eligible"] = True
    inst["anchors"] = [{"key": "anchor_batch", "block_id": "B1"}]
    inst["blocks"] = [{"block_id": "B1", "text": "批次号", "polygon_raw": [[30, 40], [90, 40], [90, 70], [30, 70]]}]
    path = tmp_path / "samples.jsonl"
    path.write_text(json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8")

    def reader(roi, _raw_to_roi, _roi_to_raw):
        assert roi.shape[0] > 10
        return [{
            "block_id": "O1",
            "text": "批次号",
            "confidence": 0.95,
            "polygon_roi": [[5, 5], [40, 5], [40, 18], [5, 18]],
            "line_id": 0,
        }, {
            "block_id": "O2",
            "text": "00123",
            "confidence": 0.91,
            "polygon_roi": [[48, 5], [90, 5], [90, 18], [48, 18]],
            "line_id": 0,
        }, {
            "block_id": "O3",
            "text": "佛手",
            "confidence": 0.9,
            "polygon_roi": [[5, 28], [40, 28], [40, 42], [5, 42]],
            "line_id": 1,
        }], []

    rows = replay_ocr(_read(path), tmp_path, reader=reader, ocr_signature="paddle-server-a")
    assert len(rows) == 1
    assert rows[0]["crop_status"] == "READY"
    assert rows[0]["ocr_status"] == "OK"
    assert rows[0]["block_count"] == 3
    assert rows[0]["line_count"] == 2
    assert rows[0]["anchors"][0]["matched"] is True
    assert rows[0]["block_count"] != len(sample["instances"][0]["blocks"])


def _render_batch_images() -> None:
    from PIL import ImageDraw

    folder = BATCH / "images"
    folder.mkdir(parents=True, exist_ok=True)
    colors = {"A001.png": (235, 228, 210), "B002.png": (220, 230, 235), "C003.png": (230, 220, 220)}
    pens = {"supplier": (30, 90, 160), "stk": (20, 120, 70), "ppr": (150, 70, 20), "qr": (20, 20, 20)}
    for name, color in colors.items():
        payload = json.loads((BATCH / "xany" / f"{Path(name).stem}.json").read_text(encoding="utf-8"))
        image = Image.new("RGB", (payload["imageWidth"], payload["imageHeight"]), color)
        draw = ImageDraw.Draw(image)
        for shape in payload["shapes"]:
            xs = [point[0] for point in shape["points"]]
            ys = [point[1] for point in shape["points"]]
            pen = pens.get(shape["label"], (80, 80, 80))
            draw.rectangle([min(xs), min(ys), max(xs), max(ys)], outline=pen, width=3)
        image.save(folder / name)


def _png(path: Path, width: int, height: int, color=(240, 240, 240)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (width, height), color).save(path)


def _box_json(width: int, height: int) -> str:
    return json.dumps({
        "imageWidth": width,
        "imageHeight": height,
        "shapes": [{
            "label": "supplier",
            "group_id": 1,
            "points": [[1, 1], [width - 2, height - 2]],
            "shape_type": "rectangle",
            "description": "",
            "difficult": False,
        }],
    })


def _meta(path: Path, row: str) -> None:
    path.write_text(
        "image_relpath,sample_id,physical_item_id,capture_batch,supplier,split,review_status,coverage\n" + row + "\n",
        encoding="utf-8",
    )


def _approved(sample_id: str, instances: list[dict]) -> dict:
    return {
        "schema_version": 1,
        "sample_id": sample_id,
        "review_status": "APPROVED",
        "image": {"path": f"{sample_id}.png", "width": 400, "height": 300, "sha256": "a" * 64, "coord_space": "raw_exif_applied"},
        "group": {"capture_batch": f"batch-{sample_id}", "physical_item_id": sample_id, "supplier": "S"},
        "annotation_coverage": {"detect": "COMPLETE", "fields": "PARTIAL"},
        "instances": instances,
        "codes": [],
    }


def _box_instance(role: str) -> dict:
    return {
        "instance_id": "G1",
        "role": role,
        "visible_regions": [{"outer": [[10, 10], [200, 10], [200, 180], [10, 180]], "holes": []}],
        "occluded_regions": [],
        "ambiguous_regions": [],
        "blocks": [],
        "fields": [],
    }


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
