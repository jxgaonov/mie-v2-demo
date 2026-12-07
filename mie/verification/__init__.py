from __future__ import annotations


def bind_packages(labels: list[dict], codes: list[dict], profile: dict) -> dict:
    """用 TPX 实体映射或同图已核实包装归组。相同物料或画面中心不能单独证明同件。"""
    sources = set(profile.get("package_binding_sources") or [])
    entities = profile.get("tpx_entities") or {}
    members = []
    package_of_image: dict[str, set[str]] = {}
    for code in codes:
        if code.get("accepted") is not True:
            continue
        raw_code = code.get("payload_raw") or code.get("payload") or ""
        entity = entities.get(raw_code)
        package_id = entity.get("package_id") if entity else None
        if package_id and "TPX_ENTITY_MAP" in sources:
            members.append({
                "label_id": code.get("label_id"),
                "raw_image_id": code.get("raw_image_id"),
                "package_id": package_id,
                "basis": "TPX_ENTITY_MAP",
                "code_payload": raw_code,
            })
            package_of_image.setdefault(code["raw_image_id"], set()).add(package_id)
    if "ANNOTATED_FRAME" in sources:
        for label in labels:
            if any(m["label_id"] == label["label_id"] for m in members):
                continue
            packages = package_of_image.get(label["raw_image_id"]) or set()
            if len(packages) == 1 and label.get("role") == "supplier" and label.get("role_status") == "CONFIRMED":
                members.append({
                    "label_id": label["label_id"],
                    "raw_image_id": label["raw_image_id"],
                    "package_id": next(iter(packages)),
                    "basis": "ANNOTATED_FRAME",
                })
    if not members:
        return {"package_id": None, "status": "PACKAGE_BINDING_UNCONFIRMED", "members": [], "basis": [], "reason": "NO_BINDING_SIGNAL"}
    package_ids = {m["package_id"] for m in members}
    if len(package_ids) != 1:
        return {
            "package_id": None,
            "status": "PACKAGE_BINDING_UNCONFIRMED",
            "members": members,
            "basis": sorted({m["basis"] for m in members}),
            "reason": "MULTIPLE_PACKAGES",
        }
    return {
        "package_id": next(iter(package_ids)),
        "status": "CONFIRMED",
        "members": members,
        "basis": sorted({m["basis"] for m in members}),
        "reason": None,
    }


def material_from_sources(binding: dict, resolved_by_label: dict, profile: dict) -> dict:
    """可追溯物料码、品名映射、TPX 实体绑定。来源互相矛盾则不能定值。"""
    name_map = profile.get("material_name_map") or {}
    entities = profile.get("tpx_entities") or {}
    found: dict[str, list[str]] = {}
    evidence = []
    for member in binding.get("members") or []:
        payload = member.get("code_payload")
        entity = entities.get(payload or "")
        if entity and entity.get("material_code"):
            found.setdefault(entity["material_code"], []).append(member["label_id"])
            evidence.append(member.get("evidence_id"))
        label_id = member["label_id"]
        for field in resolved_by_label.get(label_id) or []:
            if field["key"] == "material_name" and field.get("status") == "RECOGNIZED" and field.get("value"):
                mapped = name_map.get(field["value"])
                if mapped:
                    found.setdefault(mapped, []).append(label_id)
                    evidence.extend(field.get("evidence_ids") or [])
    evidence = [item for item in evidence if item]
    if not found:
        return {"status": "REVIEW", "value": None, "reason": "MATERIAL_UNCONFIRMED", "evidence_ids": evidence}
    if len(found) > 1:
        return {"status": "REVIEW", "value": None, "reason": "MATERIAL_SOURCE_CONFLICT", "evidence_ids": evidence}
    value = next(iter(found))
    return {"status": "MATCH_VALUE", "value": value, "reason": None, "evidence_ids": evidence}


def verify(snapshot: dict | None, resolved_by_label: dict, binding: dict, profile: dict, *, identification_only: bool) -> dict:
    if identification_only:
        return {
            "verification_status": "NOT_REQUESTED",
            "order_verification": None,
            "package_binding": binding,
            "material": None,
            "batch": None,
        }
    if snapshot is None or snapshot.get("source") == "UNAVAILABLE" or not snapshot.get("expected"):
        return _review(snapshot, binding, "ORDER_SNAPSHOT_UNAVAILABLE", material_status="REVIEW", batch_status="SKIPPED")
    if binding.get("status") != "CONFIRMED":
        return _review(snapshot, binding, binding.get("reason") or "PACKAGE_BINDING_UNCONFIRMED", material_status="REVIEW", batch_status="SKIPPED")
    expected = snapshot["expected"]
    material_obs = material_from_sources(binding, resolved_by_label, profile)
    if material_obs["status"] != "MATCH_VALUE":
        return _review(
            snapshot,
            binding,
            material_obs["reason"] or "MATERIAL_UNCONFIRMED",
            material_status="REVIEW",
            batch_status="SKIPPED",
            observed_material=material_obs.get("value"),
            material_evidence=material_obs["evidence_ids"],
            batch_reason="MATERIAL_UNCONFIRMED",
        )
    expected_material = expected.get("material_code")
    if material_obs["value"] != expected_material:
        return _pack(
            snapshot,
            binding,
            "MISMATCH",
            material=_item("MISMATCH", expected_material, material_obs["value"], "MATERIAL_MISMATCH", material_obs["evidence_ids"]),
            batch=_item("SKIPPED", expected.get("allowed_batch_nos"), None, "MATERIAL_MISMATCH", []),
        )
    batch = _compare_batch(snapshot, resolved_by_label, binding)
    others = []
    status = _aggregate(material_status="MATCH", batch_status=batch["status"], others=others)
    return _pack(
        snapshot,
        binding,
        status,
        material=_item("MATCH", expected_material, material_obs["value"], None, material_obs["evidence_ids"]),
        batch=batch,
    )


def _compare_batch(snapshot: dict, resolved_by_label: dict, binding: dict) -> dict:
    expected = snapshot["expected"]
    mode = expected.get("batch_mode") or "COMPARE"
    allowed = expected.get("allowed_batch_nos") or []
    member_ids = {m["label_id"] for m in binding.get("members") or []}
    observations = []
    for label_id, fields in resolved_by_label.items():
        if member_ids and label_id not in member_ids:
            continue
        for field in fields:
            if field["key"] == "batch_no":
                observations.append(field)
    if mode == "NOT_REQUIRED":
        return _item("SKIPPED", allowed, None, "NOT_REQUIRED", [])
    recognized = [field for field in observations if field.get("status") == "RECOGNIZED" and field.get("value")]
    conflicts = [field for field in observations if field.get("status") == "CONFLICT"]
    evidence = []
    for field in observations:
        evidence.extend(field.get("evidence_ids") or [])
    if conflicts or len({field["value"] for field in recognized}) > 1:
        return _item("REVIEW", allowed, None, "BATCH_EVIDENCE_CONFLICT", evidence)
    if not recognized:
        if mode == "DISCOVER":
            return _item("REVIEW", allowed, None, "BATCH_NOT_FOUND", evidence)
        return _item("REVIEW", allowed, None, "BATCH_NOT_FOUND", evidence)
    value = recognized[0]["value"]
    if mode == "DISCOVER":
        return _item("RECOGNIZED", allowed, value, None, evidence)
    if value not in set(allowed):
        return _item("MISMATCH", allowed, value, "BATCH_MISMATCH", evidence)
    return _item("MATCH", allowed, value, None, evidence)


def _aggregate(material_status: str, batch_status: str, others: list[str]) -> str:
    statuses = [material_status, batch_status, *others]
    active = [item for item in statuses if item not in {"SKIPPED"}]
    if any(item == "MISMATCH" for item in active):
        return "MISMATCH"
    if any(item in {"REVIEW", "CONFLICT", "NOT_FOUND", "AMBIGUOUS"} for item in active):
        return "REVIEW"
    if active and all(item in {"MATCH", "RECOGNIZED"} for item in active):
        return "MATCH"
    return "REVIEW"


def _item(status, expected, observed, reason, evidence_ids) -> dict:
    return {
        "status": status,
        "expected": expected,
        "observed": observed,
        "reason": reason,
        "evidence_ids": [item for item in evidence_ids if item],
    }


def _pack(snapshot, binding, status, material, batch) -> dict:
    order = None
    if snapshot:
        order = {
            "order_id": snapshot.get("order_id"),
            "order_line_id": snapshot.get("order_line_id"),
            "snapshot_version": snapshot.get("snapshot_version"),
            "material": material,
            "batch": batch,
        }
    return {
        "verification_status": status,
        "order_verification": order,
        "package_binding": binding,
        "material": material,
        "batch": batch,
    }


def _review(snapshot, binding, reason, *, material_status, batch_status, observed_material=None, material_evidence=None, batch_reason=None) -> dict:
    expected = (snapshot or {}).get("expected") or {}
    material = _item(material_status, expected.get("material_code"), observed_material, reason, material_evidence or [])
    batch = _item(batch_status, expected.get("allowed_batch_nos"), None, batch_reason or reason, [])
    return _pack(snapshot, binding, "REVIEW", material, batch)
