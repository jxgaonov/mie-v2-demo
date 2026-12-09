"""字段补读提示词。任务快照里的 prompt_version 决定用哪一版，缺失时保持旧版。"""

from __future__ import annotations

LEGACY_VERSION = "field-vlm-demo-1"
CURRENT_VERSION = "field-vlm-2026-12"

LEGACY_INSTRUCTION = (
    "只根据当前供应商安全区域的图片和 OCR 原文逐字段作答。"
    "每个字段给出 value_raw、evidence_quote 和 polygon_roi。"
    "evidence_quote 必须是图上原文的连续片段。无法判断时不要输出该字段。不要使用订单期望值。"
)

CURRENT_INSTRUCTION = (
    "从当前供应商标签裁剪图中提取 requested_fields 指定的字段。"
    "按 field_definitions 核对每个字段的业务含义。"
    "以图上可见文字、前缀和排版判断字段角色。"
    "ocr_blocks 和 candidates 仅作为定位线索。"
    "图上清楚可见而 OCR 漏读或错读时，按可见文字转录。\n\n"
    "每个字段最多返回一项。如果字迹看不清、字段角色无法确认、或有多个不同值且无法确定哪一个属于该字段，省略该字段。"
    "不要猜测、补写、翻译、换算、推算日期或使用订单期望值。"
    "保留前导零、连字符、小数和原文字样。\n\n"
    "value_raw 只填写值本身，保留印刷原文中的单位。"
    "evidence_quote 引用图上包含该值的连续原文，能看到字段前缀时一并引用。"
    "相邻块或紧邻换行只在语义上属于同一字段时合并引文。"
    "能对应到 ocr_blocks 时，block_ids 填写该值所在块的编号，可同时带上同行前缀块。"
    "polygon_roi 仍用裁剪图像素坐标围住引文所在区域，按左上、右上、右下、左下返回四个点，原点在裁剪图左上角。"
    "role_basis 填 ANCHOR_SAME_LINE、ANCHOR_NEXT_LINE 或 LAYOUT_CONTEXT 中的一项，"
    "分别表示同行前缀、相邻行前缀或明确的版面证据。\n\n"
    "只返回与 response_schema 一致的 JSON 对象。无法确认任何字段时返回 {\"fields\":[]}。"
)

FIELD_DEFINITIONS = {
    "material_name": "标签标明的品名、产品名称或物料名称。无前缀时，可用醒目标题与周围规格、批次等版面关系确认。品牌、供应商名、地址、产地和单独规格均不作为品名。版面证据不足时省略。",
    "batch_no": "有批号、生产批号、LOT、Batch 或明确批次打印位置支持的完整标识。保留前导零和分隔符。订单号、物料编码、电话、日期和无法辨认角色的孤立喷码均不作为批次号。",
    "production_date": "生产日期或制造日期，例如 MFG 对应的完整日期。区分包装日期、失效日期以及外观类似日期的批号。",
    "expiry_date": "标签明确印出的失效日期、有效期至或 EXP。保质期如 12 个月属于时长，省略该字段。",
    "net_weight": "明确表示净重的质量值，保留质量单位。净含量只有在标签以质量单位明确表示净含量时才可作为候选。排除毛重、一般称重、容量和件数。最终单位支持取决于现有归一化代码，新增单位须有独立用例。",
    "supplier": "供应商或供货商角色对应的完整名称。若业务允许等价映射，可填写标签上的生产商、进口商或境内代理商名称；不要填地址或电话。",
    "shelf_life": "标签印出的保质期时长，例如 18 个月、12个月、3 年或 30 天。与贮存条件印在同一格时只填时长部分，不要附带温度或储藏说明。不要换算成失效日期。",
}


def prompt_version_of(spec: dict | None, settings=None) -> str:
    if spec is not None and "prompt_version" in spec:
        raw = spec.get("prompt_version")
    elif settings is not None:
        raw = getattr(settings, "prompt_version", None)
    else:
        raw = None
    if raw == CURRENT_VERSION:
        return CURRENT_VERSION
    return LEGACY_VERSION


def acceptance_of(spec: dict | None) -> str:
    if (spec or {}).get("cold_start"):
        return "cold_start"
    mode = (spec or {}).get("acceptance")
    if mode in {"legacy", "strict"}:
        return mode
    if prompt_version_of(spec) == CURRENT_VERSION:
        return "strict"
    return "legacy"


def _definitions_for(spec: dict, requested: list[str]) -> dict[str, str]:
    semantics = (spec or {}).get("field_semantics") or {}
    roles = semantics.get("roles") if isinstance(semantics, dict) else None
    if not isinstance(roles, list):
        return {key: FIELD_DEFINITIONS[key] for key in requested if key in FIELD_DEFINITIONS}
    by_key = {item.get("key"): item for item in roles if isinstance(item, dict) and item.get("key")}
    printed = semantics.get("printed_roles") if isinstance(semantics, dict) else None
    printed_by_key = {
        item.get("key"): item
        for item in (printed or [])
        if isinstance(item, dict) and item.get("key")
    }
    out: dict[str, str] = {}
    for key in requested:
        role = by_key.get(key)
        if not role:
            if key in FIELD_DEFINITIONS:
                out[key] = FIELD_DEFINITIONS[key]
            continue
        prompt = str(role.get("prompt") or key)
        aliases = [str(item) for item in (role.get("aliases") or []) if str(item).strip()]
        bits = [f"{prompt}（字段 {key}）"]
        if aliases:
            bits.append("认可前缀或别名：" + "、".join(aliases))
        value_type = role.get("value_type")
        if value_type:
            bits.append(f"值类型：{value_type}")
        if role.get("kind") == "observation":
            bits.append("仅作观察线索，不等同于其他字段采纳。")
        if key == "supplier":
            resolution = (spec or {}).get("supplier_resolution") if isinstance(spec, dict) else None
            printed_hints = []
            for role_key, role in printed_by_key.items():
                if role_key in {"manufacturer", "importer", "delegate", "domestic_agent"}:
                    aliases = [str(item) for item in (role.get("aliases") or []) if str(item).strip()]
                    if aliases:
                        printed_hints.append(f"{role_key}：" + "、".join(aliases[:6]))
            if printed_hints:
                bits.append("标签印刷角色（不等同于业务供应商字段）：" + "；".join(printed_hints) + "。")
            if isinstance(resolution, dict) and resolution.get("promote_observation_to_field"):
                bits.append("业务配置允许将印刷上的生产商、进口商、代理商等等价填入供应商。")
            else:
                bits.append("供应商与生产商、制造商、委托方区分；缺少供应商角色证据时省略。")
        if key == "shelf_life":
            bits.append("与贮存条件连体时只填写时长，不包含温度或储藏方式。")
        if key == "net_weight":
            bits.append("只采纳净重/净含量；毛重与一般件数不是净重。")
        out[key] = "".join(bits)
    return out


def build_vlm_prompt(spec: dict) -> dict:
    version = prompt_version_of(spec)
    requested = [key for key in spec.get("requested_fields") or [] if key in FIELD_DEFINITIONS or key == "shelf_life"]
    definitions = _definitions_for(spec, requested)
    if version == LEGACY_VERSION:
        return {
            "prompt_version": version,
            "requested_fields": requested,
            "image_width": spec.get("image_width"),
            "image_height": spec.get("image_height"),
            "ocr_blocks": spec.get("ocr_blocks") or [],
            "candidates": spec.get("candidates") or [],
            "instruction": LEGACY_INSTRUCTION,
            "response_schema": {
                "fields": [{"key": "", "value_raw": "", "evidence_quote": "", "polygon_roi": [[0, 0]], "role_basis": ""}]
            },
        }
    example_key = requested[0] if requested else "batch_no"
    blocks = spec.get("ocr_blocks") or []
    sample_ids = [block.get("block_id") for block in blocks[:2] if block.get("block_id")]
    example_block_ids = sample_ids[:1] if sample_ids else []
    return {
        "prompt_version": version,
        "requested_fields": requested,
        "field_definitions": definitions,
        "image_width": spec.get("image_width"),
        "image_height": spec.get("image_height"),
        "ocr_blocks": blocks,
        "candidates": spec.get("candidates") or [],
        "instruction": CURRENT_INSTRUCTION + (
            "\n\n仅引用 ocr_blocks 中真实存在且包含 value_raw 的 block_id；无法引用时 block_ids 返回 []，polygon_roi 围住可见区域。"
            if not example_block_ids
            else ""
        ),
        "response_schema": {
            "fields": [{
                "key": example_key,
                "value_raw": "示例值",
                "evidence_quote": "字段前缀：示例值",
                "block_ids": example_block_ids,
                "polygon_roi": _example_quad(spec.get("image_width"), spec.get("image_height")),
                "role_basis": "ANCHOR_SAME_LINE",
            }]
        },
    }


def comparison_record() -> dict:
    """现场留出集尚未接入时的对照表。分子分母留空，状态标为待测。"""
    pending = {
        "correct_reads": {"status": "待测", "numerator": None, "denominator": None},
        "adoption_accuracy": {"status": "待测", "numerator": None, "denominator": None},
        "wrong_role": {"status": "待测", "count": None},
        "wrong_value": {"status": "待测", "count": None},
        "coordinate_reject": {"status": "待测", "count": None},
        "regression": {"status": "待测", "count": None},
        "false_auto_pass": {"status": "待测", "count": None},
        "review": {"status": "待测", "count": None},
        "latency_ms": {"status": "待测", "queue_p50": None, "queue_p95": None, "inference_p50": None, "inference_p95": None},
    }
    return {
        "held_out": "待测",
        "switch": "MIE_PROMPT_VERSION；任务 config.vlm_acceptance=legacy 可复跑 B 组",
        "groups": {
            "A": {"prompt_version": LEGACY_VERSION, "acceptance": "legacy", "metrics": pending},
            "B": {"prompt_version": CURRENT_VERSION, "acceptance": "legacy", "metrics": pending},
            "C": {"prompt_version": CURRENT_VERSION, "acceptance": "strict", "metrics": pending},
        },
    }


def _example_quad(width, height) -> list[list[float]]:
    box_w = float(width or 200)
    box_h = float(height or 80)
    x1 = max(1.0, round(box_w * 0.08, 1))
    y1 = max(1.0, round(box_h * 0.2, 1))
    x2 = min(box_w - 1.0, round(x1 + max(12.0, box_w * 0.45), 1))
    y2 = min(box_h - 1.0, round(y1 + max(8.0, box_h * 0.22), 1))
    if x2 <= x1 + 4:
        x1, x2 = 1.0, max(6.0, box_w - 1.0)
    if y2 <= y1 + 4:
        y1, y2 = 1.0, max(6.0, box_h - 1.0)
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
