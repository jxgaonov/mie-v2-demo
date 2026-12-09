"""字段值等价比较键。裁决前把可证明等价的展示值归到同一桶。"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP

from mie.recognition import norm_batch, norm_date, norm_weight


def comparison_key(key: str, item: dict) -> str | None:
    value = item.get("value")
    if value is None or value == "":
        return None
    if key == "net_weight":
        grams = mass_grams(value)
        if grams is None:
            return str(value)
        return f"{mass_scope(item)}:{grams}"
    if key in {"production_date", "expiry_date"}:
        normalized = norm_date(str(value))
        return normalized or str(value)
    if key == "batch_no":
        return norm_batch(str(value))
    if key == "material_name":
        from mie.recognition import fold_width

        compact = fold_width(str(value)).replace(" ", "").casefold()
        return compact or str(value)
    return str(value)


def mass_scope(item: dict) -> str:
    raw = str(item.get("value_raw") or item.get("value") or "")
    folded = raw.casefold()
    if "毛重" in raw or "gross" in folded:
        return "gross"
    if item.get("key") == "net_weight":
        return "net"
    return "unknown"


def mass_grams(value: str) -> str | None:
    normalized = norm_weight(value)
    if not normalized:
        return None
    import re

    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)(kg|g)", normalized, re.I)
    if not match:
        return None
    number = Decimal(match.group(1))
    unit = match.group(2).lower()
    grams = number * (Decimal("1000") if unit == "kg" else Decimal("1"))
    quantized = grams.quantize(Decimal("0.001"), rounding=ROUND_HALF_UP).normalize()
    return format(quantized, "f")