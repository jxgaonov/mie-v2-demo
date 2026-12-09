#!/usr/bin/env python3
"""新旧 OCR HTTP 服务 A/B 对照（仅标准库）。"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path


def _post_ocr(base_url: str, image_bytes: bytes, request_id: str, timeout: float) -> dict:
    url = base_url.rstrip("/") + "/api/ocr"
    payload = json.dumps(
        {"image_base64": base64.b64encode(image_bytes).decode("ascii")},
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "X-Request-ID": request_id,
        },
    )
    started = time.perf_counter()
    http_status: int | None = None
    body = b""
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
            http_status = resp.status
    except urllib.error.HTTPError as exc:
        http_status = exc.code
        body = exc.read()
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return {
            "success": False,
            "error": str(exc),
            "_http_status": None,
            "_client_elapsed_ms": round(elapsed_ms, 1),
            "_client_transport_error": True,
        }
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    try:
        parsed = json.loads(body.decode("utf-8"))
    except Exception:
        parsed = {"success": False, "error": "non-json response", "raw": body[:500].decode("utf-8", "replace")}
    if isinstance(parsed, dict):
        parsed.setdefault("_http_status", http_status)
        parsed.setdefault("_client_elapsed_ms", round(elapsed_ms, 1))
    return parsed


def _fetch_health(base_url: str, timeout: float) -> dict:
    url = base_url.rstrip("/") + "/health"
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _client_elapsed_ms(response: dict) -> float | None:
    if not isinstance(response, dict):
        return None
    try:
        number = float(response.get("_client_elapsed_ms"))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number < 0:
        return None
    return number


def _server_timing_ms(response: dict, key: str) -> float | None:
    timings = response.get("timings_ms") if isinstance(response, dict) else None
    if not isinstance(timings, dict):
        return None
    raw = timings.get(key)
    if raw is None:
        return None
    try:
        number = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number < 0:
        return None
    return number


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * pct
    f = int(k)
    c = min(f + 1, len(ordered) - 1)
    if f == c:
        return ordered[f]
    return ordered[f] + (ordered[c] - ordered[f]) * (k - f)


def _latency_summary(values: list[float], *, metric: str) -> dict:
    return {
        "metric": metric,
        "p50": _percentile(values, 0.5),
        "p95": _percentile(values, 0.95),
        "count": len(values),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="MIE OCR 新旧服务对照")
    parser.add_argument("--old", required=True, help="旧服务 base URL")
    parser.add_argument("--new", required=True, help="新服务 base URL")
    parser.add_argument("--roi-dir", required=True, type=Path, help="ROI PNG 目录")
    parser.add_argument("--repeat", type=int, default=1, help="每张图重复次数")
    parser.add_argument("--warmup", type=int, default=0, help="预热轮次（不计入统计）")
    parser.add_argument("--output-dir", required=True, type=Path, help="输出目录")
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP 超时秒数")
    args = parser.parse_args()

    roi_dir = args.roi_dir.resolve()
    if not roi_dir.is_dir():
        print(f"roi-dir 不存在: {roi_dir}", file=sys.stderr)
        return 2

    images = sorted(roi_dir.glob("*.png")) + sorted(roi_dir.glob("*.jpg")) + sorted(roi_dir.glob("*.jpeg"))
    if not images:
        print(f"未在 {roi_dir} 找到 PNG/JPEG", file=sys.stderr)
        return 2

    args.output_dir.mkdir(parents=True, exist_ok=True)
    calls_path = args.output_dir / "calls.jsonl"
    summary_path = args.output_dir / "summary.json"

    health_old = health_new = {}
    try:
        health_old = _fetch_health(args.old, args.timeout)
    except Exception as exc:
        health_old = {"error": str(exc)}
    try:
        health_new = _fetch_health(args.new, args.timeout)
    except Exception as exc:
        health_new = {"error": str(exc)}

    http_latencies_old: list[float] = []
    http_latencies_new: list[float] = []
    decode_old: list[float] = []
    decode_new: list[float] = []
    predict_old: list[float] = []
    predict_new: list[float] = []
    errors_old = errors_new = empty_old = empty_new = 0
    measured = 0

    with calls_path.open("w", encoding="utf-8") as calls_file:
        for path in images:
            image_bytes = path.read_bytes()
            sha = hashlib.sha256(image_bytes).hexdigest()
            total_runs = args.warmup + args.repeat
            for run in range(total_runs):
                is_warmup = run < args.warmup
                # 交替 A/B 顺序：偶数次 old 先，奇数次 new 先
                first_old = (run % 2) == 0
                order = ("old", "new") if first_old else ("new", "old")
                for side in order:
                    base = args.old if side == "old" else args.new
                    request_id = f"ab-{sha[:8]}-r{run}-{side}-{uuid.uuid4().hex[:8]}"
                    response = _post_ocr(base, image_bytes, request_id, args.timeout)
                    record = {
                        "sample": path.name,
                        "sha256": sha,
                        "run_index": run,
                        "warmup": is_warmup,
                        "side": side,
                        "base_url": base,
                        "request_id": request_id,
                        "response": response,
                    }
                    calls_file.write(json.dumps(record, ensure_ascii=False) + "\n")

                    if is_warmup:
                        continue
                    measured += 1
                    ok = isinstance(response, dict) and response.get("success") is True
                    client_ms = _client_elapsed_ms(response) if isinstance(response, dict) else None
                    decode_ms = _server_timing_ms(response, "decode_ms") if isinstance(response, dict) else None
                    predict_ms = _server_timing_ms(response, "predict_and_convert_ms") if isinstance(response, dict) else None
                    if side == "old":
                        if ok:
                            if not (response.get("lines") or []):
                                empty_old += 1
                            if client_ms is not None:
                                http_latencies_old.append(client_ms)
                            if decode_ms is not None:
                                decode_old.append(decode_ms)
                            if predict_ms is not None:
                                predict_old.append(predict_ms)
                        else:
                            errors_old += 1
                    else:
                        if ok:
                            if not (response.get("lines") or []):
                                empty_new += 1
                            if client_ms is not None:
                                http_latencies_new.append(client_ms)
                            if decode_ms is not None:
                                decode_new.append(decode_ms)
                            if predict_ms is not None:
                                predict_new.append(predict_ms)
                        else:
                            errors_new += 1

    summary = {
        "old_url": args.old,
        "new_url": args.new,
        "roi_dir": str(roi_dir),
        "image_count": len(images),
        "repeat": args.repeat,
        "warmup": args.warmup,
        "measured_calls_per_side": measured // 2 if measured else 0,
        "health_old": health_old,
        "health_new": health_new,
        "old": {
            "success_latency_ms": _latency_summary(http_latencies_old, metric="client_http_roundtrip_ms"),
            "server_decode_ms": _latency_summary(decode_old, metric="ocr_service_decode_ms"),
            "server_predict_and_convert_ms": _latency_summary(predict_old, metric="ocr_service_predict_and_convert_ms"),
            "empty_success": empty_old,
            "errors": errors_old,
        },
        "new": {
            "success_latency_ms": _latency_summary(http_latencies_new, metric="client_http_roundtrip_ms"),
            "server_decode_ms": _latency_summary(decode_new, metric="ocr_service_decode_ms"),
            "server_predict_and_convert_ms": _latency_summary(predict_new, metric="ocr_service_predict_and_convert_ms"),
            "empty_success": empty_new,
            "errors": errors_new,
        },
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())