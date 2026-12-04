"""手动分步探针：验证 manual 模式 total_time_ms = 各阶段执行耗时之和（含 FINALIZE 自身）。"""
import json
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8080"
CALLER = "manual-probe"
STAGES = ["QUALITY", "DETECT", "CROP", "OCR", "EXTRACT", "PARSEQ",
          "FIELD_VLM", "STK_CODES", "PPR_CODES", "VERIFY", "FINALIZE"]


def call(method, path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method)
    req.add_header("X-Caller-Id", CALLER)
    if data:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())


SAMPLE_PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAAEAAAAAwCAIAAAAuKetIAAAAZklEQVR4nNXOQREAIADDsFL/"
    "ciYQETy4RkHONsokTuIkTuIkTuIkTuIkTuIkTuIkTuIkTuIkTuIkTuIkTuIkTuIkTuIkTuIk"
    "TuIkTuIkTuIkTuIkTuIkTuIkTuIkTuIkTuL8HXh1AUMVAnxqQJBKAAAAAElFTkSuQmCC"
)


def main():
    body = {
        "image_base64": [SAMPLE_PNG],
        "order_context": {"order_id": "ORD-260201", "order_line_id": "10"},
        "config": {
            "business_type": "material_preparation_verification",
            "enable_vlm_fallback": True,
            "qr_only": False,
        },
    }
    tid = call("POST", "/v1/tasks", body)["task_id"]
    print("task:", tid)

    for stage in STAGES:
        try:
            call("POST", f"/v1/tasks/{tid}/stages/{stage}/execute", {"rerun": False})
        except urllib.error.HTTPError as exc:
            print("执行失败:", stage, exc.code, exc.read().decode("utf-8", "replace"))
            raise
        for _ in range(400):
            got = call("GET", f"/v1/tasks/{tid}/stages")
            row = next((s for s in got["stages"] if s["stage_id"] == stage), None)
            if row and row["status"] in {"DONE", "SKIPPED", "FAILED", "REVIEW"}:
                break
            time.sleep(0.03)

    view = call("GET", f"/v1/tasks/{tid}")
    pi = view["process_info"]
    stages = call("GET", f"/v1/tasks/{tid}/stages")["stages"]
    per_stage = {s["stage_id"]: s["execution_ms"] or 0 for s in stages}
    total_sum = sum(per_stage.values())
    print("task_status:", view["task_status"])
    print("timing_mode:", pi["timing_mode"], "total:", pi["total_time_ms"], "阶段之和:", total_sum)
    print("分阶段:", per_stage)
    assert pi["timing_mode"] == "manual_stage_sum", "手动分步应走阶段求和"
    assert pi["total_time_ms"] == total_sum, "总耗时与阶段之和不一致"
    assert pi["total_time_ms"] > 0
    print("PASS")


if __name__ == "__main__":
    main()
