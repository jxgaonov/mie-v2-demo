"""全流程耗时探针：验证 process_info.total_time_ms 不再出现 0，且 run_all 用墙钟。"""
import json
import time
import urllib.request

BASE = "http://127.0.0.1:8080"
CALLER = "timing-probe"


def call(method, path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method)
    req.add_header("X-Caller-Id", CALLER)
    if data:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=60) as resp:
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
    task = call("POST", "/v1/tasks", body)
    tid = task["task_id"]
    print("task:", tid)

    call("POST", f"/v1/tasks/{tid}/run-all")
    samples = []
    deadline = time.time() + 120
    while time.time() < deadline:
        view = call("GET", f"/v1/tasks/{tid}")
        pi = view.get("process_info")
        samples.append((view["task_status"], None if pi is None else pi.get("total_time_ms"),
                        None if pi is None else pi.get("timing_mode")))
        if view["task_status"] == "DONE":
            break
        time.sleep(0.03)

    final = call("GET", f"/v1/tasks/{tid}")
    pi = final["process_info"]
    stages = call("GET", f"/v1/tasks/{tid}/stages")["stages"]
    stage_sum = sum(s["execution_ms"] or 0 for s in stages)

    print("DONE 采样数:", len(samples))
    zero_done = [s for s in samples if s[0] == "DONE" and not s[1]]
    print("DONE 但 total 为 0/None 的采样:", len(zero_done))
    print("首次 DONE 采样:", next((s for s in samples if s[0] == "DONE"), None))
    print("最终 total_time_ms:", pi["total_time_ms"], "timing_mode:", pi["timing_mode"])
    print("阶段耗时之和:", stage_sum)
    assert pi["timing_mode"] == "run_all_wall_clock", "run_all 应走墙钟"
    assert not zero_done, "DONE 后仍有 0 值窗口"
    assert pi["total_time_ms"] > 0
    print("PASS")


if __name__ == "__main__":
    main()
