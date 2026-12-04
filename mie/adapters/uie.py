"""独立 UIE。未配置地址时不可用，规则抽取不会记成 UIE。"""

from __future__ import annotations

import json
import urllib.request


PROMPTS = [
    {"key": "material_name", "text": "产品名称"},
    {"key": "batch_no", "text": "批次号"},
    {"key": "production_date", "text": "生产日期"},
    {"key": "expiry_date", "text": "有效期"},
    {"key": "net_weight", "text": "净重"},
    {"key": "supplier", "text": "供应商"},
]


class UieUnavailable(RuntimeError):
    pass


class UieEngine:
    """请求体为 content + prompts，返回 key/text/start/end/probability。"""

    def __init__(self, settings) -> None:
        self.base_url = (getattr(settings, "uie_base_url", "") or "").strip()
        self.calls = 0
        self._post = None

    def available(self) -> bool:
        return bool(self.base_url) or self._post is not None

    def extract(self, content: str, prompts: list[dict] | None = None, timeout_s: float = 2.0) -> list[dict]:
        self.calls += 1
        body = {"content": content, "prompts": prompts or PROMPTS}
        if self._post is not None:
            return list(self._post(body) or [])
        if not self.base_url:
            raise UieUnavailable("UIE_ENGINE_UNAVAILABLE")
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.base_url.rstrip("/") + "/extract",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            parsed = json.loads(response.read().decode("utf-8"))
        return list(parsed.get("results") or [])
