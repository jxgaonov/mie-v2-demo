# MIE 优化死循环 — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 按 [spec](../specs/2026-12-09-mie-optimization-loop-design.md) 落地「印字有效期冲突 → 须复核且不弃值」、萃取 `expiry_adjudicator`、分级回归矩阵与 publish/面板同源，打断修 A 出 B。

**Architecture:** 将 `project_expiry` / `rebuild_expiry` 迁至 `mie/recognition/expiry_adjudicator.py`（零行为漂移后）再改冲突语义；`resolve_fields` 与 `_append_projection` 对齐产品表；`project._supplier_fields` 展示 CONFLICT 时的印字值；pytest markers 标记 L0/L1/L2。

**Tech Stack:** Python 3.11+、`pytest`、`mie-v2-demo` 现有 FastAPI/静态面板（`mie/static/app.js`）。

## Global Constraints

- 第一阶段萃取：**不得**改变 `project_expiry(candidates, rules)` 对同一输入的返回值（`tuple[dict | None, str]`）与 `rebuild_expiry` 列表输出。
- 产品策略 §4.1：印字 `expiry_date` 与推算不一致时，**主值用印字**，`requires_human_review` / `PROVISIONAL`，保留 `EXPIRY_COMPUTED` 候选与 `derivation`。
- `forbid_shared_value` 逻辑保持不变；禁止生产日期冒充有效期。
- 禁止跳过萃取（spec §8）直接在大文件加茗宝 if。
- 测试命令默认在 `mie-v2-demo` 目录：`pytest …`。
- 每任务独立提交（用户未要求 push）。

## File map（创建/修改一览）

| 路径 | 职责 |
|------|------|
| `mie/recognition/expiry_adjudicator.py` | **新建**：`project_expiry`、`rebuild_expiry`、日期推算辅助 |
| `mie/recognition/__init__.py` | 搬迁后 re-export；`_append_projection` 冲突语义 |
| `mie/evidence/__init__.py` | `resolve_fields` 对 `expiry_date` 冲突的 PROVISIONAL 裁决 |
| `mie/application/project.py` | `_supplier_fields` 展示 CONFLICT+印字 |
| `mie/application/stages.py` | 自 `expiry_adjudicator` 导入 `rebuild_expiry` |
| `pyproject.toml` | pytest markers |
| `tests/test_expiry_conflict_contract.py` | **新建**：§4.1 / §7 契约 |
| `tests/test_expiry_adjudicator_parity.py` | **新建**：萃取前后黄金向量 |
| `tests/test_mingbao_expiry_layout_l1.py` | **新建**：茗宝类合成 L1 |
| `tests/test_publish_panel_expiry.py` | **新建**：resolve → present 字段一致 |
| `docs/regression-matrix.md` | **新建**：牵动图 + PR 检查清单 |
| `.github/pull_request_template.md` 或 `docs/pull_request_checklist.md` | PR Layer/档位勾选 |

---

### Task 1: 回归矩阵基础设施（pytest markers + 文档）

**Files:**
- Modify: `pyproject.toml`（`[tool.pytest.ini_options]`）
- Create: `docs/regression-matrix.md`
- Create: `docs/pull_request_checklist.md`

**Interfaces:**
- Produces: markers `layer_l0`, `layer_l1`, `layer_l2`, `layer_expiry`, `layer_gate`, `layer_publish`

- [ ] **Step 1: 在 `pyproject.toml` 增加 markers**

在 `[tool.pytest.ini_options]` 下追加：

```toml
markers = [
  "layer_l0: 合成块/语义/闸门/有效期单元（秒级）",
  "layer_l1: 版式个案（茗宝/康美类）",
  "layer_l2: 全链路与面板",
  "layer_expiry: 触及 expiry_adjudicator 或 project_expiry 语义",
  "layer_gate: 触及 candidate_gate",
  "layer_publish: 触及 present_response / 面板字段",
]
```

- [ ] **Step 2: 创建 `docs/regression-matrix.md`**

写入牵动图（与 spec §6.2 一致），并附 PR 自检：

- 改 `field_semantics.json` / `date_policy` → `pytest -m layer_l0 and layer_expiry`
- 改 `candidate_gate.py` → `pytest -m layer_gate or tests/test_candidate_gate_invariants.py`
- 改 `evidence/__init__.py` / `project.py` → `pytest -m layer_publish`
- 发版前 → `pytest`（全量）

- [ ] **Step 3: 创建 `docs/pull_request_checklist.md`**

模板含勾选：Layer（expiry / gate / supplier / publish）、已跑档位、是否更新牵动图。

- [ ] **Step 4: 验证 markers 注册**

Run: `cd mie-v2-demo && pytest --markers | findstr layer_l0`  
Expected: 列出 `layer_l0` 说明行。

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml docs/regression-matrix.md docs/pull_request_checklist.md
git commit -m "docs: add regression matrix markers and PR checklist"
```

---

### Task 2: 契约测试 — 印字 vs 推算（TDD 靶子）

**Files:**
- Create: `tests/test_expiry_conflict_contract.py`
- Modify: `tests/test_candidate_gate_invariants.py`（更新 `test_gate_does_not_demote_printed_expiry_when_differs_from_production` 断言，对齐 §4.1）

**Interfaces:**
- Consumes: `project_expiry`, `resolve_fields`, `apply_candidate_gate` from `mie.recognition` / `mie.evidence`
- Produces: 失败测试定义目标行为（实现前预期 RED）

- [ ] **Step 1: 新建契约测试文件**

```python
# tests/test_expiry_conflict_contract.py
"""Spec §4.1 / §7: 印字有效期与推算冲突时保留印字 + 须复核。"""
from __future__ import annotations

import pytest

from mie.domain.common import FIELD_KEYS
from mie.evidence import resolve_fields
from mie.recognition import project_expiry
from mie.recognition.candidate_gate import apply_candidate_gate
from mie.semantics import current

pytestmark = [pytest.mark.layer_l0, pytest.mark.layer_expiry]


def _dated(key, value, *, raw=None, basis="ANCHOR_SAME_LINE"):
    return {
        "key": key,
        "value": value,
        "value_raw": raw if raw is not None else value,
        "role_basis": basis,
        "engine_score": 0.9,
        "ocr_score": 0.96,
        "engine": "PaddleOCR",
        "block_ids": ["B-exp"],
        "polygon_raw": [[0, 0], [180, 0], [180, 28], [0, 28]],
    }


def test_printed_expiry_one_day_before_computed_is_provisional_not_empty():
    """茗宝类：生产 2026-09-26 + 12个月 → 推算 2027-09-26，印字 2027-09-25。"""
    rules = current()
    production = _dated("production_date", "2026-09-26", raw="20260926")
    shelf = _dated("shelf_life", "12个月", basis="OBSERVATION_SHELF_LIFE")
    printed = _dated("expiry_date", "2027-09-25", raw="20270925")
    pool = apply_candidate_gate([production, shelf, printed], rules=rules)
    added, status = project_expiry(pool, rules)
    assert status == "conflict"
    assert added is not None
    merged = list(pool)
    if added:
        merged.append(added)
    resolved = {
        item["key"]: item
        for item in resolve_fields(merged, required_keys=list(FIELD_KEYS), field_rules=rules)
    }
    expiry = resolved["expiry_date"]
    assert expiry["value"] == "2027-09-25", expiry
    assert expiry["status"] in {"PROVISIONAL", "RECOGNIZED"}
    assert expiry.get("requires_human_review") or expiry["status"] == "PROVISIONAL"
    assert expiry.get("reason") == "EXPIRY_DATE_CONFLICT"
    computed = [c for c in expiry.get("candidates") or [] if c.get("role_basis") == "EXPIRY_COMPUTED"]
    assert computed, "应保留推算候选供复核"
```

- [ ] **Step 2: 更新 gate 不变量测试断言（§4.1 为准）**

在 `tests/test_candidate_gate_invariants.py` 的 `test_gate_does_not_demote_printed_expiry_when_differs_from_production` 中，**保留** `status == "conflict"` 与 `added["value"] == "2028-06-07"`（推算值仍在 computed 候选上）；**删除**任何隐含「对外 value 必须是推算」的断言（若后续在 resolve 测试中覆盖）。

若该测试仅测 `project_expiry`，无需改断言。

- [ ] **Step 3: 运行契约测试确认失败**

Run: `cd mie-v2-demo && pytest tests/test_expiry_conflict_contract.py -v`  
Expected: **FAIL** — `expiry["value"]` 为 `None` 或 status 为 `CONFLICT`（当前 `resolve_fields` 行为）。

- [ ] **Step 4: Commit**

```bash
git add tests/test_expiry_conflict_contract.py tests/test_candidate_gate_invariants.py
git commit -m "test: expiry printed vs computed contract (red)"
```

---

### Task 3: 萃取前黄金向量（防搬迁漂移）

**Files:**
- Create: `tests/test_expiry_adjudicator_parity.py`
- Create: `tests/fixtures/expiry_parity_cases.json`（可选内联于测试）

**Interfaces:**
- Produces: `PARITY_CASES` 列表，每项 `{ "candidates": [...], "expected_added": {...}|null, "expected_status": str }`

- [ ] **Step 1: 编写黄金向量测试（指向当前 `mie.recognition.project_expiry`）**

```python
# tests/test_expiry_adjudicator_parity.py
from __future__ import annotations

import copy
import pytest

from mie.recognition import project_expiry, rebuild_expiry
from mie.semantics import current

pytestmark = [pytest.mark.layer_l0, pytest.mark.layer_expiry]


def _case_production_shelf_only():
    production = {
        "key": "production_date", "value": "2026-02-01", "value_raw": "2026-02-01",
        "role_basis": "ANCHOR_SAME_LINE", "engine_score": 0.9,
    }
    shelf = {
        "key": "shelf_life", "value_raw": "12个月", "value": "12个月",
        "role_basis": "OBSERVATION_SHELF_LIFE", "engine_score": 0.9,
    }
    return [production, shelf], "adopted", "2027-02-01"


def _case_printed_conflict():
    production = {
        "key": "production_date", "value": "2026-12-07", "value_raw": "2026-12-07",
        "role_basis": "ANCHOR_SAME_LINE", "engine_score": 0.9,
    }
    shelf = {
        "key": "shelf_life", "value_raw": "18个月", "value": "18个月",
        "role_basis": "OBSERVATION_SHELF_LIFE", "engine_score": 0.9,
    }
    printed = {
        "key": "expiry_date", "value": "2028-01-01", "value_raw": "2028-01-01",
        "role_basis": "ANCHOR_SAME_LINE", "engine_score": 0.9,
    }
    return [production, shelf, printed], "conflict", "2028-06-07"


@pytest.mark.parametrize("factory", [_case_production_shelf_only, _case_printed_conflict])
def test_project_expiry_parity(factory):
    rules = current()
    candidates, status_expected, value_expected = factory()
    added, status = project_expiry(copy.deepcopy(candidates), rules)
    assert status == status_expected
    assert added is not None
    assert added.get("value") == value_expected


def test_rebuild_expiry_idempotent_shape():
    rules = current()
    cands, _, _ = _case_production_shelf_only()
    once = rebuild_expiry(copy.deepcopy(cands), rules)
    twice = rebuild_expiry(copy.deepcopy(once), rules)
    assert len(once) == len(twice)
    expiry_once = [c for c in once if c.get("key") == "expiry_date" and c.get("value")]
    expiry_twice = [c for c in twice if c.get("key") == "expiry_date" and c.get("value")]
    assert [c.get("value") for c in expiry_once] == [c.get("value") for c in expiry_twice]
```

- [ ] **Step 2: 运行确认 GREEN**

Run: `pytest tests/test_expiry_adjudicator_parity.py -v`  
Expected: **PASS**

- [ ] **Step 3: Commit**

```bash
git add tests/test_expiry_adjudicator_parity.py
git commit -m "test: golden vectors for project_expiry before extraction"
```

---

### Task 4: 萃取 `expiry_adjudicator`（零行为变更）

**Files:**
- Create: `mie/recognition/expiry_adjudicator.py`
- Modify: `mie/recognition/__init__.py`（删除已搬函数体，改为 import re-export）
- Modify: `mie/application/stages.py`（`from mie.recognition.expiry_adjudicator import rebuild_expiry` 或继续 `from mie.recognition import rebuild_expiry`）

**Interfaces:**
- Produces（公开 API，签名不变）:
  - `project_expiry(candidates: list[dict], rules: dict | None = None) -> tuple[dict | None, str]`
  - `rebuild_expiry(candidates: list[dict], rules: dict | None = None) -> list[dict]`
  - `parse_shelf_life(raw: str, rules: dict | None = None) -> dict`（仍在 `__init__.py` re-export，实现可留在原处或一并迁入 `expiry_adjudicator`）

**搬迁范围（自 `__init__.py` 约 1658–2263 行一带）:**

- 若 `_policy` 仅服务 shelf/expiry：迁入 `expiry_adjudicator.py`
- 迁入：`parse_shelf_life`, `add_period`, `_usable_value`, `_is_shelf`, `_score_of`, `_computed_candidate`, `_pending_expiry`, `project_expiry`, `rebuild_expiry`
- `__init__.py` 末尾保留：

```python
from mie.recognition.expiry_adjudicator import (  # noqa: E402
    add_period,
    parse_shelf_life,
    project_expiry,
    rebuild_expiry,
)
```

- `candidate_gate.py` 继续 `from mie.recognition import add_period, parse_shelf_life`（无需改 import 路径）

- [ ] **Step 1: 创建 `expiry_adjudicator.py`**

将上述函数**原样剪切**到新文件；文件头：

```python
from __future__ import annotations

from mie.semantics import active_rules
# … 仅从 __init__ 搬入 expiry 所需的 norm_date / FIELD_KEYS 等 import，按原文件依赖补齐
```

注意：避免 `expiry_adjudicator` → `__init__` → `expiry_adjudicator` 循环；`active_rules` 从 `mie.semantics` 取，日期工具若在 `__init__` 则迁 `mie.domain.common` 或 Duplicated minimal imports。

**推荐**：把 `parse_shelf_life` / `add_period` / `_policy` 与 `project_expiry` 同文件；`__init__.py` 仅 re-export。

- [ ] **Step 2: 从 `__init__.py` 删除已搬代码并 re-export**

- [ ] **Step 3: 运行黄金向量 + L0 有效期相关测试**

Run:

```bash
pytest tests/test_expiry_adjudicator_parity.py tests/test_field_binding_expiry_plan.py tests/test_candidate_gate_invariants.py -v
```

Expected: **全部 PASS**

- [ ] **Step 4: Commit**

```bash
git add mie/recognition/expiry_adjudicator.py mie/recognition/__init__.py mie/application/stages.py
git commit -m "refactor: extract expiry_adjudicator without behavior change"
```

---

### Task 5: 冲突产品语义 — `resolve_fields` + `_append_projection`

**Files:**
- Modify: `mie/evidence/__init__.py`（`resolve_fields` 内 `expiry_date` 多值分支）
- Modify: `mie/recognition/__init__.py`（`_append_projection`）

**Interfaces:**
- Consumes: 候选含 `ANCHOR_*` 印字 `expiry_date` 与 `EXPIRY_COMPUTED`
- Produces: resolved `expiry_date` 字段：`value`=印字、`status`=`PROVISIONAL`、`reason`=`EXPIRY_DATE_CONFLICT`、`requires_human_review`=True

- [ ] **Step 1: 在 `evidence/__init__.py` 添加辅助函数**

在 `resolve_fields` 同文件：

```python
_PRINTED_EXPIRY_BASIS = frozenset({"ANCHOR_SAME_LINE", "ANCHOR_NEXT_LINE", "LAYOUT_CONTEXT"})


def _pick_printed_expiry_candidate(items: list[dict]) -> dict | None:
    printed = [
        item for item in items
        if item.get("role_basis") in _PRINTED_EXPIRY_BASIS and item.get("value")
    ]
    if not printed:
        return None
    return max(printed, key=lambda item: float(item.get("engine_score") or 0))


def _resolve_expiry_value_conflict(items: list[dict]) -> dict:
    """Spec §4.1: 印字优先 + 须复核，保留全部 candidates。"""
    best_printed = _pick_printed_expiry_candidate(items)
    if not best_printed:
        return {
            "key": "expiry_date",
            "status": "CONFLICT",
            "value_raw": None,
            "value": None,
            "confidence": None,
            "source": "",
            "evidence_ids": _ids(items),
            "reason": "EXPIRY_DATE_CONFLICT",
            "candidates": [_publish(item, "CONFLICT") for item in items],
        }
    verified = [item for item in items if item is best_printed or item.get("role_basis") == "EXPIRY_COMPUTED"]
    return {
        "key": "expiry_date",
        "status": "PROVISIONAL",
        "value_raw": best_printed.get("value_raw"),
        "value": best_printed.get("value"),
        "confidence": min(float(item.get("engine_score") or 0) for item in [best_printed]),
        "source": best_printed.get("engine") or "",
        "evidence_ids": _ids(items),
        "reason": "EXPIRY_DATE_CONFLICT",
        "requires_human_review": True,
        "candidates": [_publish(item, "CONFLICT") for item in items],
    }
```

（实现时注意修正缩进；`candidates` 的 acceptance 可对印字标 `ACCEPTED`、推算标 `CONFLICT` 以更贴 UI — 与 `_publish` 一致即可。）

- [ ] **Step 2: 在 `resolve_fields` 多值分支调用**

将原：

```python
        if key == "expiry_date" and any(item.get("role_basis") == "EXPIRY_COMPUTED" for item in accepted):
            conflict = "EXPIRY_DATE_CONFLICT"
        resolved.append({ ... CONFLICT, value: None ...})
```

改为：

```python
        if key == "expiry_date" and any(item.get("role_basis") == "EXPIRY_COMPUTED" for item in accepted):
            if _pick_printed_expiry_candidate(accepted):
                resolved.append(_resolve_expiry_value_conflict(accepted))
                continue
            conflict = "EXPIRY_DATE_CONFLICT"
        # 其余字段保持原 CONFLICT 空值逻辑
```

- [ ] **Step 3: 修改 `_append_projection`（`recognition/__init__.py`）**

```python
def _has_printed_expiry(kept: list[dict]) -> bool:
    return _pick_printed_expiry_candidate(kept) is not None  # 或内联 basis 判断


def _append_projection(kept, added, status, sources, scores, gaps):
    if not added:
        return gaps
    kept.append(added)
    if status == "adopted":
        gaps = [key for key in gaps if key != "expiry_date"]
        _mark_source(sources, scores, "expiry_date", "COMPUTED", "PASS", None, None)
    elif status == "conflict":
        if _has_printed_expiry(kept):
            _mark_source(
                sources, scores, "expiry_date", "OCR", "REVIEW",
                "EXPIRY_DATE_CONFLICT", "EXPIRY_DATE_CONFLICT",
            )
            gaps = [key for key in gaps if key != "expiry_date"]
        else:
            if "expiry_date" not in gaps:
                gaps.append("expiry_date")
            _mark_source(sources, scores, "expiry_date", "NONE", "FAIL", "EXPIRY_DATE_CONFLICT", "EXPIRY_DATE_CONFLICT")
    return gaps
```

将 `_pick_printed_expiry_candidate` 抽到 `mie.recognition.expiry_adjudicator` 或 `mie.evidence` 单一来源，避免重复（一处定义，另一处 import）。

- [ ] **Step 4: 运行契约测试 GREEN**

Run:

```bash
pytest tests/test_expiry_conflict_contract.py tests/test_candidate_gate_invariants.py tests/test_field_binding_expiry_plan.py -v
```

Expected: **PASS**（契约测试由 RED 变绿）

- [ ] **Step 5: Commit**

```bash
git add mie/evidence/__init__.py mie/recognition/__init__.py mie/recognition/expiry_adjudicator.py
git commit -m "feat: provisional printed expiry when computed conflicts"
```

---

### Task 6: 面板同源 — `project._supplier_fields` 处理 PROVISIONAL/CONFLICT

**Files:**
- Modify: `mie/application/project.py`（`_supplier_fields`）
- Create: `tests/test_publish_panel_expiry.py`

**Interfaces:**
- Consumes: `resolve_fields` 输出结构；`present_response` / `_supplier_fields`
- Produces: `field_status`=`PROVISIONAL`、`human_review_required`=True、非空 `value`

- [ ] **Step 1: 扩展 `_supplier_fields` 分支**

在 `for key in FIELD_KEYS` 循环内，在 `if status in {"RECOGNIZED", "PROVISIONAL"}` **之前**插入：

```python
        if (
            key == "expiry_date"
            and status in {"PROVISIONAL", "CONFLICT"}
            and reason == "EXPIRY_DATE_CONFLICT"
        ):
            printed = next(
                (
                    cand
                    for cand in (field.get("candidates") or [])
                    if cand.get("acceptance") in {"ACCEPTED", "CONFLICT"}
                    and cand.get("role_basis") in {"ANCHOR_SAME_LINE", "ANCHOR_NEXT_LINE", "LAYOUT_CONTEXT"}
                    and cand.get("value")
                ),
                None,
            )
            primary_value = field.get("value") or (printed or {}).get("value")
            if primary_value:
                info.append({
                    "key": key,
                    "value": primary_value,
                    "value_raw": field.get("value_raw") or (printed or {}).get("value_raw"),
                    "field_status": "PROVISIONAL",
                    "human_review_required": True,
                    "warning": "EXPIRY_DATE_CONFLICT",
                    "confidence": field.get("confidence"),
                    "source": field.get("source") or "",
                    "text_regions": text_regions_of(field, blocks, width, height) if printed else [],
                })
                continue
```

（若 Task 5 已令 `status=PROVISIONAL` 且 `value` 有值，可简化为把 `PROVISIONAL` 分支保留并确保 `reason` 映射到 `app.js` 的 `EXPIRY_DATE_CONFLICT` 文案。）

- [ ] **Step 2: 编写 `tests/test_publish_panel_expiry.py`**

```python
from __future__ import annotations

import pytest

from mie.application.project import _supplier_fields
from mie.domain.common import FIELD_KEYS
from mie.evidence import resolve_fields
from mie.recognition.candidate_gate import apply_candidate_gate
from mie.recognition import project_expiry
from mie.semantics import current

pytestmark = [pytest.mark.layer_l0, pytest.mark.layer_publish, pytest.mark.layer_expiry]


def test_supplier_fields_shows_printed_expiry_under_conflict():
    rules = current()
    production = {
        "key": "production_date", "value": "2026-09-26", "value_raw": "20260926",
        "role_basis": "ANCHOR_SAME_LINE", "engine_score": 0.9, "block_ids": ["p"],
    }
    shelf = {
        "key": "shelf_life", "value": "12个月", "value_raw": "12个月",
        "role_basis": "OBSERVATION_SHELF_LIFE", "engine_score": 0.9,
    }
    printed = {
        "key": "expiry_date", "value": "2027-09-25", "value_raw": "20270925",
        "role_basis": "ANCHOR_SAME_LINE", "engine_score": 0.9, "block_ids": ["e"],
    }
    pool = apply_candidate_gate([production, shelf, printed], rules=rules)
    added, _ = project_expiry(pool, rules)
    merged = pool + ([added] if added else [])
    resolved = {
        item["key"]: item
        for item in resolve_fields(merged, required_keys=list(FIELD_KEYS), field_rules=rules)
    }
    info, missing = _supplier_fields(resolved, {}, 1000, 1000)
    expiry = next(row for row in info if row["key"] == "expiry_date")
    assert expiry["value"] == "2027-09-25"
    assert expiry.get("human_review_required") is True
    assert "expiry_date" not in missing
```

- [ ] **Step 3: 运行测试**

Run: `pytest tests/test_publish_panel_expiry.py tests/test_expiry_conflict_contract.py -v`  
Expected: **PASS**

- [ ] **Step 4: Commit**

```bash
git add mie/application/project.py tests/test_publish_panel_expiry.py
git commit -m "fix: panel shows provisional printed expiry on conflict"
```

---

### Task 7: L1 茗宝版式合成用例

**Files:**
- Create: `tests/test_mingbao_expiry_layout_l1.py`

**Interfaces:**
- Consumes: `extract_fields`, `finish_field_route`, `resolve_fields`（与 `test_candidate_gate_invariants.test_end_to_end_flavor_like_layout` 同模式）

- [ ] **Step 1: 合成 block 布局（不依赖 `data/tasks`）**

```python
# tests/test_mingbao_expiry_layout_l1.py
from __future__ import annotations

import pytest

from mie.domain.common import FIELD_KEYS
from mie.evidence import resolve_fields
from mie.recognition import finish_field_route, extract_fields
from mie.semantics import current

pytestmark = [pytest.mark.layer_l1, pytest.mark.layer_expiry]


def _block(bid, text, x, y, w=200):
    poly = [[x, y], [x + w, y], [x + w, y + 24], [x, y + 24]]
    return {
        "block_id": bid, "text": text, "confidence": 0.95,
        "polygon_raw": poly, "line_id": y // 30, "column_id": 0,
    }


def test_mingbao_expiry_printed_vs_computed_end_to_end():
    blocks = [
        _block("pd_l", "生产日期", 10, 100, w=90),
        _block("pd_v", "20260926", 200, 98, w=100),
        _block("sl_l", "保质期", 10, 130, w=80),
        _block("sl_v", "12个月", 200, 128, w=80),
        _block("ex_l", "保质期至", 10, 160, w=90),
        _block("ex_v", "20270925", 200, 158, w=100),
    ]
    bounds = (0, 0, 500, 300)
    found = extract_fields(blocks, engine="PaddleOCR", label_bounds=bounds)
    kept, *_ = finish_field_route([], [], list(FIELD_KEYS), blocks, bounds, rule_found=found)
    resolved = {
        item["key"]: item
        for item in resolve_fields(kept, required_keys=list(FIELD_KEYS), ocr_blocks=blocks, field_rules=current())
    }
    assert resolved["expiry_date"]["value"] == "2027-09-25"
    assert resolved["expiry_date"].get("requires_human_review") or resolved["expiry_date"]["status"] == "PROVISIONAL"
```

- [ ] **Step 2: 运行（Task 5 完成后应 GREEN）**

Run: `pytest tests/test_mingbao_expiry_layout_l1.py -v`  
Expected: **PASS**；若 extract 未绑到 `保质期至`，先调整 block 坐标/文案与 `field_semantics.json` aliases 一致，**勿**在 recognition 加茗宝专用 if。

- [ ] **Step 3: Commit**

```bash
git add tests/test_mingbao_expiry_layout_l1.py
git commit -m "test(l1): mingbao-like expiry printed vs computed layout"
```

---

### Task 8: 全量回归与文档收尾

**Files:**
- Modify: `docs/regression-matrix.md`（补充本次新增测试路径）
- 现有测试文件：为关键用例加 `pytestmark`（可选，至少新文件已标记）

- [ ] **Step 1: L0 批量**

Run:

```bash
pytest -m "layer_l0" -v
```

Expected: **PASS**

- [ ] **Step 2: L1**

Run:

```bash
pytest -m "layer_l1" -v
```

Expected: **PASS**

- [ ] **Step 3: 全量**

Run:

```bash
pytest
```

Expected: **PASS**（`test_ocr_performance` 等慢测若环境无 OCR 可 skip — 保持仓库既有惯例）

- [ ] **Step 4: 更新 `docs/regression-matrix.md` 列出新增测试文件名**

- [ ] **Step 5: Commit**

```bash
git add docs/regression-matrix.md
git commit -m "docs: link new expiry regression tests in matrix"
```

---

## Spec 覆盖自检

| Spec 章节 | 任务 |
|-----------|------|
| §4.1 印字 + 须复核 | Task 2, 5, 6, 7 |
| §5 管道切片 | Task 4 |
| §6 回归矩阵 | Task 1, 8 |
| §7 不变量 | Task 2, 3, 5 |
| §8 实施顺序 | Task 1→8 顺序 |
| §2.2 publish 同源 | Task 6 |
| §2.2 茗宝验收 | Task 7 |

## 占位符扫描

无 TBD /「稍后实现」类表述；命令与路径均为仓库内真实路径。

## 执行 handoff

**Plan complete and saved to `docs/superpowers/plans/2026-12-09-mie-optimization-loop.md`.**

两种执行方式：

1. **Subagent-Driven（推荐）** — 每任务派生子代理，任务间人工/代理复查，迭代快。  
2. **Inline Execution** — 在本会话按 Task 1→8 连续实现，每 2～3 个任务设检查点。

你更想用哪一种？若直接回复「从 Task 1 开始 inline」，我将在下一条消息动手实现（仍遵守每步 pytest 验证）。