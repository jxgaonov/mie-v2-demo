# MIE 字段抽取：跳出「修 A 出 B」优化死循环

**状态**：已评审（对话确认）  
**日期**：2026-12-09  
**范围**：`mie-v2-demo` 识别管线、语义配置、结果发布与调试面板  
**非目标**：替换 OCR/VLM 模型、重做前端、一次性重写全部 `recognition/__init__.py`

---

## 1. 背景与问题

团队在修个别标签/版式 bug 时反复出现：**修 A 引入 B，修 B 引入 C**。问题横跨四类（均成立）：

| 代号 | 现象 |
|------|------|
| A | 跨字段牵制：改日期/保质期逻辑牵连批次、品名、供应商 |
| B | 多层打架：OCR 锚点、rule-kie 推算、候选闸门、VLM、resolve 结论不一致 |
| C | 版式分叉：修好某一供应商版式，另一类版式回归 |
| D | 引擎与面板不同步：须复核/未识别/框色与 published 结果不一致 |

根因归纳：

1. **字段裁决权分散**，无统一优先级表；`field_semantics.json` 与 `recognition`、`candidate_gate`、`project_expiry`、VLM 采纳各自「纠错」。
2. **`recognition/__init__.py` 职责过重**，邻域逻辑耦合，补丁易误伤。
3. **冲突时的产品语义不清**（例：印字有效期与「生产日期 + 保质期」推算差 1 天 → 对外像「未识别」）。
4. **测试量大但缺分层契约**：有个案与不变量测试，缺「改了哪一层、必跑哪一档」的矩阵。

已有资产（须保留并扩展）：`tests/test_candidate_gate_invariants.py`、`tests/test_field_binding_expiry_plan.py`、`config/field_semantics.json`（含 `forbid_shared_value`、`date_policy`）等。

---

## 2. 目标与成功标准

### 2.1 目标

1. **冲突可解释、可复核**：有证据时不打成「未识别」；须复核须带 `conflict_reason`。
2. **管道可切片**：有效期裁决等有单模块、单入口；PR 标明所动层。
3. **回归可分级**：L0/L1/L2 矩阵；改语义/闸门/有效期时跑法明确。
4. **展示与引擎同源**：面板与 API 以 `published_result` 为唯一事实来源。

### 2.2 成功标准（验收）

- [x] 印字有效期 + 推算差 1 天（茗宝类）：`expiry_date` 展示印字值，状态为须复核，保留推算旁路信息；L1 茗宝用例锁死。
- [ ] `apply_candidate_gate` 与 `project_expiry` 现有不变量测试全集仍绿；萃取模块后无行为漂移（同一输入比特级一致或文档列明的允许差异为零）。
- [ ] 新增 PR 检查清单：Layer + 必跑档位（文档化）。
- [ ] 至少一处「面板 vs publish」不一致（若仍存在）在统一 publish 后消除，并有 L2 或集成测试覆盖。

---

## 3. 方案概述（契约 + 切片 + 矩阵 + 冲突产品策略）

不采用「凡冲突只堆 if 补丁」或「纯引擎继续互相覆盖」。

采用：

- **最小契约**：字段冲突时的优先级与不变量（先测后改或先测同时改）。
- **技术切片**：固定管道阶段，搬迁不改行为。
- **个案矩阵**：L0/L1/L2 与牵动图。
- **产品策略**：`EXPIRY_PRINTED_VS_COMPUTED` 等冲突 → **保留印字候选 + 须复核**，不删证据、不置空冒充「未识别」。

---

## 4. 产品策略：冲突与须复核

### 4.1 `EXPIRY_PRINTED_VS_COMPUTED`

**优先级（默认）**：标签上已有明确日历失效日（如 `保质期至 yyyyMMdd` / `yyyy-mm-dd`）时 **以印字为准**；仅当 **没有** 可采纳的印字失效日时，才用「生产日期 + 保质期（12 个月、1 年等）」推算并采纳。

**定义**：存在锚点绑定的印字 `expiry_date`，且与由 `production_date`（或 policy 允许的起点）+ `shelf_life` 按 `date_policy` 推算的日期不一致（含差 1 天）。

**规则**：

| 项 | 行为 |
|----|------|
| 对外主值 `expiry_date` | 有印字证据时 **优先印字**（不因推算不一致而清空） |
| `verification_status` | `须复核`（或项目现有等价枚举） |
| 辅助信息 | 保留 `computed_expiry`（或 observation 字段）与 `conflict_reason` |
| UI 红框 | 表示待人工确认，文案避免「未识别」 |
| `forbid_shared_value` | **仍禁止**用生产日期行冒充有效期；印字失效日行是 **独立候选**，与禁止「同值复用」不冲突 |

**非目标**：本阶段不强制业务采纳推算还是印字；人工复核为终裁。

### 4.2 通用冲突模板（后续字段复用）

`primary_value` + `alternate_hypothesis` + `review_reason` + `evidence_refs`。

其他字段冲突先列 reason code，再按表实现；禁止 silent override 到空值。

---

## 5. 技术架构

### 5.1 管道（目标边界）

```
OCR blocks
  → extract_fields
  → candidate_gate
  → expiry_adjudicator   ← 新建：封装 project_expiry / rebuild_expiry / 印字 vs 推算
  → resolve_fields
  → VLM（可选）
  → published_result      ← 面板 / API 唯一读源
```

### 5.2 模块职责

| 模块 | 职责 | 禁止 |
|------|------|------|
| `candidate_gate` | 锚点绑定、同值禁止、幂等 | 内联修改 expiry 采纳策略 |
| `expiry_adjudicator` | 推算、pending reason、冲突时输出 review 结构 | 改供应商/品名逻辑 |
| `published_result` | 终态字段、复核态、证据多边形 ID | 面板私自再算一版 |

### 5.3 萃取原则

第一阶段 **搬迁、零行为变更**；CI 全绿后再改茗宝等个案。

`stages.py` / `recognition/__init__.py` 中对 `project_expiry` 的调用改为经 `expiry_adjudicator` 公共 API。

---

## 6. 回归矩阵（case matrix）

### 6.1 档位

| 档位 | 内容 | 触发时机 |
|------|------|----------|
| **L0** | 合成 block；gate 幂等；`project_expiry` / date_policy；字段语义单测 | 改 `semantics`、`candidate_gate`、`expiry_adjudicator`、`field_semantics.json` |
| **L1** | 茗宝、康美、`scripts/repro_*.py` 对应固化用例 | 改 `extract_fields`、layout、供应商/版式相关 |
| **L2** | `test_pipeline`、全链、可选真实 OCR | nightly / 发版前 / 改 `stages` 或 publish |

### 6.2 牵动图（维护于 `docs/` 或 README 小节）

示例：

- 改 `date_policy` → L0 全部 expiry + L1 含 `shelf_life` 的用例
- 改 `forbid_shared_value` → L0 gate 不变量 + L1 生产日期/有效期同行样例
- 改 `published_result` → L2 + 面板相关测试（`test_result_panel*`）

实现手段：pytest markers（如 `@pytest.mark.layer_expiry`）或目录约定；PR 模板勾选 Layer 与档位。

---

## 7. 不变量（契约测试，优先于个案补丁）

1. **Gate 幂等**：`apply_candidate_gate(apply_candidate_gate(x)) == apply_candidate_gate(x)`。
2. **印字保留**：存在 `ANCHOR_*` 绑定印字 expiry 且与推算 conflict 时，gate 不得 demote 印字候选至丢失；adjudicator 输出须复核而非 NONE。
3. **同值禁止**：推算与印字不一致时，不得仅保留 production 日期作为 expiry 对外值（与现有 `test_gate_does_not_demote_printed_expiry_when_differs_from_production` 意图一致，与 4.1 对齐后可能调整断言自「adopted 推算」改为「印字 + review」——**以 4.1 产品表为准**）。
4. **Publish 同源**：同一 run 的 API 与面板 JSON 字段集合与复核态一致（字段级 diff 测试）。

---

## 8. 实施顺序

| 步骤 | 内容 | 完成定义 |
|------|------|----------|
| 1 | 为 4.1 / §7 增加测试（可先 xfail 标明靶子） | 测试表达产品意图 |
| 2 | 萃取 `expiry_adjudicator`，调用点替换 | L0 全绿，无行为差 |
| 3 | 统一 debug 面板读 `published_result` | D 类问题复现路径关闭 |
| 4 | 实现 4.1 冲突语义 + 茗宝 L1 | 截图场景验收 |
| 5 | PR 模板 + marker/牵动图文档 | 团队可执行 |

**禁止**：跳过步骤 2 直接在大文件中加茗宝特例。

---

## 9. 风险与缓解

| 风险 | 缓解 |
|------|------|
| 萃取时微妙行为漂移 | 黄金向量：萃取前后对固定 candidate 列表快照对比 |
| 旧测试断言「采纳推算」与 4.1 冲突 | 步骤 1 明确以产品表更新断言 |
| 矩阵过全导致 CI 慢 | L2 仅 nightly；L0 保持秒级 |
| 面板仍双轨 | 步骤 3 单独排期，不与其他逻辑混杂 |

---

## 10. 开放问题（实现前可关闭）

1. **Other 约束**（对话未展开）：若合规要求「差一天必须自动以推算为准」，需修订 4.1 并单列 reason code。
2. **须复核枚举**：与现有 `verification` 模块字段名对齐（实现时对照 `mie/verification`）。

---

## 11. 参考

- `config/field_semantics.json` — `candidate_policy`, `date_policy`
- `mie/recognition/__init__.py` — `project_expiry`, rule-kie
- `mie/recognition/candidate_gate.py`
- `tests/test_candidate_gate_invariants.py`
- `tests/test_field_binding_expiry_plan.py`

---

## 修订记录

| 版本 | 日期 | 说明 |
|------|------|------|
| 1.0 | 2026-12-09 | 初稿，对话评审通过 |