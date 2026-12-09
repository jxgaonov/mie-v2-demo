# MIE 回归矩阵（L0 / L1 / L2）

与 [优化死循环 spec](./superpowers/specs/2026-12-09-mie-optimization-loop-design.md) §6 对齐。

## 档位

| 档位 | 含义 | 典型路径 |
|------|------|----------|
| **L0** | 合成 OCR 块、语义、闸门、有效期单元 | `pytest -m layer_l0` |
| **L1** | 版式个案（茗宝、康美等） | `pytest -m layer_l1` |
| **L2** | 全链路、面板、性能 | `pytest -m layer_l2` 或 `tests/test_pipeline.py` |

## 牵动图（改什么 → 跑什么）

| 改动区域 | 必跑 |
|----------|------|
| `config/field_semantics.json`、`date_policy` | `pytest -m "layer_l0 and layer_expiry"` |
| `mie/recognition/candidate_gate.py` | `pytest -m layer_gate` 或 `tests/test_candidate_gate_invariants.py` |
| `mie/recognition/expiry_adjudicator.py`、`project_expiry` | `tests/test_expiry_adjudicator_parity.py` `tests/test_expiry_conflict_contract.py` |
| `mie/evidence/__init__.py`（resolve） | 上列 + `tests/test_publish_panel_expiry.py` |
| `mie/application/project.py`（面板字段） | `pytest -m layer_publish` |
| `mie/application/stages.py`、发布链路 | `pytest`（全量）或 nightly L2 |

## 本计划新增测试

- `tests/test_expiry_conflict_contract.py` — 印字 vs 推算契约
- `tests/test_expiry_adjudicator_parity.py` — 萃取黄金向量
- `tests/test_publish_panel_expiry.py` — 面板字段
- `tests/test_mingbao_expiry_layout_l1.py` — 茗宝类合成 L1