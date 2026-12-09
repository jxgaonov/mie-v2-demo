## MIE PR 自检

- [ ] **Layer**（可多选）：`expiry` / `gate` / `supplier` / `publish` / `semantics` / `other`
- [ ] **已跑档位**（对照 [regression-matrix.md](./regression-matrix.md)）：
  - [ ] L0
  - [ ] L1
  - [ ] L2 / 全量 `pytest`
- [ ] 若改 `field_semantics.json`：已 bump `rules_version` 并说明
- [ ] 新个案 bug：已加 L1 合成测试，避免只修代码不加矩阵