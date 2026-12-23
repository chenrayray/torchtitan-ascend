# `torchtitan_ascend_recipes/` 局部规范

本目录是全仓**唯一组装与变换 `Trainer.Config`（或实验 `Controller.Config`）的配置层**。修改前先阅读 [ARCHITECTURE.md](../ARCHITECTURE.md#三层正交配置接缝)。

## 配方编写规范

1. **命名与职责约定。**
   - `torchtitan_ascend_recipes/models/` 中供命令行 `--config` 直接选择的无必填参公开配方函数，按 `<模型>_<规格>_npu` 固定规模命名（不读取 `WORLD_SIZE` 动态分支，也不默认开启实验特性）。
   - 修改已有 `Trainer.Config` 以启用可选特性（如融合算子、CP、量化、EP 后端）的公开辅助函数，统一命名为 `apply_<功能名>(config: Trainer.Config, ...)`（正例见 [`models/kimi_k3_1.py`](models/kimi_k3_1.py) 的 `apply_cp_transform`）。
2. **三步标准组装流程与浅拷贝隔离。**
   - 在 `apply_<功能名>` 中按固定顺序组合：① 校验 `config.parallelism`、`config.training`（含 `max_context_length`、`num_tokens_per_microbatch_per_dp_rank`）与 `config.loss`（如 `ChunkedLossWrapper.num_chunks` 对单卡 CP 分片长度的整除要求）；② 调用 `apply_transforms(config, [...])` 应用 `ModelConfigTransform`；③ 调用 `torchtitan_ascend.config.override_utils` 的 `add_override` / `swap_override` 登记 `@override`。
   - `dataclasses.replace` 与 `derive` 均为浅拷贝：修改 `config.dataloader`、`config.override.imports` 或嵌套列表前必须先做独立拷贝，**严禁原地污染原配方对象**。
3. **纯 CPU 可构建，零硬件探测与零隐式环境变量。**
   - 配方构建与 `apply_overrides` 全程不得调用 `require_device` / `get_device_name`，也不得触发 `torch_npu` 加载。
   - 可复用的配置构建函数通过显式参数接收资产路径与设备列表，不在内部辅助函数中硬编码 `os.environ[...]` 或跨模块调用其他配方的 `_` 私有函数。新增或改名公开配方后同步更新 [`README.md`](README.md) 与 [`docs/models/README.md`](../docs/models/README.md)。

## 提交前必跑检查

```bash
pre-commit run architecture-contracts --all-files
```
