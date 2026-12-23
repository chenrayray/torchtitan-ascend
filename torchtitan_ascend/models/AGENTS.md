# `torchtitan_ascend/models/` 局部规范

本目录仅存放上游锁定基线尚未提供的模型语义及模型级拓扑扩展（如跨文档/长序列 Context Parallel 参考实现）。修改本目录前先核对 [ARCHITECTURE.md](../../ARCHITECTURE.md#三层正交配置接缝)。

## 职责与接缝

1. **纯硬件无关语义。** 本目录不导入 `torchtitan_ascend.overrides`、`experiments`、`patches` 或 `torch_npu`，不在模块内判断 NPU 算子是否可用，也不通过 `if/else` 自动选择融合内核。后端选择统一交给 `overrides/` 的 `@override`。
2. **只操作 `Model.Config`。** 拓扑变换（如 `CP=1 -> CP>1`）继承上游 `ModelConfigTransform`，只接收和改写 `Model.Config`。禁止在本目录编写接收 `Trainer.Config` 的函数（`parallelism`、`training` 与 `loss.num_chunks` 对齐校验放在 `torchtitan_ascend_recipes/`）。
3. **窄钩子继承，禁止复制整段 `forward`。** 为并行或变长扩展组件时，在基类中抽取最小差异钩子（如 `_prepare_qkv`、`_exchange_compressed_kv`），子类只重写该钩子，确保输入输出投影、TP/SP 重分布（`maybe_gather_tp_input`）、`ActivationRemat` 区域与 SPMD 类型标注只有唯一实现。
4. **显式数据结构传递跨组件特征。** 组件间需要共享选词器或辅助损失中间量时，定义显式 `@dataclass(frozen=True, slots=True)`（正例见 [`kimi_k3_1/dsa.py`](kimi_k3_1/dsa.py) 的 `IndexerFeatures`），禁止用 `setattr(tensor, "_ascend_...", ...)` 在张量上挂载隐藏属性。
5. **统一前缀命名。** 模型组件内嵌 `Config`（继承 `Module`）；`CP>1` 派生类统一命名为 `CP<BaseComponent>`（如 `CPAttention`），放在独立的 `cp_*.py` 模块中单向依赖基础组件模块，避免基础模块反向导入 CP 模块，也不要混用 `*CrossDoc` 后缀或算子排布代号（如 `TND`）。

## 提交前必跑检查

```bash
pre-commit run architecture-contracts --all-files
```
