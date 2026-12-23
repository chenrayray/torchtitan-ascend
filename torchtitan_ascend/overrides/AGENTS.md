# `torchtitan_ascend/overrides/` 局部规范

本目录通过 TorchTitan 的 `@override` 机制将模型或训练组件替换为 Ascend NPU 实现。修改前先核对 [ARCHITECTURE.md](../../ARCHITECTURE.md#三层正交配置接缝) 与上游 `torchtitan/config/OVERRIDE.md`。

## 职责与接缝

1. **严格 `@override` 接入与 1:1 类名映射。**
   - 公开适配类统一命名为 `Ascend<ModelClass>`（或 `Triton<ModelClass>`），入口工厂函数统一命名为 `npu_<组件或职责>` 并通过 `derive(cfg, Ascend<ModelClass>.Config, ...)` 派生（正例见 [`common/norm.py`](common/norm.py) 与 [`kimi_k3_1/dsa_cp.py`](kimi_k3_1/dsa_cp.py)）。
   - 禁止在 `overrides/` 编写接收 `Trainer.Config` 的手工改树函数（如 `for layer in config.model.layers`），也不要为排列组合内部步骤拆出 `Fused*` / `Ascend*Fused*` 半融合子类矩阵。
   - 若组件存在 `CP<Component>` 等并行子类，核对 `@override(target=..., exact=...)` 能否同时覆盖或在同一工厂中按原类型派生对应 `AscendCP<Component>.Config`，防止命令行 `--override` 静默漏配子类。
   - 不含 `@override` 的纯底层算子绑定放在同目录 `ops/_*_ops.py` 私有叶模块；仅供实验栈（如 RL、`vllm`）使用的模块必须放入 `torchtitan_ascend/experiments/`，不得放入 `overrides/`。
2. **尊重子模块封装，禁止裸读 `.weight` 绕过包装。**
   - 配方可能将 `Linear` / `GroupedLinear` 替换为高精度或低精度子类（如 `HiMidLoLinear`、`MXFP8Linear`、LoRA）。调用线性投影时优先直接调用子模块 `self.proj(x)`；若融合算子只能接收原始权重张量，必须在构造或入口明确校验所支持的线性层类型并保留上游规定的参数/梯度精度（如 FP32 路由梯度），禁止静默读取 `.weight` 绕过已配置的 override。
3. **函数内延迟导入与构造期型号检查。**
   - 模块顶层严禁直接 `import torch_npu` 或可选算子扩展（`cann_ops_*`、`tile_kernels`、`fla_npu`、`deep_ep*` 等），保持纯 CPU 导入与 `apply_overrides` 零二进制加载。
   - 硬件限制统一在组件 `__init__` 中调用 `torchtitan_ascend.device` 的 `require_device(...)` 或 `get_device_name()`，不在 `forward` 热路径查询硬件，也不直接调用 `torch.npu.get_device_name()`。
   - 仅导入已在 `pyproject.toml` 与 [`INSTALL.md`](../../INSTALL.md) 声明构建入口的依赖，不吞掉真实依赖异常，也不静默回退 CPU/Python 参考路径。

## 提交前必跑检查

```bash
pre-commit run architecture-contracts --all-files
```
