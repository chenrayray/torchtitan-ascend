# MXFP8 训练

本仓通过 TorchTitan 的 `ModelConfigTransform` 和 Linear / GroupedLinear 的计算扩展接口接入 TorchAO-Ascend。量化、缩放和前向/反向 GEMM 由 TorchAO-Ascend 实现；参数构造、初始化、TP 通信、专家分发、remat 和优化器生命周期沿用 TorchTitan。

## 依赖

完成[基础安装](../../INSTALL.md)，使用 Ascend 950。在本仓根目录安装 MXFP8 依赖：

```bash
uv pip install -c constraints.txt --override overrides.txt -e '.[quant]'
```

该 extra 在 [`pyproject.toml`](../../pyproject.toml) 中固定匹配的 TorchAO 与 [TorchAO-Ascend](https://gitcode.com/Ascend/torchao-ascend) 版本，提供 grouped GEMM 的 `EOI` 权重布局支持。

## 接入方式

在模型配方中，将需要量化的层的完整路径填入 `MXFP8Transform`，再通过 `apply_transforms` 应用到配置。`dense` 和 `grouped` 可以单独使用，也可以组合使用：

| 选项 | 量化对象 |
|---|---|
| `dense` | 普通线性层（含 TP 版本），如注意力、FFN 和共享专家中的投影 |
| `grouped` | TorchTitan 原生路由专家中的分组线性层，如 `w13`、`w2` |

```python
from torchtitan.config.transform import apply_transforms
from torchtitan_ascend.overrides.quantization import MXFP8Transform

config = apply_transforms(
    config,
    [
        MXFP8Transform(
            dense=frozenset({"layers.0.attention.wq_a"}),
            grouped=frozenset({"layers.0.feed_forward.routed_experts.w13"}),
        )
    ],
)
```

上例将第 0 层的注意力投影 `wq_a` 和路由专家投影 `w13` 的矩阵乘改为 MXFP8。只有列出的层参与量化，其余层保留原精度；权重存储和并行通信沿用原配置。

自定义量化范围时，矩阵乘的输入、输出宽度（包括 TP 分片后的局部宽度）须为 32 的倍数。具体配方和量化层清单见 [DeepSeek V4.1](../models/deepseek_v4_1.md#mxfp8) 和 [Kimi K3.1](../models/kimi_k3_1.md)。

## 验证入口

按[测试指南](../../tests/README.md#cpu)准备 CPU 环境，在仓库根目录运行测试。

```bash
python -m pytest \
    tests/torchtitan-ascend/unit_tests/cpu/models/deepseek_v4_1/test_deepseek_v4_1_mxfp8.py \
    tests/torchtitan-ascend/unit_tests/cpu/config/test_mxfp8_linear_config.py -q
```

DeepSeek 配置测试只省略已有 NPU 算子 override 的激活，实际执行配方、量化 transform 和 BF16 专家 override；Linear CPU 用例验证参数布局与原生计算边界，不执行 MXFP8 kernel。

在满足依赖的 Ascend 950 环境，从本仓根目录运行组件对照和真实双卡 EP：

```bash
python -m pytest \
    tests/torchtitan-ascend/unit_tests/gpu/distributed/test_mxfp8_grouped_ep.py -k projection -q -rs
torchrun --standalone --nproc-per-node=2 \
    -m pytest tests/torchtitan-ascend/unit_tests/gpu/distributed/test_mxfp8_grouped_ep.py \
    -k test_mxfp8_native_dispatcher_ep2 -q -rs
```

组件用例包含 Kimi 和 DeepSeek V4.1 debug/stripped 专家宽度，比较输出、输入梯度、权重梯度及参数更新，并覆盖空专家。其容差仅用于这些组件，不是模型 loss 或训练质量的验收标准。skip 不计为通过，组件对照也不证明训练收敛、TP/FSDP 或 checkpoint 恢复正确；验收遵循[维护策略](../maintenance.md#5-验收规则)。
