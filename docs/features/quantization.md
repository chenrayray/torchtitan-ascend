# 低精度训练

训练配方通过 [Ascend 量化 Transform](../../torchtitan_ascend/overrides/quantization/__init__.py) 为指定投影启用 MXFP8、HIF8 或 W4A8 QAT。TorchAO-Ascend 执行量化和矩阵乘法，参数初始化、并行通信和优化器更新沿用 TorchTitan 的实现。

在 Atlas 950 SuperPoD 上，按[安装指南](../../INSTALL.md#可选依赖)安装 `quant` 依赖。W4A8 的额外依赖见 [W4A8 量化感知训练](../models/kimi_k3.md#535-w4a8-量化感知训练)。

## 在配方中启用量化

先设置模型和并行配置，再将所有 Transform 一次传给 `apply_transforms`。函数返回转换后的配置副本，原配置保持不变。

以 [DeepSeek V4.1](../models/deepseek_v4_1.md#mxfp8-和-hif8-低精度训练) 为例，对第 0 层的注意力输出投影 `wo_b` 和路由专家的 `w13` 启用 MXFP8，只在 `wo_b` 上添加 LoRA 适配器。

```python
from torchtitan.config.transform import LoRATransform, apply_transforms
from torchtitan_ascend.overrides.quantization import (
    MXFP8GroupedLinearTransform,
    MXFP8LinearTransform,
)
from torchtitan_ascend_recipes.models.deepseek_v4_1 import deepseek_v4_1_debugmodel_npu

config = deepseek_v4_1_debugmodel_npu(muon=False)
output = "layers.0.attention.wo_b"
config = apply_transforms(
    config,
    [
        MXFP8LinearTransform(fqns=[output]),
        MXFP8GroupedLinearTransform(
            fqns=["layers.0.feed_forward.routed_experts.w13"]
        ),
        LoRATransform(target_modules=[output], rank=16, alpha=24.0),
    ],
)
```

## 选择投影

| 量化格式 | Dense（`Linear` 及其 TP 版本） | Grouped（路由专家的 `w13`、`w2`） |
|---|---|---|
| MXFP8 | `MXFP8LinearTransform` | `MXFP8GroupedLinearTransform` |
| HIF8 | `HIF8LinearTransform` | `HIF8GroupedLinearTransform` |
| W4A8 QAT | 暂未接入 | `W4A8QATTransform` |

只量化一类投影时，省略另一类 Transform。

- MXFP8 和 HIF8 的 `fqns` 至少包含一条相对于模型根节点的完整投影路径，不支持通配符。量化路由专家时，分发器须为 TorchTitan 原生的 `LocalTokenDispatcher` 或 `AllToAllTokenDispatcher`。
- HIF8 的两个 Transform 可通过 `quantization` 分别设置缩放参数。例如，传入 `quantization=HIF8Config(input_dst_type_max=None)` 让输入使用量化器的原生范围。[`HIF8Config`](../../torchtitan_ascend/overrides/quantization/hif8/config.py) 与 Transform 从同一个包导入。
- W4A8 用 `include` 匹配完整投影路径，再用 `exclude` 排除匹配项。两者都支持通配符，示例见 [Kimi K3](../models/kimi_k3.md#自定义选择范围)。

MXFP8 Dense 的输入、输出宽度在 TP 分片后仍须为 32 的倍数。Grouped 按输入宽度和合并后的输出宽度（`num_linears * out_features`）检查对齐，MXFP8 要求为 32 的倍数，W4A8 要求为 64 的倍数。

`kimi_k3.apply_moonep` 先在原生分发器上应用 `expert_precision` 对应的 Transform，再绑定 MoonEP。W4A8 仅支持路由专家，须设置 `dense=False`。不要对已替换的 MoonEP 专家追加 Grouped Transform 或 LoRA。

### 迁移已有配方

原 `MXFP8Transform(dense=dense, grouped=grouped)` 拆分为以下两个 Transform。将 `dense` 和 `grouped` 分别传给对应的 `fqns`，路径集合为空时省略该 Transform。

```python
transforms = []
if dense:
    transforms.append(MXFP8LinearTransform(fqns=dense))
if grouped:
    transforms.append(MXFP8GroupedLinearTransform(fqns=grouped))
```

原 `HIF8Transform` 同理，分别改用 `HIF8LinearTransform` 和 `HIF8GroupedLinearTransform`。如已自定义缩放策略，将原 `quantization` 参数传给每个启用的 HIF8 Transform。

## 与 LoRA 和 Async TP 组合

TorchTitan 先量化，再按 `LoRATransform` 的 `target_modules` 添加适配器并冻结原有权重。量化和 LoRA 可选择相同或不同的投影。在前面的 DeepSeek V4.1 示例中，若要同时适配 `w13`，将它的完整路径也加入 `target_modules`。

仅量化 Grouped 投影且不使用 LoRA 时，可以同时使用 `AsyncTensorParallelTransform`。Dense 量化和 `LoRATransform` 各自与 Async TP 互斥。

TorchTitan 只检查同一次 `apply_transforms` 调用中的组合。先做 Dense 量化，再单独应用 Async TP 时，已量化的 TP 投影仍使用同步通信。

## 新增量化配方

在[模型配方](../../torchtitan_ascend_recipes/models/)中选择投影，在对应的[模型文档](../models/README.md)中说明量化范围和运行条件。可参考 [Kimi K3.1](../models/kimi_k3_1.md#535-mxfp8-低精度训练) 的 Dense、MoE 和组合配方。量化与其他 Transform 的公共组合规则由[量化基类](../../torchtitan_ascend/overrides/quantization/base.py)声明。

如果组件绕过投影的 `forward` 直接读取权重，替换投影配置不会改变这部分计算。此时由该组件实现量化并检查兼容性。

按[维护策略](../maintenance.md#5-验收规则)从训练入口短程运行，确认选中的投影执行了量化算子，loss 和梯度有限，目标参数发生更新。启用 LoRA 时，核对最终模型的可训练参数和优化器引用，确认适配器更新且冻结权重不变。

## 测试

按[测试指南](../../tests/README.md#测试环境)准备对应的 CPU 或 NPU 环境，在仓库根目录运行。

```bash
# CPU 配置、选层和组合规则
cpu=tests/torchtitan-ascend/unit_tests/cpu
python -m pytest -q "$cpu/config/test_quantization_transforms.py" \
    "$cpu/config/test_moonep_quantization.py" \
    "$cpu/models/common/test_moonep_backward.py" \
    "$cpu/config/test_mxfp8_linear_config.py" \
    "$cpu/config/test_w4a8_qat.py" \
    "$cpu/overrides/test_hif8.py" \
    "$cpu/models/deepseek_v4_1/test_deepseek_v4_1_mxfp8.py" \
    "$cpu/models/kimi_k3_1/test_kimi_k3_1_mxfp8.py"

# Atlas 950 SuperPoD 单卡 MXFP8 投影对照与双卡专家并行
test_file=tests/torchtitan-ascend/unit_tests/gpu/distributed/test_mxfp8_grouped_ep.py
python -m pytest -q -rs "$test_file" -k projection
torchrun --standalone --nproc-per-node=2 -m pytest -q -rs "$test_file" -k test_mxfp8_native_dispatcher_ep2
```
