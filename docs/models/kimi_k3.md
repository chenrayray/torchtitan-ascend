# Kimi K3

## 1. 模型概述

Kimi K3 使用 Kimi Delta Attention（KDA）与 Multi-head Latent Attention（MLA）混合解码器、LatentMoE、Attention Residuals 和 MoonViT-V2 视觉编码器，支持图文输入的自回归训练。本仓复用 TorchTitan 的 debugmodel 配方和训练入口，在本地 flavor 中定义 7B 规格，并为部分算子提供 Ascend 实现。

### 1.1 模型规格与训练配置

| 模型规格 / flavor | 参数量 / 激活参数量 | 类型 | 上下文长度 / 输入尺寸 | MODULE | CONFIG | 默认数据 |
|---|---|---|---|---|---|---|
| `debugmodel` | 约 26.88M / 18.34M，含视觉编码器 | MoE，17 层、8 个路由专家、top-2 | 默认 2048 tokens，每张图像最多 256 个 patch token | `torchtitan_ascend_recipes.models.kimi_k3` | `kimi_k3_debugmodel_npu` | 内置 CC-12m 图文测试数据 |
| `debugmodel` W4A8 | 同 debugmodel | 同一模型，路由专家的 `w13/w2` 启用 W4A8 QAT | 同上 | `torchtitan_ascend_recipes.models.kimi_k3` | `kimi_k3_debugmodel_w4a8_npu` | 同上 |
| `kimi-k3-7B` 基线 | 约 7.466B / 3.471B，含视觉编码器 | MoE，13 层、32 个路由专家、top-2、2 个共享专家 | 同上 | `torchtitan_ascend_recipes.models.kimi_k3` | `kimi_k3_7b_npu` | 同上 |
| `kimi-k3-7B` MoonEP | 同 7B 基线 | 同一模型，使用 MoonEP 常驻专家 | 同上 | `torchtitan_ascend_recipes.models.kimi_k3` | `kimi_k3_7b_moonep` | 同上 |

7B 为本仓自定义规格，具体配方设置见 [CONFIG 设置](../../torchtitan_ascend_recipes/models/kimi_k3.py)。

### 1.2 特性支持

| 特性 | 说明 |
|---|---|
| BF16 训练 | 支持基于 BF16 低精度数据类型进行模型训练 |
| FSDP2 / HSDP | 支持完全分片数据并行和混合分片数据并行训练 |
| DDP | 支持多卡分布式数据并行训练 |
| Tensor Parallel（TP） | 支持张量并行训练使用，优化器支持 AdamW 实现 |
| Pipeline Parallel（PP） | 支持多卡流水线并行训练 |
| Context Parallel（CP） | 支持多卡上下文并行训练 <br> MLA 支持 Ulysses 和 AllGather-KV 实现 <br> KDA 支持 Ulysses 和 KCP 实现 |
| Expert Parallel（EP，MoE） | 支持多卡混合专家并行训练 |
| `torch.compile` | 支持图编译与局部编译，局部编译配置排除 `gated_rmsnorm` |

## 2. 环境安装

按[基础安装](../../INSTALL.md)准备环境，并安装对应芯片的 [FLA NPU wheel](../../INSTALL.md#fla-npu)。

将 `torchtitan-ascend` 和 `torchtitan` 的实际项目路径设为环境变量。

```bash
export ASCEND_REPO=/absolute/path/to/torchtitan-ascend
export TORCHTITAN_SRC=/absolute/path/to/torchtitan
```

### 安装 MoonEP（可选）

使用 MoonEP 配方时，参考 [MoonEP 昇腾后端安装指南](https://gitcode.com/Ascend/MoonEP/blob/dev_npu/npu_patch/README.md)。

### 安装 TileKernels

执行以下命令，在本仓根目录安装 TileKernels 及配套的 TileLang，为视觉 RoPE 融合算子提供依赖。

```bash
cd "$ASCEND_REPO"
python -m pip install -e ".[tilekernels]"
```

## 3. 数据集准备

使用 TorchTitan 源码中的 `tests/assets/cc12m_test`，无需另外下载数据。

## 4. Tokenizer下载

使用 TorchTitan 自带的 `tests/assets/tokenizer`，无需下载生产模型 tokenizer。

## 5. 启动训练

按[运行验证](../../INSTALL.md#运行验证)加载训练环境。FLA-NPU wheel 会在 Python 启动时注册算子路径。以下命令设置 `torch.compile` 编译后端。

```bash
export TORCHINDUCTOR_NPU_BACKEND=triton_experimental
export TORCHINDUCTOR_COMPILE_THREADS=1
export TORCHNPU_PRECOMPILE_THREADS=1
```

### 5.1 单卡训练

```bash
cd "$TORCHTITAN_SRC"
ASCEND_RT_VISIBLE_DEVICES=0 NGPU=1 ENTRYPOINT=torchtitan_ascend.train \
    MODULE=torchtitan_ascend_recipes.models.kimi_k3 CONFIG=kimi_k3_debugmodel_npu \
    ./run_train.sh
```

可追加 `--output-dir ./outputs/kimi-k3-debug` 指定输出目录，默认不保存 checkpoint。

- loss 曲线

  ![Kimi K3 debugmodel 未启用融合算子的单卡 2000 步 loss 曲线](https://raw.gitcode.com/user-images/assets/9763158/9f6a08bd-0541-4e39-8b0f-81b02953091d/image.png)

### 5.2 多卡训练

以**单机 8 卡纯 FSDP 配置**为示例。

构建带有以下并行配置的配方，保存为 `$TORCHTITAN_SRC/kimi_k3_fsdp2_config.py`，修改命令配置 `MODULE` 和 `CONFIG` 以指向该配方。

```python
from torchtitan_ascend_recipes.models.kimi_k3 import kimi_k3_debugmodel_npu


def train_config():
    config = kimi_k3_debugmodel_npu()
    config.parallelism.data_parallel_replicate_degree = 1
    config.parallelism.data_parallel_shard_degree = 8
    config.parallelism.tensor_parallel_degree = 1
    config.parallelism.pipeline_parallel_degree = 1
    config.parallelism.context_parallel_degree = 1
    config.parallelism.expert_parallel_degree = 1
    return config
```

运行 8 卡训练。

```bash
cd "$TORCHTITAN_SRC"
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NGPU=8 \
    ENTRYPOINT=torchtitan_ascend.train \
    MODULE=kimi_k3_fsdp2_config CONFIG=train_config \
    ./run_train.sh
```

### 5.3 可选训练特性

| 支持特性 | 启用方式 | 备注 |
|---|---|---|
| MoonEP | 使用 `kimi_k3_7b_moonep` 配方 | 要求 Ascend 950 且 EP 并行数 > 1 |
| Context Parallel（CP） | 设置 CP 度，构建新配方以调用 `apply_cp_transform` | 要求连续序列分片，关闭 CP 负载均衡。KDA 的 Ulysses 实现要求注意力头数能被 TP × CP 整除 |
| NPU 融合算子 | 构建新配方以调用 `apply_npu_fusion` | 需要 Ascend 950，普通 RMSNorm 使用 AscendC，sigmoid 门控 RMSNorm 使用 Triton，视觉 RoPE 依赖 TileKernels，SiTU-GLU 依赖 `cann_ops_nn` |
| 融合 MoE 算子 | 在 Python 配方中向 `config.override.imports` 追加所选后端 | 要求 Ascend 950 且 EP 并行数 > 1 |
| W4A8 QAT | 使用 `kimi_k3_debugmodel_w4a8_npu` | 要求 Ascend 950 |

#### 5.3.1 MoonEP

已提供带有 MoonEP 功能的配方，修改命令配置 `MODULE` 和 `CONFIG` 以指向该配方。配方默认使用 EP2 / DP shard2 和 MTE 同步。

```bash
cd "$TORCHTITAN_SRC"
ASCEND_RT_VISIBLE_DEVICES=0,1 NGPU=2 \
    ENTRYPOINT=torchtitan_ascend.train \
    MODULE=torchtitan_ascend_recipes.models.kimi_k3 \
    CONFIG=kimi_k3_7b_moonep \
    ./run_train.sh
```

#### 5.3.2 上下文并行（Context Parallel）

构建带有 `apply_cp_transform` 的配方，修改命令配置 `MODULE` 和 `CONFIG` 以指向该配方。函数默认采用 Ulysses MLA 和 Ulysses KDA。

```python
from torchtitan_ascend_recipes.models.kimi_k3 import (
    apply_cp_transform,
    kimi_k3_debugmodel_npu,
)


def debug_cp2():
    config = kimi_k3_debugmodel_npu()
    config.parallelism.data_parallel_shard_degree = 1
    config.parallelism.context_parallel_degree = 2
    config.parallelism.context_parallel_load_balancer = None
    return apply_cp_transform(config, kda_cp_backend="ulysses", mla_cp_backend="ulysses")
```

KDA 可选 `ulysses`（默认）、`kcp`（AllGather 状态摘要）和 `kcp_p2p`（P2P 状态扫描）。P2P 使用 FSDPTurbo 的 `KdaCPContext`，在 Titan 已建立的 CP 通信组上交换前向状态和反向梯度摘要。两种 KCP 共用连续序列分片、打包文档边界、短卷积和本地 AscendC 算子。MLA 通过 `mla_cp_backend` 独立选择。

选择 `kcp_p2p` 时，在已配置好 K3 训练依赖的 Python 环境中安装 FSDPTurbo。以下命令固定到本配方验证过的提交；`--no-deps` 保留训练环境中配套的 PyTorch 和 Ascend 依赖。

```bash
python -m pip install --no-deps "fsdp-turbo @ git+https://gitcode.com/Ascend/FSDPTurbo.git@4a0350c4dcb7d6436d488ba1911e618fecc6c2e0"
python -c "from fsdp_turbo.distributed.context_parallel.kda_hybrid.p2p import KdaCPContext"
```

将上述配方的 `kda_cp_backend` 设为 `"kcp_p2p"`，即可沿用 Titan 的训练入口运行 P2P KCP。

#### 5.3.3 NPU 融合算子

构建带有 `apply_npu_fusion` 的配方，修改命令配置 `MODULE` 和 `CONFIG` 以指向该配方。

```python
from torchtitan_ascend_recipes.models.kimi_k3 import apply_npu_fusion, kimi_k3_debugmodel_npu


def debug_fusion(attn_backend="varlen"):
    config = kimi_k3_debugmodel_npu(attn_backend=attn_backend)
    apply_npu_fusion(config)
    return config
```

KDA 默认对 Q、K、V 分别执行短卷积。在自定义配方中调用 `apply_npu_adapter(config, concat_qkv=True)` 可将三路拼接后执行一次卷积。

#### 5.3.4 融合 MoE 算子

构建带有 `EP并行` 的配方，修改命令配置 `MODULE` 和 `CONFIG` 以指向该配方。

```python
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan_ascend_recipes.models.kimi_k3 import kimi_k3_debugmodel_npu


def debug_ep8():
    config = kimi_k3_debugmodel_npu(
        parallelism=ParallelismConfig(expert_parallel_degree=8)
    )
    # <MoE 后端代码>
    return config
```

需要在上述示例代码中 `MoE 后端代码` 区域通过 override 机制选择不同的 MoE 后端实现：

**MC2**

```python
    config.override.imports.append(
        "torchtitan_ascend.overrides.common.moe.mc2_routed_experts.npu_mc2_routed_experts"
    )
```

**All-to-all dispatcher（融合 permute/unpermute）**

```python
    config.override.imports.append(
        "torchtitan_ascend.overrides.common.moe.token_dispatcher.npu_token_dispatcher"
    )
```

**DeepEP-Ascend**

```python
    experts = config.model.layers[1].feed_forward.routed_experts
    config.override.imports.append((
        "torchtitan_ascend.overrides.deepep.experts.npu_deepep",
        {
            "num_max_tokens_per_rank": config.training.num_tokens_per_microbatch_per_dp_rank,
            "hidden_dim": experts.w13.in_features,
        },
    ))
```

**HyperMulticore MegaMoE**

```python
    config.override.imports.append((
        "torchtitan_ascend.overrides.hyper_parallel.megamoe.npu_megamoe",
        {"dispatch_mode": "push"},
    ))
```

#### 5.3.5 W4A8 量化训练

`kimi_k3_debugmodel_w4a8_npu` 配方启用量化感知训练（QAT），让模型在训练时适应低精度计算带来的误差。量化范围仅包含各层路由专家的 `w13/w2` 投影；路由器、注意力、普通及共享前馈网络、LatentMoE 上下投影保持原实现。

硬件仅支持 Ascend 950。在第 2 节环境基础上，使用以下固定依赖组合：

| 组件 | 版本 | 提交 |
|---|---|---|
| torchao | `0.18.0` | `5f2baf9d575cf732362594c998c399902942531f` |
| torchao-ascend | `0.18.0` | [`45ec879f`](https://gitcode.com/Ascend/torchao-ascend/commit/45ec879f375ee43aad68ab20d67169b96878c6d1) |

按插件的 W4A8 使用说明准备原生 CANN 算子，并安装与训练环境匹配的 `cann_ops_nn` Torch 扩展。权重格式转换使用扩展注册的 `torch.ops.cann_ops_nn.mx_to_block_mx_quant`。 [W4A8 使用说明](https://gitcode.com/Ascend/torchao-ascend/blob/45ec879f375ee43aad68ab20d67169b96878c6d1/docs/W4A8_QAT_usage.md) · [CANN Torch 扩展构建说明](https://gitcode.com/cann/ops-nn/tree/master/torch_extension)

本仓通过插件公开接口 `torchao.w4a8.w4a8_grouped_mm` 执行专家分组矩阵乘法，无需另行调用插件的 `prepare/convert` 接口。缺少依赖或硬件不满足要求时直接报错，不自动回退到 BF16 或 CPU 模拟量化。

完成第 5 节环境设置后，在 TorchTitan 源码目录启动：

```bash
cd "$TORCHTITAN_SRC"
ASCEND_RT_VISIBLE_DEVICES=0 NGPU=1 ENTRYPOINT=torchtitan_ascend.train \
    MODULE=torchtitan_ascend_recipes.models.kimi_k3 CONFIG=kimi_k3_debugmodel_w4a8_npu \
    ./run_train.sh
```

使用 `CONFIG=kimi_k3_debugmodel_npu` 即恢复 BF16 默认路径。

##### 自定义选择范围

使用 `apply_transforms()` 在构造模型前复制并转换配置，原配方不被修改。例如仅量化 `w13`，排除第 1 层（第 0 层为普通前馈网络）：

```python
from torchtitan.config.transform import apply_transforms
from torchtitan_ascend.overrides.quantization import W4A8QATTransform
from torchtitan_ascend_recipes.models.kimi_k3 import kimi_k3_debugmodel_npu


def custom_qat():
    return apply_transforms(
        kimi_k3_debugmodel_npu(),
        [W4A8QATTransform(
            include=["layers.*.feed_forward.routed_experts.w13"],
            exclude=["layers.1.feed_forward.routed_experts.w13"],
        )],
    )
```
