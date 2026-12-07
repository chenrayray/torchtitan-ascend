# Kimi K3.1

## 1. 模型概述

Kimi K3.1 使用 Kimi Delta Attention（KDA）和 DeepSeek Sparse Attention（DSA）混合解码器，并沿用 Kimi K3 的 LatentMoE、Attention Residuals 和视觉编码器，支持图文自回归训练。

### 1.1 模型规格与训练配置

| 模型规格 / flavor | 模型规模 | 文本层 / 注意力 | 默认上下文 | MODULE | CONFIG | 默认数据 |
|---|---|---|---|---|---|---|
| `debug` | 7168 维，64 个路由专家 | 8 层，6 层 KDA、2 层 DSA，96 头 | 16384 tokens | `torchtitan_ascend_recipes.models.kimi_k3_1` | `kimi_k3_1_reduced_npu` | `cc12m-test`（样本 packing） |
| `Kimi-K3.1-Pro` | 完整 Pro 结构 | 93 层，69 层 KDA、24 层 DSA，96 头 | 2048 tokens | 同上 | `kimi_k3_1_pro_npu` | `cc12m` |

两条配方每个 token 选择 16 个专家，词表大小为 163840，视觉编码器为 27 层。Pro 配方包含 896 个路由专家，模型结构以发布配置为准。 [Kimi K3.1 Pro 配置](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/config.json)

### 1.2 特性与配置约束

| 特性 | 说明 |
|---|---|
| BF16 图文训练 | 两个配方均使用图文输入和 BF16 训练，从随机初始化开始 |
| KDA | Ascend 配方启用 FLA NPU 的 KDA 和短卷积 |
| DSA | Ascend 配方启用 稀疏 Flash Attention（SFA）和 Indexer 梯度与 KL loss 融合算子 <br> 默认 Indexer 为 32 头、每头 128 维，Top-K 为 2048 |
| HyperParallel 优化器 Swap |默认关闭；可通过 override 将原优化器替换为 HyperParallel 优化器并启用优化器 Swap 功能 |
| `torch.compile` | Ascend 配方的局部编译配置排除 `gated_rmsnorm` |

## 2. 环境安装

在 Atlas 950 SuperPoD 上使用 950DT 卡、Linux aarch64、CANN `9.2.1`、驱动 `26.2.0.b020` 和配套固件。Python、PyTorch、TorchNPU 和 Triton-Ascend 版本见[精度验证环境](#6-精度验证)。复现实测环境时，Triton-Ascend launcher 使用 C++20。 [C++20 launcher 补丁](../../fixes/triton-ascend/TA-3-cxx20-launcher.patch)

按[全局 FLA 安装说明](../../INSTALL.md#fla-npu)安装适用于 Ascend 950 的 A5 wheel。

### 构建 SFAG 算子

通过执行以下命令以构建 Sparse Flash Attention Grad（SFAG）融合算子以支持 Kimi K3.1 模型所需的尺寸配置。

```bash
git clone --branch v9.2.0 https://gitcode.com/cann/ops-transformer.git
git -C ops-transformer apply $TITAN_ASCEND/fixes/ops-transformer/sfag-query-heads.patch
cd ops-transformer
bash build.sh --pkg --soc=ascend950 --ops=sparse_flash_attention_grad --vendor_name=kimik31_sfag -j64
bash build_out/cann-ops-transformer-kimik31_sfag_linux-aarch64.run
```

在训练时，通过以下命令加载该反向算子。

```bash
SFAG_OPP="$ASCEND_HOME_PATH/opp/vendors/kimik31_sfag_transformer"
export ASCEND_CUSTOM_OPP_PATH="$SFAG_OPP${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$SFAG_OPP/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

## 3. 数据集准备

debug 配方使用 TorchTitan 的 `tests/assets/cc12m_test`，默认启用样本 packing。Pro 配方使用 `cc12m` 流式数据，数据源为 `pixparse/cc12m-wds`。

## 4. Tokenizer 准备

两个配方默认使用 TorchTitan 的 Kimi K3 多模态 tokenizer 和自带的 `tests/assets/tokenizer` 测试资产。Pro 配方可通过 `hf_assets_path` 指定兼容的 tokenizer 资产目录。官方 Pro 的 `tiktoken.model` 需要转换成当前加载器支持的格式后才能使用。

## 5. 启动训练

按 Kimi K3 指南设置 `ASCEND_CUSTOM_OPP_PATH` 和 NPU 编译环境变量。从所安装的 TorchTitan 源码根目录运行以下命令。 [训练环境配置](kimi_k3.md#5-启动训练)

### 5.1 debug 配方

以下命令以单机 8 卡为例。配方默认运行 10 步，关闭 checkpoint 保存。

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NGPU=8 \
    ENTRYPOINT=torchtitan_ascend.train MODULE=torchtitan_ascend_recipes.models.kimi_k3_1 \
    CONFIG=kimi_k3_1_reduced_npu ./run_train.sh
```

基础配方已经启用 KDA 和 DSA 的 NPU 算子。在自定义 Python 配方中，可调用 `kimi_k3_1_npu_fusion(config)` 叠加归一化、MLP、Attention Residual 和视觉融合。 [debug 配方融合验证](https://gitcode.com/Ascend/torchtitan-ascend/pull/195)

### 5.2 Pro 配方

`kimi_k3_1_pro_npu` 可在自定义 Python 配方中设置 `seq_len` 和 `parallelism`。完整 Pro 训练、长上下文和官方量化权重加载待验证。 [配方定义](../../torchtitan_ascend_recipes/models/kimi_k3_1.py)

### 5.3 选择 KDA 上下文并行后端

构建带有 `kimi_k3_1_cp_transform` 的配方，修改命令配置 `MODULE` 和 `CONFIG` 以指向该配方。函数默认采用 Ulysses KDA。

```python
from torchtitan_ascend_recipes.models.kimi_k3_1 import (
    kimi_k3_1_cp_transform,
    kimi_k3_1_reduced_npu,
)


def reduced_cp2():
    config = kimi_k3_1_reduced_npu()
    config.parallelism.context_parallel_degree = 2
    config.parallelism.context_parallel_load_balancer = None
    config = kimi_k3_1_cp_transform(config, kda_cp_backend="ulysses")
    return config
```

### 5.4 路由专家 W4A8 QAT

在 Ascend 950 上使用 CANN Toolkit 和 950 算子包 `9.2.1`，安装固定版本的 TorchAO、TorchAO-Ascend 及所需的 CANN Torch 扩展。 [Kimi K3 的 W4A8 依赖说明](kimi_k3.md#54-w4a8-量化训练)

将 §5.1 八卡启动命令的 `CONFIG` 改为 `kimi_k3_1_reduced_w4a8_npu`。该配方沿用 BF16 debug 配方的默认值，使用普通 dispatcher、EP1，每个数据并行 rank 使用 16384 个 token 槽位，运行 10 步。

使用每个 rank 2304 个 token 槽位和 EP8 时，将以下自定义配方保存为 TorchTitan 源码根目录下的 `k31_w4a8_2304.py`。

```python
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan_ascend_recipes.models.kimi_k3_1 import kimi_k3_1_reduced_w4a8_npu


def k31_w4a8_2304():
    return kimi_k3_1_reduced_w4a8_npu(
        seq_len=2304,
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=8,
            expert_parallel_degree=8,
        ),
    )
```

在同一目录启动训练。

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NGPU=8 \
    ENTRYPOINT=torchtitan_ascend.train MODULE=k31_w4a8_2304 \
    CONFIG=k31_w4a8_2304 ./run_train.sh
```

该配方只转换减层模型七个 MoE 层的 `w13/w2` 投影，保留 BF16 参数、权重键和优化器配置。若要启用可选融合，先构造 QAT 配方，再调用 `kimi_k3_1_npu_fusion(config)`。普通 NPU grouped linear 的精确类型匹配会跳过已转换的投影。

### 5.5 Debug MXFP8 实验配方

在 Atlas 950 SuperPoD 上使用 950DT 卡，并安装 CANN Toolkit 和 950 算子包 `9.2.1`。配置好 TorchTitan 和 TorchNPU 后，从 TorchTitan-Ascend 源码根目录安装 MXFP8 实验依赖。

```bash
python -m pip install -e '.[mxfp8]'
```

依赖固定到 TorchAO `0.18.0` 和 TorchAO-Ascend !181 的正式合入版本。启用 MoE MXFP8 的配方将原生 `[E,O,I]` 布局的专家权重直接交给 TorchAO-Ascend。 [TorchAO-Ascend !181](https://gitcode.com/Ascend/torchao-ascend/merge_requests/181)

使用 §5.1 的八卡启动命令，将 `CONFIG` 设为下表中的配方。三个配方默认使用 FSDP8、普通 EP8、BF16 通信和每 rank 2304 个 token 槽位。

| `CONFIG` | MXFP8 投影 |
| --- | --- |
| `kimi_k3_1_reduced_mxfp8_dense_npu` | 首层 FFN 和共享专家的 `w13/w2`，以及 DSA 的 `wo` |
| `kimi_k3_1_reduced_mxfp8_moe_npu` | 七个 MoE 层的路由专家 `w13/w2` |
| `kimi_k3_1_reduced_mxfp8_npu` | 上述 Dense 和路由专家投影 |

矩阵乘使用 E4M3 数据和 E8M0 缩放因子，每 32 个元素沿归约维分组。路由专家的权重梯度按各自的 token 区间分组。Dense-only 配方对路由专家使用 Ascend BF16 分组矩阵乘。

## 6. 精度验证

| 项目 | Atlas 950 SuperPoD | NVIDIA H100 SXM |
|---|---|---|
| 硬件与架构 | 950DT，单卡 96 GiB，aarch64 | 单卡 80 GB，x86_64 |
| Python | `3.12.16` | `3.12.3` |
| PyTorch / Torchvision | `2.15.0+cpu` / `0.29.2+cpu` | `2.15.0+cu132` / `0.29.2` |
| 运行时 / 驱动 | CANN `9.2.1` / `26.2.0.b020` | CUDA `13.2`、cuDNN `92600` / `615.71.09` |
| TorchNPU | `2.15.0+gitUnknown` | — |
| Triton | Triton‑Ascend `3.6.0`，launcher 使用 C++20 | Triton `3.9.0` |
| FLA NPU | `7e39f9668eed285fc91cde0502f46cd48686a681` | — |
| 基础镜像 | — | `pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime` |

验证使用从 Pro 配方缩小的 224,414,768 参数图文模型。用官方 Pro tokenizer 将 CC12M 图文前缀和 C4 文本准备成冻结输入，每步包含 2048 个有效 token。两端使用 DSA Top-K 128、BF16 和严格确定性（`warn_only=False`），加载同一份随机初态和冻结输入，各训练 1000 步。以 H100 loss 为分母，逐步相对差为 −0.159379% 至 +0.142395%，平均绝对相对差为 0.02472833%。[PR #178 实测记录](https://gitcode.com/Ascend/torchtitan-ascend/pull/178)

重建该对照需使用原实验的代码和表中记录的依赖。原实验构建 FLA wheel 时使用 `FLA_NPU_OPS=causal_conv1d,causal_conv1d_bwd,chunk_kda_fwd,chunk_kda_bwd`。还需取得原实验的 TorchNPU wheel、Triton‑Ascend wheel 及 C++20 launcher 补丁、实验入口和冻结输入文件。GPU 镜像实测记录保留了标签，复现时核对表中的实际版本。
