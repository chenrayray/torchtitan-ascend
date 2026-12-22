# Kimi K3.1

## 1. 模型概述

Kimi K3.1 使用 Kimi Delta Attention（KDA）和 DeepSeek Sparse Attention（DSA）混合解码器，并沿用 Kimi K3 的 LatentMoE、Attention Residuals 和视觉编码器，支持图文自回归训练。

### 1.1 模型规格与训练配置

| 模型规格 / flavor | 参数量 / 激活参数量 | 类型 | 上下文长度 / 输入尺寸 | MODULE | CONFIG | 默认数据 |
|---|---|---|---|---|---|---|
| `kimi-k3.1-23B` 基线 | 约 22.75B / 10.03B | MoE，8 层、64 个路由专家、top-16 | 默认 16384 tokens，每张图像最多 256 个 patch token | `torchtitan_ascend_recipes.models.kimi_k3_1` | `kimi_k3_1_23B_npu` | 内置 CC-12m 图文测试数据 |
| `kimi-k3.1-23B` W4A8 | 同 23B 基线 | 路由专家 `w13/w2` 使用 W4A8 QAT | 同上 | `torchtitan_ascend_recipes.models.kimi_k3_1` | `kimi_k3_1_23B_w4a8_npu` | 同上 |
| `kimi-k3.1-23B` MXFP8 Dense | 同 23B 基线 | 普通 FFN、共享专家及 DSA 输出投影使用 MXFP8 | 默认 2304 tokens，每张图像最多 256 个 patch token | `torchtitan_ascend_recipes.models.kimi_k3_1` | `kimi_k3_1_23B_mxfp8_dense_npu` | 同上 |
| `kimi-k3.1-23B` MXFP8 MoE | 同 23B 基线 | 路由专家 `w13/w2` 使用 MXFP8 | 同上 | `torchtitan_ascend_recipes.models.kimi_k3_1` | `kimi_k3_1_23B_mxfp8_moe_npu` | 同上 |
| `kimi-k3.1-23B` MXFP8 Dense + MoE | 同 23B 基线 | 上述 Dense 和路由专家投影使用 MXFP8 | 同上 | `torchtitan_ascend_recipes.models.kimi_k3_1` | `kimi_k3_1_23B_mxfp8_npu` | 同上 |
| `kimi-k3.1-pro` 全量模型 | 约 2.780T / 104.37B | MoE，93 层、896 个路由专家、top-16 | 默认 2048 tokens，每张图像最多 256 个 patch token | `torchtitan_ascend_recipes.models.kimi_k3_1` | `kimi_k3_1_pro_npu` | 外置 CC-12M 图文训练数据 |

23B 配方为本仓自定义规模模型，Pro 配方则对齐 Kimi K3.1 Pro 的全量模型尺寸（见 [Kimi K3.1 Pro 配置](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/config.json)）。

### 1.2 特性支持

| 特性 | 说明 |
|---|---|
| BF16 训练 | 支持基于 BF16 精度数据类型的模型训练 |
| FSDP2 / HSDP | 支持完全分片数据并行与混合分片数据并行训练 |
| DDP | 支持多卡分布式数据并行训练 |
| Tensor Parallel（TP） | 支持张量并行训练使用，优化器支持 AdamW 实现 |
| Pipeline Parallel（PP） | 支持多卡流水线并行训练 |
| Context Parallel（CP） | 支持多卡上下文并行训练 <br> DSA 使用 All-to-All-V 交换 KV 前缀 <br> KDA 支持 Ulysses 和 KCP 实现 |
| Expert Parallel（EP，MoE） | 支持多卡混合专家并行训练 |
| `torch.compile` | 支持图编译与局部编译，局部编译配置排除 `gated_rmsnorm` |

## 2. 环境安装

按[基础安装](../../INSTALL.md)准备 Atlas 950 SuperPoD 环境，在 `torchtitan-ascend/` 根目录执行后续命令。

### 安装 DSA 训练算子

构建 Sparse Flash Attention Grad（SFAG）和 SparseLightningIndexerGradKLLoss 融合算子，支持 Kimi K3.1 所需的尺寸配置。

```bash
git clone --branch v9.3.0-beta2 https://gitcode.com/cann/ops-transformer.git ../ops-transformer
git -C ../ops-transformer apply < fixes/ops-transformer/sfag-query-heads.patch
git -C ../ops-transformer fetch --depth=1 origin 3394700121e069f9974d82a0f9285507c3076770
git -C ../ops-transformer restore --source=FETCH_HEAD --worktree -- attention/sparse_lightning_indexer_grad_kl_loss/op_kernel/arch35
(cd ../ops-transformer && bash build.sh --pkg --soc=ascend950 --vendor_name=kimik31_dsa \
    --ops=sparse_flash_attention_grad,sparse_lightning_indexer_grad_kl_loss -j64)
```

在每个训练节点的 CANN 环境中安装生成的算子包。

```bash
bash ../ops-transformer/build_out/cann-ops-transformer-kimik31_dsa_linux-aarch64.run
```

### 安装 TileKernels（可选）

使用 RMSNorm 和视觉 RoPE 融合算子时，按[可选依赖](../../INSTALL.md#可选依赖)安装 TileKernels 和 TileLang。

## 3. 数据集准备

23B 系列配方使用 `tests/assets/cc12m_test`，默认启用样本 packing。Pro 配方使用 `cc12m` 流式数据，数据源为 `pixparse/cc12m-wds`。

## 4. Tokenizer 准备

上述配方默认使用 Kimi K3 多模态 tokenizer 和 `tests/assets/tokenizer`。Pro 配方可通过 `hf_assets_path` 指定兼容的 tokenizer 资产目录。官方 Pro 的 `tiktoken.model` 需要转换成当前加载器支持的格式后才能使用。

## 5. 启动训练

加载第 2 节安装的 DSA 训练算子并设置编译环境。`fla-npu` 在 Python 启动时自动注册 `fla_npu_transformer` 算子路径。

```bash
KIMI_DSA_OPP="$ASCEND_HOME_PATH/opp/vendors/kimik31_dsa_transformer"
export ASCEND_CUSTOM_OPP_PATH="$KIMI_DSA_OPP${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$KIMI_DSA_OPP/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCHINDUCTOR_NPU_BACKEND=triton_experimental
export TORCHINDUCTOR_COMPILE_THREADS=1
export TORCHNPU_PRECOMPILE_THREADS=1
```

### 5.1 单卡训练

单卡示例使用 17 层、32 个路由专家的多模态 `debugmodel`（[模型规格](../../torchtitan_ascend/models/kimi_k3_1/flavors.py)）和全量激活重计算。将以下配方保存为 `k31_single.py`。

```python
from torchtitan.components.data.multimodal.mm_datasets import MMSamplePackingConfig
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan_recipes.tests.models.kimi_k3 import _dist_muon_optimizer, kimi_k3_debugmodel
from torchtitan_ascend.models.kimi_k3_1 import build_model_config
from torchtitan_ascend_recipes.models.kimi_k3_1 import apply_npu_adapter


def train_config():
    config = kimi_k3_debugmodel(seq_len=2048)
    config.model = build_model_config(
        "debugmodel", parallelism=config.parallelism, seq_len=2048, multimodal=True
    )
    config.optim.optimizer = _dist_muon_optimizer(
        config.model, parallelism=config.parallelism, muon_lr=1e-5, adamw_lr=1e-5
    )
    config.dataloader.dataset = MMSamplePackingConfig(
        dataset=config.dataloader.dataset, num_packing_bins=1
    )
    config.activation_remat = FullActivationRematConfig()
    apply_npu_adapter(config)
    return config
```

```bash
ASCEND_RT_VISIBLE_DEVICES=0 NGPU=1 ENTRYPOINT=torchtitan_ascend.train \
    MODULE=k31_single CONFIG=train_config ./run_train.sh
```

该示例默认运行 10 步，可追加 `--output-dir ./outputs/kimi-k3-1-debug` 指定输出目录，默认不保存 checkpoint。

### 5.2 多卡训练

以 **23B 模型、单机 8 卡纯 FSDP 配置**为例。将以下配方保存为 `k31_fsdp8.py`。

```python
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan_ascend_recipes.models.kimi_k3_1 import kimi_k3_1_23B_npu


def train_config():
    return kimi_k3_1_23B_npu(
        seq_len=2304,
        parallelism=ParallelismConfig(
            data_parallel_replicate_degree=1, data_parallel_shard_degree=8
        ),
    )
```

运行 8 卡训练。

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NGPU=8 \
    ENTRYPOINT=torchtitan_ascend.train MODULE=k31_fsdp8 CONFIG=train_config \
    ./run_train.sh
```

### 5.3 可选训练特性

| 支持特性 | 启用方式 | 备注 |
|---|---|---|
| Context Parallel（CP） | 在配方中调用 `apply_cp_transform` | 要求连续序列分片，关闭 CP 负载均衡；KDA 的 Ulysses 实现要求注意力头数能被 TP × CP 整除 |
| NPU 融合算子 | 构建新配方以调用 `apply_npu_fusion` | 需要 Atlas 950 SuperPoD，RMSNorm 和视觉 RoPE 依赖 TileKernels，SiTU-GLU 依赖 `cann_ops_nn` |
| 融合 MoE 算子 | 在 Python 配方中向 `config.override.imports` 追加所选后端 | 要求 Atlas 950 SuperPoD 且 EP 并行数 > 1 |
| MC2 激活保存 | 选择 MC2 后调用 `apply_mc2_save_activations` | 通过保存部分区域的计算激活值以获取更优性能 |
| W4A8 QAT | 使用 `kimi_k3_1_23B_w4a8_npu` | 要求 Atlas 950 SuperPoD，默认 EP1 |
| MXFP8 | 选择第 1.1 节中的 Dense、MoE 或组合配方 | 要求 Atlas 950 SuperPoD，默认 FSDP8 + EP8 |
| HyperParallel 优化器 Swap | 在配方中调用 `apply_hyper_parallel_optimizers` | 默认关闭；启用后使用 HyperParallel 优化器并换出优化器状态 |

#### 5.3.1 上下文并行（Context Parallel）

构建带有 `apply_cp_transform` 的配方，修改命令配置 `MODULE` 和 `CONFIG` 以指向该配方。函数默认采用 Ulysses KDA。

```python
from torchtitan_ascend_recipes.models.kimi_k3_1 import (
    apply_cp_transform,
    kimi_k3_1_23B_npu,
)


def k31_23b_cp2():
    config = kimi_k3_1_23B_npu()
    config.parallelism.context_parallel_degree = 2
    config.parallelism.context_parallel_load_balancer = None
    return apply_cp_transform(config, kda_cp_backend="ulysses")
```

KDA 的 `kda_cp_backend` 可选 `ulysses`、`kcp`（状态 AllGather）或 `kcp_p2p`（FSDPTurbo P2P 状态扫描）。按[可选依赖](../../INSTALL.md#可选依赖)安装 FSDPTurbo 后，设置 `kda_cp_backend="kcp_p2p"` 启用 P2P。DSA 继续使用本节的 CP 实现。

#### 5.3.2 NPU 融合算子

构建带有 `apply_npu_fusion` 的配方，修改命令配置 `MODULE` 和 `CONFIG` 以指向该配方。

```python
from torchtitan_ascend_recipes.models.kimi_k3_1 import apply_npu_fusion, kimi_k3_1_23B_npu


def k31_23b_fusion():
    config = kimi_k3_1_23B_npu()
    apply_npu_fusion(config)
    return config
```

KDA 默认对 Q、K、V 分别执行短卷积。在自定义配方中调用 `apply_npu_adapter(config, concat_qkv=True)` 可将三路拼接后执行一次卷积。

#### 5.3.3 融合 MoE 算子

构建带有 `EP并行` 的配方，修改命令配置 `MODULE` 和 `CONFIG` 以指向该配方。

```python
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan_ascend_recipes.models.kimi_k3_1 import kimi_k3_1_23B_npu


def k31_23b_ep8():
    config = kimi_k3_1_23B_npu(
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=8,
            expert_parallel_degree=8,
        ),
    )
    # <MoE 后端代码>
    return config
```

需要在上述示例代码中 `MoE 后端代码` 区域通过 override 机制选择不同的 MoE 后端实现。MC2、All-to-all dispatcher、DeepEP-Ascend 和 MegaMoE 的设置见 [Kimi K3 §5.3.4 融合 MoE 算子](kimi_k3.md#534-融合-moe-算子)。

#### 5.3.4 W4A8 量化感知训练

`kimi_k3_1_23B_w4a8_npu` 在 23B 模型的七个 MoE 层上量化路由专家的 `w13/w2` 投影。依赖版本及安装步骤见 [Kimi K3 §5.3.5 W4A8 量化感知训练](kimi_k3.md#535-w4a8-量化感知训练)。如需自定义量化层或投影，可将 [K3 示例](kimi_k3.md#自定义选择范围)中的基础配方替换为 `kimi_k3_1_23B_npu()`。

八卡示例使用 FSDP8、EP1，每个数据并行 rank 处理 2304 个 token。将以下配方保存为 `k31_w4a8_short.py`。

```python
from torchtitan_ascend_recipes.models.kimi_k3_1 import kimi_k3_1_23B_w4a8_npu


def train_config():
    return kimi_k3_1_23B_w4a8_npu(seq_len=2304)
```

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NGPU=8 \
    ENTRYPOINT=torchtitan_ascend.train MODULE=k31_w4a8_short \
    CONFIG=train_config ./run_train.sh
```

#### 5.3.5 MXFP8 低精度训练

完成[第 2 节环境安装](#2-环境安装)后，在同一 Python 环境中安装 MXFP8 实验依赖。

```bash
uv pip install -c constraints.txt --override overrides.txt -e '.[quant]'
```

投影选择、组合规则和测试命令见[低精度训练](../features/quantization.md)。启用 MoE MXFP8 的配方保留专家权重的原生 `[E,O,I]` 布局。

使用[第 5.3.4 节的八卡启动命令](#534-w4a8-量化感知训练)，将 `MODULE` 设为 `torchtitan_ascend_recipes.models.kimi_k3_1`，将 `CONFIG` 设为下表中的配方。三个配方默认使用 FSDP8、普通 EP8、BF16 通信和每 rank 2304 个 token 槽位。

| `CONFIG` | MXFP8 投影 |
| --- | --- |
| `kimi_k3_1_23B_mxfp8_dense_npu` | 首层 FFN 和共享专家的 `w13/w2`，以及 DSA 的 `wo` |
| `kimi_k3_1_23B_mxfp8_moe_npu` | 七个 MoE 层的路由专家 `w13/w2` |
| `kimi_k3_1_23B_mxfp8_npu` | 上述 Dense 和路由专家投影 |

自定义配方可调用 `apply_mxfp8(config, dense=True, moe=False)` 选择 Dense 投影，或设置 `moe=True` 转换路由专家。该函数按实际层结构选择投影，并返回转换后的配置。

#### 5.3.6 HyperParallel 优化器 Swap

构建带有 `apply_hyper_parallel_optimizers` 的配方，修改命令配置 `MODULE` 和 `CONFIG` 以指向该配方。

```python
from torchtitan_ascend_recipes.models.kimi_k3_1 import (
    apply_hyper_parallel_optimizers,
    kimi_k3_1_23B_npu,
)


def k31_23b_optimizer_swap():
    config = kimi_k3_1_23B_npu()
    apply_hyper_parallel_optimizers(config)
    return config
```

#### 5.3.7 HyperParallel FSDP2

自定义配方使用 `HyperParallelismConfig(fsdp_backend="hyper_parallel")` 选择 HyperParallel FSDP2。
安装依赖后，可用 `kimi_k3_1_pro_1node_hyper_npu` 启动单机 8 卡训练。 [HyperParallel 安装步骤](../../fixes/README.md#hyperparallel-fsdp2)

启用 CP 时，沿用 [Context Parallel 配方](#531-上下文并行context-parallel) 的 `apply_cp_transform`。
解码器的稠密参数在 `dp_shard × cp` 轴上分片，视觉编码器沿 `dp_shard` 分片，路由专家使用专家数据并行 mesh。
如需在 CP2 下给每个 CP rank 分配 4096 个 token，将 `num_tokens_per_microbatch_per_dp_rank` 设为 8192。

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NGPU=8 TASK_QUEUE_ENABLE=2 \
    ENTRYPOINT=torchtitan_ascend.train MODULE=torchtitan_ascend_recipes.models.kimi_k3_1 \
    CONFIG=kimi_k3_1_pro_1node_hyper_npu ./run_train.sh
```
