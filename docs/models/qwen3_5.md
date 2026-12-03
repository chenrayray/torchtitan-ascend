# Qwen3.5

## 1. 模型概述

Qwen3.5 使用门控 DeltaNet 线性注意力（GDN）与全注意力混合堆叠的解码器，配 QK-Norm、MRoPE，支持 MoE 专家层与原生视觉编码器。本仓复用 TorchTitan 的模型和训练配方，为 GDN 算子提供 Ascend 适配。

### 1.1 模型规格与训练配置

| 模型规格 / flavor | 参数量 / 激活参数量 | 类型 | 上下文长度 / 输入尺寸 | MODULE | CONFIG | 默认数据 |
|---|---|---|---|---|---|---|
| `debugmodel` | 134M | Dense | 256 | `torchtitan_ascend_recipes.models.qwen3_5` | `qwen35_debugmodel_npu` | c4_test（内置） |
| `debugmodel_moe` | 136M / 67.8M | MoE | 256 | `torchtitan_ascend_recipes.models.qwen3_5` | `qwen35_debugmodel_moe_npu` | c4_test（内置） |
| `0.8B` | 0.8B | Dense | 4096 | `torchtitan_ascend_recipes.models.qwen3_5` | `qwen35_0_8b_npu` | 本地 tokenizer 与文本数据 |

### 1.2 特性支持

| 特性 | 说明 |
|---|---|
| BF16 训练 | 支持基于 BF16 低精度数据类型进行模型训练 |
| 分布式并行 | 支持 FSDP2/HSDP、EP、TP、PP 组合训练 |
| torch.compile | 支持图编译与局部编译，局部编译配置排除 `gated_rmsnorm` 与 `offset_rmsnorm` |
| 确定性训练 | 支持确定性计算，需设置 `HCCL_DETERMINISTIC=TRUE` |

## 2. 环境安装

按[基础安装](../../INSTALL.md)准备环境，并安装适用于 Ascend 950 的 [FLA NPU wheel](../../INSTALL.md#fla-npu)。

## 3. 数据集准备

Debug 配方使用 TorchTitan 内置测试资产 `tests/assets/c4_test/data.json`，无需下载。

0.8B / 正式配方需准备本地文本数据：

```bash
cd torchtitan
hf download allenai/c4 en/c4-train.00000-of-01024.json.gz \
    --repo-type dataset --local-dir ./assets/c4
cd ..
```

## 4. Tokenizer 下载

Debug 配方使用内置测试 tokenizer（`tests/assets/tokenizer/`，含 Qwen3.5 特殊 token），无需下载。

0.8B 配方需下载 Qwen3.5 tokenizer：

```bash
cd torchtitan
python scripts/download_hf_assets.py --repo_id Qwen/Qwen3.5-0.8B \
    --assets tokenizer --local_dir ./assets/hf
cd ..
```

## 5. 启动训练

按[运行验证](../../INSTALL.md#运行验证)加载训练环境，并设置算子包路径与 torch.compile 编译后端：

```bash
FLA_NPU_OPP=$(python - <<'PY'
from importlib.util import find_spec
from pathlib import Path

print(Path(find_spec("fla_npu").origin).parent / "opp/vendors/fla_npu_transformer")
PY
)
export ASCEND_CUSTOM_OPP_PATH="$FLA_NPU_OPP${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export TORCHINDUCTOR_NPU_BACKEND=triton_experimental
export TORCHINDUCTOR_COMPILE_THREADS=1
export TORCHNPU_PRECOMPILE_THREADS=1
```

### 5.1 单卡训练

```bash
cd torchtitan
ASCEND_RT_VISIBLE_DEVICES=0 NGPU=1 ENTRYPOINT=torchtitan_ascend.train \
    MODULE=torchtitan_ascend_recipes.models.qwen3_5 CONFIG=qwen35_debugmodel_npu \
    ./run_train.sh
```

MoE 版将 `CONFIG` 换为 `qwen35_debugmodel_moe_npu`。可追加 `--output-dir ./outputs/qwen35-debug` 指定输出目录，默认不保存 checkpoint。

### 5.2 多卡训练

配方默认 `dp_shard=-1`，修改 `NGPU` 即可运行 2 / 4 / 8 卡纯 FSDP2：

```bash
cd torchtitan
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NGPU=8 \
    ENTRYPOINT=torchtitan_ascend.train \
    MODULE=torchtitan_ascend_recipes.models.qwen3_5 CONFIG=qwen35_debugmodel_npu \
    ./run_train.sh
```

多卡配置说明：

| 配置项 | 值 |
|---|---|
| 总卡数 / 节点数 | 单机8卡 |
| dp_replicate / dp_shard | 1 / -1 |
| expert_parallel（EP，MoE） | 1（专家参数随 dp_shard 分片） |
| TP / PP / CP / EP | 1 / 1 / 1 / 1 |

HSDP、EP、TP 等并行组合需构建自定义配方（保存为如 `torchtitan/my_config.py`，以 `MODULE=my_config CONFIG=<函数名>` 启动）。以 MoE 为例：

```python
from torchtitan_ascend_recipes.models.qwen3_5 import qwen35_debugmodel_moe_npu


def hsdp_4p():
    # HSDP 4 卡：dp_replicate 2 × dp_shard 2
    config = qwen35_debugmodel_moe_npu()
    config.parallelism.data_parallel_replicate_degree = 2
    config.parallelism.data_parallel_shard_degree = 2
    return config


def ep_2p():
    # EP 2 卡：EP 不计入 world 乘积，dp_shard=-1 自动让位布局
    config = qwen35_debugmodel_moe_npu()
    config.parallelism.expert_parallel_degree = 2
    config.parallelism.data_parallel_shard_degree = -1
    return config


def tp2_ep2():
    # TP 2 卡：MoE 要求 ep ≥ tp，TP 探测同设 ep 与 dp_shard=1
    config = qwen35_debugmodel_moe_npu()
    config.parallelism.tensor_parallel_degree = 2
    config.parallelism.expert_parallel_degree = 2
    config.parallelism.data_parallel_shard_degree = 1
    return config
```
