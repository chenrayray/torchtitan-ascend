# Muse_Glimmer

## 1. 模型概述

Muse Glimmer 是一款参数量约 296 亿的稠密型多模态因果大语言模型，配备独立感知编码器。该模型由 Muse Spark 蒸馏而来，专为消费级硬件上的自主智能体任务打造。它支持图文交错输入、文本输出，可离线本地运行，无需依赖云端服务与网络。

### 1.1 模型规格与训练配置

| 模型规格 / flavor | 类型                                        | 上下文长度 / 输入尺寸 | MODULE | CONFIG                           | 默认数据 |
|---|---------------------------------------------|-----------------------|---|----------------------------------|---|
| `debugmodel` | 稠密文本                                    | 2048                  | `torchtitan_recipes.tests.models.muse_glimmer` | `muse_glimmer_debugmodel`        | 内置 C4 测试数据 |
| `debugmodel_mm` | 稠密多模态                                  | 图像 + 2048           | `torchtitan_ascend_recipes.tests.models.muse_glimmer` | `muse_glimmer_debugmodel_mm_npu` | 内置 cc12m-test 本地 tar |
| `30B` | 稠密文本 | 16384                 | `torchtitan_recipes.tests.models.muse_glimmer` | `muse_glimmer_30b`               | C4 数据集 |
| `30B_mm` | 稠密多模态   | 图像/视频 + 16384     | `torchtitan_ascend_recipes.tests.models.muse_glimmer` | `muse_glimmer_30b_mm_npu`        | cc12m webdataset |

### 1.2 特性支持

| 特性 | 说明 |
|---|---|
| BF16 训练 | 默认 BF16 混合精度参数与 FP32 reduce；可选 BF16 优化器状态（AdamW `moment_dtype="bfloat16"`） |
| FSDP2 | 默认 `dp_shard=-1`，按 world size 解析，多卡直接运行；支持 deferred gradient reduction（`fsdp_defer_gradient_reduction`，PP 场景配合 `reshard_after_forward="never"`） |
| Tensor Parallel（TP） | 通过配方 `tensor_parallel_degree` 设置；集成配置覆盖 FSDP2+TP2 及 TP2+CP2+PP2+SP 组合 |
| Pipeline Parallel（PP） | 支持 1F1B / Interleaved1F1B / LoopedBFS 调度；支持 `pipeline_parallel_max_outstanding_sends` 发送预算与 `real_pp_fake_spmd` 通信后端 |
| Context Parallel（CP） | AllGather-KV CP8（HeadTail 负载均衡）与 Ulysses CP2 走 FlexAttention，仅 Ascend950（A5）可用；varlen Ulysses CP2 走 varlen 后端，无 Ascend950 限制。模型只有 2 个 KV head，Ulysses CP 上限为 2，且不支持 token 重排 |
| 多模态训练 | `debugmodel_mm` / `30B_mm` 端到端训练视觉编码器、adapter 与解码器；图像 placeholder 位置标签为 `IGNORE_INDEX`，使用标准交叉熵损失 |
| Graph Trainer | 上游 graph_trainer 实验（aot_fx_trace 编译训练）的 FSDP 与 FSDP+TP 配置，训练入口与普通训练一致 |
| 确定性训练 | PP 发送预算配置使用 seed=42 + deterministic；多卡确定性需配合 `HCCL_DETERMINISTIC=TRUE` |

## 2. 环境安装

参考[基础安装](../../INSTALL.md)完成环境搭建。PP 配置启用激活重计算依赖 `torch_npu` 的空指针占位 storage 支持，由基础安装中的 `storage.patch` 提供。

将 `torchtitan-ascend` 和 `torchtitan` 的实际项目路径设为环境变量。

```bash
export ASCEND_REPO=/absolute/path/to/torchtitan-ascend
export TORCHTITAN_SRC=/absolute/path/to/torchtitan
```

多模态配置（`debugmodel_mm` / `30B_mm`）额外依赖 `torchvision`，文本配置无需安装。

## 3. 数据集准备

文本 debug 配置使用 TorchTitan 源码中的 `tests/assets/c4_test`，多模态 debug 配置使用内置的 `tests/assets/cc12m_test` 本地 tar fixture，均无需另外下载数据。

`30B` / `30B_mm` 配置分别使用上游 `DATASETS["c4"]`（`allenai/c4` 流式数据集）与 `MM_DATASETS["cc12m"]`（`pixparse/cc12m-wds` webdataset），需提前准备对应数据集，或将数据源配置替换为本地数据路径。

## 4. Tokenizer 下载

debug flavor 使用 TorchTitan 自带的 `tests/assets/tokenizer`（已包含多模态特殊 token），无需下载生产模型 tokenizer。`30B` flavor 需准备 Muse-Glimmer-30B tokenizer 资产（HF 格式目录），并在配方 `hf_assets_path` 中指定本地路径（如 `./assets/hf/Muse-Glimmer-30B`）。

## 5. 启动训练

### 5.1 单卡训练

```bash
cd "$TORCHTITAN_SRC"
ASCEND_RT_VISIBLE_DEVICES=0 NGPU=1 ENTRYPOINT=torchtitan_ascend.train \
    MODULE=torchtitan_recipes.tests.models.muse_glimmer CONFIG=muse_glimmer_debugmodel \
    ./run_train.sh
```

默认训练 10 步，模型随机初始化，不保存检查点。

### 5.2 多卡训练

以**单机 8 卡纯 FSDP2 配置**为示例。

构建带有以下并行配置的配方，修改命令配置 `MODULE` 和 `CONFIG` 以指向该配方。

```python
from torchtitan_recipes.tests.models.muse_glimmer import muse_glimmer_debugmodel


def train_config():
    config = muse_glimmer_debugmodel()
    config.parallelism.data_parallel_replicate_degree = 1
    config.parallelism.data_parallel_shard_degree = 8
    config.parallelism.tensor_parallel_degree = 1
    return config
```

运行 8 卡训练。

```bash
cd "$TORCHTITAN_SRC"
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NGPU=8 \
    ENTRYPOINT=torchtitan_ascend.train \
    MODULE=muse_glimmer_fsdp2_config CONFIG=train_config \
    ./run_train.sh
```

| 配置项 | 值 |
|---|---|
| 总卡数 / 节点数 | 8 / 1 |
| dp_replicate / dp_shard（FSDP2） | 1 / 8，显式设置 |
| TP / PP / CP | 1 / 1 / 1（稠密模型无 EP） |
| 单卡 micro-batch / gradient accumulation | 8 × max_context_length（2048）tokens / 1 |
| 全局 tokens per step | 8 × 16,384 = 131,072 tokens |
| 其他必要环境变量 | `ASCEND_RT_VISIBLE_DEVICES` 中的设备数应与 `NGPU` 一致；多卡通信可设置 `HCCL_NPU_SOCKET_PORT_RANGE=auto` |


### 5.3 上下文并行

CP 配方在 `cp>1` 时自动应用 `ContextParallelTransform` 切换注意力实现，提供三种路径：

- `muse_glimmer_30b_allgather_cp8_npu`：AllGather-KV Flex CP，CP=8，使用 HeadTail 负载均衡。
- `muse_glimmer_30b_ulysses_cp2_npu`：Ulysses Flex CP，CP=2，不支持 token 重排，无负载均衡。
- `muse_glimmer_30b_ulysses_varlen_cp2`：varlen 后端 Ulysses CP2，不依赖 FlexAttention。

以 AllGather-KV CP8 为示例运行。

```bash
cd "$TORCHTITAN_SRC"
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NGPU=8 ENTRYPOINT=torchtitan_ascend.train \
    MODULE=torchtitan_ascend_recipes.models.muse_glimmer CONFIG=muse_glimmer_30b_allgather_cp8_npu \
    ./run_train.sh
```

文本 debug 的 FSDP2+TP2+CP2 组合见 `muse_glimmer_debugmodel_fsdp2_tp2_cp2`。

### 5.4 流水线并行

PP 验证覆盖 deferred gradient reduction 与发送预算两类配置。`real_pp_fake_spmd` 通信后端下每个 PP rank 运行一个物理进程，PP 组使用真实通信，DP/TP/CP 维度保持 fake，`NGPU` 表示完整逻辑世界大小。

发送预算配置限制每个 rank 的未完成 pipeline send 数量（`pipeline_parallel_max_outstanding_sends=2`），覆盖 LoopedBFS 与 Interleaved1F1B 两种调度，并使用 seed=42 + deterministic。

```bash
cd "$TORCHTITAN_SRC"
LOG_RANK=1 ASCEND_RT_VISIBLE_DEVICES=0,1 NGPU=2 ENTRYPOINT=torchtitan_ascend.train \
    MODULE=tests.integration_tests.features CONFIG=muse_glimmer_debugmodel_pp2_looped_bfs_send_budget \
    ./run_train.sh
```

将 `CONFIG` 替换为 `muse_glimmer_debugmodel_pp2_interleaved_1f1b_send_budget` 运行 Interleaved1F1B 调度。FSDP2 与 PP 组合的 deferred gradient reduction 配置为 `muse_glimmer_debugmodel_fsdp2_pp2_deferred_gradient_reduction`（FSDP2+PP2，Interleaved1F1B，`reshard_after_forward="never"`）。

### 5.5 多模态训练

多模态前向构建 FlexAttention kernel，所有多模态配置要求 Ascend950（A5）。

- `muse_glimmer_debugmodel_mm_npu`：多模态 debug 基线，端到端训练缩减 NaViT 视觉编码器、adapter 与解码器，使用内置 cc12m-test 数据。
- `muse_glimmer_debugmodel_mm_fsdp2_tp2`：FSDP2+TP2+SP 组合，数据划分包含 rank 间图像有无差异。
- `muse_glimmer_debugmodel_mm_tp2_cp2_pp2`：TP2+CP2（AllGather-KV）+PP2（1F1B）+SP 组合。
- `muse_glimmer_30b_mm_npu`：30B 多模态，使用发布版图像预处理（patch-grid 缩放）与 cc12m webdataset。

```bash
cd "$TORCHTITAN_SRC"
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NGPU=8 ENTRYPOINT=torchtitan_ascend.train \
    MODULE=torchtitan_ascend_recipes.models.muse_glimmer CONFIG=muse_glimmer_debugmodel_mm_npu \
    ./run_train.sh
```

### 5.6 Graph Trainer 训练

Graph Trainer 配置使用上游 graph_trainer 实验（aot_fx_trace 编译训练），训练入口与普通训练一致。`graph_trainer_muse_glimmer_debugmodel` 为 debug 配置，`muse_glimmer_fsdp` 与 `muse_glimmer_fsdp_tp` 分别覆盖 FSDP（dp_shard=8）与 FSDP+TP（dp_shard=4 × TP2）拓扑。

```bash
cd "$TORCHTITAN_SRC"
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NGPU=8 ENTRYPOINT=torchtitan_ascend.train \
    MODULE=torchtitan_recipes.tests.graph_trainer.muse_glimmer CONFIG=graph_trainer_muse_glimmer_debugmodel \
    ./run_train.sh
```

## 支持范围

FlexAttention 相关路径（全部多模态配置、`muse_glimmer_debugmodel_fsdp8`、`muse_glimmer_debugmodel_fsdp2_tp2_cp2`、Flex CP 配方）要求 Ascend950（A5）；默认 varlen 文本路径可在非 Ascend950 硬件（如 910B/A2）上运行。

配方函数只接受 `seq_len` 与 `attn_backend` 参数，数据源固定；自定义数据、其他并行组合、学习率计划和检查点需在单独的配方模块中配置。实际多卡运行需对应数量的 NPU。本文档只描述配置用法与运行条件，不单独声明上述并行组合的验收结论。
