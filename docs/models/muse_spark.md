# Muse Spark

## 1. 模型概述

Muse Spark Open 是 Meta 的多模态混合专家（MoE）Transformer。输入为文本、图像、视频和音频，输出为文本。语言骨干 62 层、隐藏维度 8192，使用分组查询注意力（128 个 query 头、16 个 KV 头，带 QK-norm 与注意力输出门）；每层 256 个专家，每个 token 路由到 8 个专家。总参数约 816B，每 token 激活约 42B。图像和视频由 Perception Encoder 编码，音频由卷积编码器编码。结构与参数见 [Hugging Face 模型卡](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B)。

本仓复用上游 TorchTitan 模型与 debug 配方，该 debugmodel 为验收用迷你模型。训练入口为 `ENTRYPOINT=torchtitan_ascend.train`；Dist-MoE bf16 使用本仓配方，其余 debug 配方使用上游模块，启动命令见第 5 节。

### 1.1 模型规格与训练配置

| CONFIG | 模型 | 数据 | 默认卡数 |
|---|---|---|---|
| `muse_spark_debugmodel` | MoE | 上游 tokenizer 与 C4 测试数据 | 4 |
| `muse_spark_debugmodel_with_cp` | MoE，CP=2 | 上游 tokenizer 与 C4 测试数据 | 4 |
| `muse_spark_debugmodel_mm` | 多模态 MoE | cc12m-test 图像、合成视频与合成音频 | 8 |
| `muse_spark_debugmodel_ultradata_lora_sft` | MoE，UltraData LoRA SFT | UltraData SFT 流式数据 | 8 |
| `muse_spark_debugmodel_dist_moe_bf16` | Dist-MoE bf16 | 上游 tokenizer 与 C4 测试数据 | 4 |

### 1.2 特性支持

| 特性 | 说明 |
|---|---|
| BF16 训练 | 支持 BF16 混合精度训练 |
| FSDP2 / TP / EP / CP | 并行度由各上游配方声明；启动时按配方改 `NGPU` |
| torch.compile | Dist-MoE NPU 路径仅编译 `loss`；其它配方遵循上游 `local_compile_regions` |
| 确定性训练 | 需 `HCCL_DETERMINISTIC=TRUE` |

## 2. 环境安装

完成[基础安装](../../INSTALL.md)后，在 `torchtitan-ascend/` 根目录执行后续命令。多模态配方使用基础环境中的 `torchvision`。

## 3. 数据集准备

文本 debug 使用 `tests/assets/c4_test`，多模态 debug 使用 `tests/assets/cc12m_test` 与合成音视频。UltraData LoRA SFT 从 `openbmb/UltraData-SFT-Agent-2609` 流式读取 `General-Agent` 子集。

## 4. Tokenizer

UltraData LoRA SFT 需要将官方 Muse Spark tokenizer 放在 `assets/hf/Muse-Spark-Open-816B-A42B/`。其余 debug 配方使用 `tests/assets/tokenizer`。

## 5. 启动训练

确定性对照时额外设置：

```bash
export HCCL_DETERMINISTIC=TRUE
```

### 5.1 文本 debug（上游配方）

```bash
NGPU=4 ENTRYPOINT=torchtitan_ascend.train \
    MODULE=torchtitan_recipes.tests.models.muse_spark CONFIG=muse_spark_debugmodel \
    ./run_train.sh
```

带上下文并行时将 `CONFIG` 换为 `muse_spark_debugmodel_with_cp`（默认仍为 4 卡）。UltraData LoRA SFT 将 `CONFIG` 换为 `muse_spark_debugmodel_ultradata_lora_sft`，`NGPU=8`。

### 5.2 多模态 debug（上游配方）

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NGPU=8 ENTRYPOINT=torchtitan_ascend.train \
    MODULE=torchtitan_recipes.tests.models.muse_spark CONFIG=muse_spark_debugmodel_mm \
    ./run_train.sh
```

### 5.3 Dist-MoE bf16（Ascend 配方）

```bash
NGPU=4 ENTRYPOINT=torchtitan_ascend.train \
    MODULE=torchtitan_ascend_recipes.models.muse_spark CONFIG=muse_spark_debugmodel_dist_moe_bf16 \
    ./run_train.sh
```
