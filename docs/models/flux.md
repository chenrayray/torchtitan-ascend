# FLUX

## 1. 模型概述

FLUX.1-dev 是 面向非商业应用的开放权重模型，采用引导蒸馏（guidance-distilled）训练：图像质量与提示词遵循能力接近 FLUX.1-pro，效率高于同等参数规模的标准模型。该系列模型统一基于由多模态模块与并行扩散 Transformer 模块组成的混合架构。

### 1.1 模型规格与训练配置

| 模型规格 / flavor | 模型规模 | 类型 | 上下文 | MODULE | CONFIG | 默认数据 |
|---|---|---|---|---|---|---|
| `flux-debug` | 258M参数 |  文生图 | 512  | `torchtitan_ascend_recipes.models.flux` | `flux_debugmodel_npu` | `cc12m-test` |

### 1.2 特性与配置约束

| 特性 | 说明 |
|---|---|
| BF16 训练 | 支持基于 BF16 低精度数据类型进行模型训练 |
| 分布式并行 | 支持 FSDP2/HSDP、CP 组合训练 |
| 确定性训练 | 支持确定性计算，需设置 HCCL_DETERMINISTIC=TRUE |

## 2. 环境安装

完成[基础安装](../../INSTALL.md)，按[运行验证](../../INSTALL.md#运行验证)加载训练环境，并确认 `TORCHTITAN_SRC` 指向 TorchTitan 源码根目录。

## 3. 数据集准备

使用 TorchTitan 源码内置的 `tests/assets/cc12m_test`（数据集定义 `cc12m-test`），无需另外下载；需要训练集外数据时换成 `cc12m-wds`（`pixparse/cc12m-wds`）。

## 4. Tokenizer 与权重准备

上游 `flux_debugmodel()` 的默认取值：

| 项目 | 默认值 |
|---|---|
| tokenizer | `t5_tokenizer_path="google/t5-v1_1-xxl"`、`clip_tokenizer_path="openai/clip-vit-large-patch14"`，`max_t5_encoding_len=256` |
| `hf_assets_path` | `tests/assets/tokenizer` |
| 自编码器 | `autoencoder_path="assets/hf/FLUX.1-dev/ae.safetensors"`（相对 `$TORCHTITAN_SRC`） |
| `encoder.t5_encoder` / `clip_encoder` | 空串（沿用上游默认，未指定本地目录） |

`random_init=False` 时编码器加载真实权重，因此需要提前准备 FLUX.1-dev 的 `ae.safetensors`、T5-v1_1-xxl 与 CLIP-L 权重（本地目录或可访问的 HF 源）。这三份权重按真实权重加载，不做随机初始化。

## 5. 启动训练

配方默认跑 10 步、随机初始化之外的项与上游一致。以下命令从 `$TORCHTITAN_SRC` 执行。

### 5.1 单卡

```bash
cd "$TORCHTITAN_SRC"
ASCEND_RT_VISIBLE_DEVICES=0 NGPU=1 ENTRYPOINT=torchtitan_ascend.train \
    MODULE=torchtitan_ascend_recipes.models.flux CONFIG=flux_debugmodel_npu \
    ./run_train.sh
```

### 5.2 单机 8 卡

```bash
cd "$TORCHTITAN_SRC"
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NGPU=8 ENTRYPOINT=torchtitan_ascend.train \
    MODULE=torchtitan_ascend_recipes.models.flux CONFIG=flux_debugmodel_npu \
    ./run_train.sh
```
