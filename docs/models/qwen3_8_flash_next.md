# Qwen3.8-Flash-Next

## 1. 模型概述

Qwen3.8-Flash-Next 是 Qwen3.8 系列的混合注意力 MoE 预览模型（HuggingFace `model_type` 为 `qwen4_exp`，属于 Qwen4 架构的早期形态），与复用 Qwen3.5 主体的 [Qwen3.8](qwen3_8.md) 不是同一套结构。模型主要特点：

- 每 4 层为 1 层 QSA（稀疏块选择 + lightning indexer）全注意力，其余为 Gated DeltaNet 线性注意力；
- 4 路残差流（gated residual / hyper-connection），每个子层通过门控写入各流；
- 路由专家 + 共享专家的 MoE，共享专家带 sigmoid 门；
- PLE（N-gram 词法 embedding）在第 2 层注入，按文档内历史哈希查表；
- 多模态 flavor 带视觉编码器，结构复用 Qwen3.5 vision encoder；
- 不含 MTP 头。

本仓实现位于 `torchtitan_ascend/models/qwen3_8_flash_next/`，基于 TorchTitan `v0.4.0` 移植上游 TorchTitan Flash-Next PR 栈（#6046–#6054 合入版本）并做底座适配。GDN 使用 [flash-linear-attention-npu](https://github.com/flashserve/flash-linear-attention-npu) 的 AscendC 算子，QSA 走 attn-gym 的 reference 路径。

当前状态：**实验性**。debug 配方已在 Ascend 950 上完成短程训练验证；正式模型、真实 HF 权重和长期收敛未验证。

### 1.1 模型规格与训练配置

| 模型规格 / flavor | 参数量 | 类型 | 上下文长度 / 输入尺寸 | MODULE | CONFIG | 默认数据 |
|---|---|---|---|---|---|---|
| `debugmodel` | 约 13.6M | MoE | 64 tokens | `torchtitan_ascend_recipes.models.qwen3_8_flash_next` | `qwen38_flash_next_debugmodel_npu` | 内置 C4 测试数据 |
| `debugmodel_mm` | 约 14.6M（含视觉编码器） | MoE | 1024 tokens | `torchtitan_ascend_recipes.models.qwen3_8_flash_next` | `qwen38_flash_next_debugmodel_mm_npu` | 内置 CC12M 测试数据 |
| `125B-A6B` | 125B（约 6B 激活，含 51B PLE 表） | MoE | 262144 tokens | 未提供配方 | 未提供 | — |

`debugmodel` 为验收用迷你模型：dim 256、8 层、8 专家 / top-2、4 Q 头 / 2 KV 头、GDN 2 键头 / 4 值头（head dim 128）、vocab 2048、PLE 位于第 2 层。`125B-A6B` 只有 flavor 定义，没有配方、没有验证，不作为支持范围。具体参数见 [CONFIG 设置](../../torchtitan_ascend_recipes/models/qwen3_8_flash_next.py)。

### 1.2 特性支持

以下为 debug 配方的 10 步短程验证结果，不代表收敛或正式支持。

| 特性 | 说明 |
|---|---|
| BF16 训练 | 单卡 debug 配方已验证 |
| 分布式并行 | FSDP2 + EP 已验证（多模态配方 2 卡 EP2）；TP/PP 未验证；CP 不支持；SP 在 v0.4.0 基线下不支持 |
| Activation Checkpoint | 未启用 |
| `torch.compile` / 图捕获 | 未启用，配方中 `local_compile_regions=[]` |
| Sample / sequence packing | 支持，文本配方使用 `ConcatThenSplitPacking` |
| Checkpoint / HF 权重 | 保存、续训、真实 HF 权重加载均未验证 |
| 确定性训练 | 支持，seed 42 + `deterministic=True` |
| 模型特有功能 | PLE 哈希查表、QSA indexer KL、gated residual 多流残差 |

## 2. 环境安装

参考[基础安装](../../INSTALL.md)完成环境搭建。本模型额外依赖：

- **attn-gym 0.0.17** 为当前基线。Flash-Next QSA 使用内置的 reference 路径分别传入 K 和 V。
- **fla-npu**：提供 GDN 的 AscendC 训练算子，构建方式见 [Qwen3.5 安装说明](qwen3_5.md#安装)；
- **torch 2.15 + 配套 torch_npu**：与基础安装一致。

将 `torchtitan-ascend` 和 `torchtitan` 的实际项目路径设为环境变量。

```bash
export ASCEND_REPO=/absolute/path/to/torchtitan-ascend
export TORCHTITAN_SRC=/absolute/path/to/torchtitan
```

## 3. 数据集准备

- 文本配方使用 TorchTitan 源码中的 `tests/assets/c4_test`；
- 多模态配方使用 `MM_DATASETS["cc12m-test"]`。

均无需另外下载数据。

## 4. Tokenizer下载

文本配方使用 TorchTitan 自带的 `tests/assets/tokenizer`。多模态配方使用 `MultiModalTokenizer` 并传入 `QWEN3_8_SPECIAL_TOKENS`，无需下载生产模型 tokenizer。

## 5. 启动训练

### 5.1 单卡训练

```bash
cd "$TORCHTITAN_SRC"
ASCEND_RT_VISIBLE_DEVICES=0 NGPU=1 ENTRYPOINT=torchtitan_ascend.train \
    MODULE=torchtitan_ascend_recipes.models.qwen3_8_flash_next \
    CONFIG=qwen38_flash_next_debugmodel_npu \
    ./run_train.sh
```

默认训练 10 步，每个 microbatch 128 tokens，Adam（PLE 表）+ AscendDistMuon（矩阵投影）+ AdamW（其余参数）。参考结果：loss 从 7.76177 降至 7.51790，grad norm 有限，进程正常退出。

### 5.2 双卡多模态训练

```bash
cd "$TORCHTITAN_SRC"
ASCEND_RT_VISIBLE_DEVICES=0,1 NGPU=2 ENTRYPOINT=torchtitan_ascend.train \
    MODULE=torchtitan_ascend_recipes.models.qwen3_8_flash_next \
    CONFIG=qwen38_flash_next_debugmodel_mm_npu \
    ./run_train.sh
```

多模态 debug 配方 `qwen38_flash_next_debugmodel_mm_npu` 默认使用 2 卡 EP2，参考 loss 7.73777 → 3.06817。

## 6. 约束

1. **SP 在 v0.4.0 基线下不支持**：该版本的 SP 会把序列沿 DP×CP×TP 三个轴切分，而 Flash-Next 的 GDN、PLE、QSA 使用文档级 varlen metadata（`cu_seqlens` 按完整序列构建）。两者不一致时，GDN 的 `causal_conv1d` 收到本地 token 数、`cu_seqlens` 却指向完整序列，报 `561002`。当前配方固定 `enable_sequence_parallel=False`，待基线升级到含上游 #6054 的版本后再评估。
2. **QSA 使用 reference 路径**。选块使用 `lightning_indexer` 的 reference 实现，稀疏注意力使用模型内的独立 K/V 参考实现。
3. **不做图捕获**：QSA metadata 是动态 shape；配方关闭 `local_compile` 与 CUDA graph。
4. **DistMuon 不支持 TP**：TP > 1 时策略直接抛 `ValueError`。
5. **PLE 表在 TP 下复制**：未做上游 #6054 的 TP 列分片，只影响显存和带宽。
6. **多模态不支持 TP/PP**：`build_model_config` 在配置期直接拒绝。
7. **125B-A6B 未提供配方**，也未验证。
8. **PLE 行分片查表**：参考上游 #6052，按固定容量做等长 all-to-all。模型配方在各 rank 使用相同的填充后 token 数计算容量。
9. **真实 HF checkpoint 未验证**：adapter 的 key 覆盖已由 schema 用例保护，但从官方权重转换加载尚未实测。

## 7. 常见问题

| 问题 / 报错 | 可能原因 | 处理方法 |
|---|---|---|
| `ModuleNotFoundError: No module named 'cutlass'` 或 `causal_conv1d requires the optional CuTeDSL backend` | 在 CPU 上构建 v0.4.0 的 GDN 时触发 attn-gym 的 CUDA 导出检查 | 在 NPU 上运行；或仅做 CPU 测试时绕过该检查 |
| 报错 `561002` | 开启 SP 后序列被按 DP×TP 切分，而 varlen metadata 仍是完整序列长度 | v0.4.0 基线不支持 SP，保持 `enable_sequence_parallel=False` |
| `ValueError: Flash-Next DistMuon does not support TP layouts yet` | 在 TP > 1 时使用 DistMuon 策略 | 自行配置 TP 时改用 AdamW |
| 多模态配 TP 或 PP 时报错 | 配置期限制 | 多模态只支持单卡或 EP |
