# DeepSeek V4.1

## 安装

完成[基础安装](../../INSTALL.md)。当前适配基于 TorchTitan `v0.4.0`（`45e33cd413b64cb37a7840cfd3c9765d3c639ae1`），无需额外安装模型专用算子包。

选择 Hyper 配方时，按 [HyperParallel FSDP2 安装步骤](../../fixes/README.md#hyperparallel-fsdp2) 准备固定版本和补丁。

## 训练配置

配置模块：`torchtitan_ascend_recipes.models.deepseek_v4_1`。

| CONFIG | 模型 | 数据 |
|---|---|---|
| `deepseek_v4_1_debugmodel_npu` | 40 层 debug | 上游自带 tokenizer 和 C4 测试数据 |
| `deepseek_v4_1_debugmodel_hyper_npu` | 40 层 debug，HyperParallel FSDP2 | 同上 |

默认使用 BF16 混合精度和 eager 执行，并启用 Ascend RoPE、RMSNorm、SwiGLU override，以及 mHC pre/post mixing 的 AscendC 融合算子 override。最大上下文长度为 512，每个 DP rank 每个 microbatch 128 tokens，共 10 步。模型随机初始化，不保存检查点。

两份配方共用上游 loss 和训练入口。`deepseek_v4_1_debugmodel_npu` 使用 DistMuon（ns_steps=10）与 AdamW 分工：Muon 接管 attention、compressor、indexer 的 2D 权重与 MoE 参数，其余参数交给 AdamW；per-step Newton-Schulz 系数与 DSv4 update RMS 0.18 由本仓的 override 与 patch 提供；head 布局在本配方中用上游 `BlockShard` 声明。`deepseek_v4_1_debugmodel_hyper_npu` 使用纯 AdamW，DistMuon 与 HyperParallel FSDP 的组合尚未验证。

DeepSeek V4.1 的 Hyper 配方当前验证 TP=EP=1。CSA2 稀疏注意力复用上游 `_gather_attn` 和 `SparseIndexerLoss`，归一化分母由训练引擎通过 `aux_loss_denominators` 传入。

## 数据准备

Debug 配方使用上游自带 tokenizer 和 C4 测试数据，无需下载。

## 启动

按[运行验证](../../INSTALL.md#运行验证)加载训练环境，从包含 `torchtitan` 的工作目录执行：

```bash
cd torchtitan
ASCEND_RT_VISIBLE_DEVICES=0 NGPU=1 ENTRYPOINT=torchtitan_ascend.train \
    MODULE=torchtitan_ascend_recipes.models.deepseek_v4_1 \
    CONFIG=deepseek_v4_1_debugmodel_npu \
    ./run_train.sh
```

使用 HyperParallel FSDP2 时设置 `CONFIG=deepseek_v4_1_debugmodel_hyper_npu`。

## 自定义数据

debug 配方只接受 `tp` 和 `ep` 参数，数据源固定为 C4 测试数据。自定义数据和其他训练参数需在单独的配方模块中配置。

默认 TP=1、EP=1，使用 FSDP2。DistMuon 配方要求 TP=1；`tp>1` 会在配置构造时直接拒绝，因为 Muon 需要完整梯度矩阵。EP 仍可设置。

## 支持范围

配方支持 packed 文本训练，不提供 Engram、图像或视频输入，不支持上下文并行（CP）和流水线并行（PP）。完整训练需自行配置数据、训练步数、学习率计划和检查点。
