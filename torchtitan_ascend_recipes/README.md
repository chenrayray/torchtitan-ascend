# Ascend 训练配方

本包组合 TorchTitan 模型、数据、优化器、并行配置与 Ascend 实现，提供返回完整训练配置的 Python 函数。模型实现和设备适配仍由 `torchtitan` 与 `torchtitan_ascend` 提供。

## 目录职责

- `models/<model>.py`：模型训练配方与共享配置，包括面向用户的最小运行和配置派生入口。
- `graph_trainer/<model>.py`：对齐上游 `torchtitan_recipes/graph_trainer/` 的 GraphTrainer 训练配方与对照入口。
- `experiments/sft/`：按数据集组织微调配方。[Qwen4 文本 SFT](../docs/models/qwen4_sft.md) 的通用 JSONL 配方使用 `MODULE=torchtitan_ascend_recipes.experiments.sft.qwen4`，SemEval 配方使用 `MODULE=torchtitan_ascend_recipes.experiments.sft.semeval`。沿用原有 `CONFIG` 函数名。
- `tests/models/`：按实际需要添加的可复用测试专用配置；单个集成测试专用配置仍随测试定义维护。
- `__init__.py`：包声明，不聚合导入各模型配方。

目录按用途划分，不按模型大小、运行步数或验证状态划分。模型文档、配方源码与用途统一见[模型与配方索引](../docs/models/README.md)，支持范围及验证记录见各模型文档。

MXFP8、HIF8 和 W4A8 的接入示例及与 LoRA、Async TP 的组合规则见[低精度训练](../docs/features/quantization.md)。

`models.vocab_parallel.apply_vocab_parallel` 支持从已有配方派生 Host 或 Device VP 配置，选表规则和旧接口迁移见[词表并行](../docs/features/vocab_parallel.md)。

`models.op_replay.apply_op_replay` 从已有配方选择重计算目标及回放算子，见 [Op Replay 与 SwapCore](../docs/features/op_replay.md)。

## 启动

完成[基础安装](../INSTALL.md)后，在 `torchtitan-ascend/` 根目录运行示例。

```bash
ASCEND_RT_VISIBLE_DEVICES=0 NGPU=1 ENTRYPOINT=torchtitan_ascend.train \
    MODULE=torchtitan_ascend_recipes.models.qwen3 CONFIG=qwen3_debugmodel_npu \
    ./run_train.sh
```

`MODULE` 指定可导入的配方模块，`CONFIG` 指定返回训练配置的函数。自定义配方仍可放在任意可导入模块中，通过这两个参数选择。资产路径和工作目录要求见对应模型文档。

## 模块路径迁移

Qwen4 原生预训练使用 `MODULE=torchtitan_ascend_recipes.models.qwen4`，详见[预训练配方](../docs/models/qwen4.md)。文本微调使用独立的 [SFT 配方](../docs/models/qwen4_sft.md)。两类任务的 `CONFIG` 名称不变。

原 `torchtitan_ascend.recipes.<model>` 已迁至 `torchtitan_ascend_recipes.models.<model>`，适用于 `qwen3`、`qwen3_5`、`qwen3_8`、`kimi_k3`、`kimi_k3_1`、`deepseek_v3` 和 `deepseek_v4_1`。请更新启动脚本中的 `MODULE` 和自定义配方的 Python 导入；旧路径不提供转发。

函数名、参数、默认配置以及 `ENTRYPOINT=torchtitan_ascend.train` 保持不变。新包随同一个 `torchtitan-ascend` 发行包安装；更新已有安装时按安装指南重新安装本项目，以确保新包可被导入。

## GraphTrainer 编译缓存

如需让同一作业的各 rank 共用 Triton 缓存，在启动 Python 或分布式 launcher 前配置：

```bash
export TORCHINDUCTOR_CACHE_DIR=/path/to/cache/kimi-k3-full
export TRITON_CACHE_DIR="$TORCHINDUCTOR_CACHE_DIR/triton/shared"
export TORCHINDUCTOR_BUNDLE_TRITON_INTO_FX_GRAPH_CACHE=0
```

所有 worker 应继承同一配置；多节点若要共用缓存，目录须对相关节点可见并可写。最后一项只关闭向 FX 图缓存打包 Triton 产物，FX 图缓存仍可用。未配置时沿用 PyTorch 和 Triton 的默认缓存行为。
