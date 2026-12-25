# 模型与配方索引

完成[基础安装](../../INSTALL.md)后，进入仓库根目录。各模型文档中的命令和相对路径都以此目录为准。

```bash
cd /path/to/torchtitan-ascend
```

按模型文档准备专用依赖和数据。模型支持状态见[维护策略](../maintenance.md#2-基线与支持状态)。

| 模型文档 | 实现来源 | 配方源码 | 配方用途 |
|---|---|---|---|
| [Qwen3](qwen3.md) | 复用 TorchTitan Qwen3 | [qwen3.py](../../torchtitan_ascend_recipes/models/qwen3.py) | debug 最小运行与配置派生 |
| [Qwen3.5](qwen3_5.md) | 复用 TorchTitan Qwen3.5 | [qwen3_5.py](../../torchtitan_ascend_recipes/models/qwen3_5.py) | debug、0.8B 文本短程运行与自定义数据配置 |
| [Qwen3.8](qwen3_8.md) | 复用 TorchTitan Qwen3.8 | [qwen3_8.py](../../torchtitan_ascend_recipes/models/qwen3_8.py) | debug 文本短程运行与配置派生 |
| [Qwen4-35B-A3B 文本 SFT](qwen4_sft.md) | Transformers Qwen4 与 TorchTitan 0.4.0 接口 | [通用文本](../../torchtitan_ascend_recipes/experiments/sft/qwen4.py) · [SemEval](../../torchtitan_ascend_recipes/experiments/sft/semeval.py) | 文本 LoRA、FSDP2、原生 FP8 导出及 MXFP8、MXFP4、VQ4 全参 SFT 实验配方 |
| [Qwen4-35B-A3B 原生预训练](qwen4.md) | 复用本地 Flash-Next 实现 | [qwen4.py](../../torchtitan_ascend_recipes/models/qwen4.py) | C4 预训练、host PLE 与 QSA 融合验证 |
| [Qwen3.8-Flash-Next](qwen3_8_flash_next.md) | 本地 Flash-Next 实现，复用上游 TorchTitan 组件 | [qwen3_8_flash_next.py](../../torchtitan_ascend_recipes/models/qwen3_8_flash_next.py) | debug 文本单卡和多模态双卡 EP2 短程运行 |
| [Kimi K3](kimi_k3.md) | 复用 TorchTitan Kimi K3 | [kimi_k3.py](../../torchtitan_ascend_recipes/models/kimi_k3.py) | debug、自定义 7B 规格及 MoonEP 配置 |
| [Kimi K3.1](kimi_k3_1.md) | 本地 Kimi K3.1 扩展，复用上游 Kimi 组件 | [kimi_k3_1.py](../../torchtitan_ascend_recipes/models/kimi_k3_1.py) | 23B 适配验证与 Pro 训练配置；完整 Pro 训练待验证 |
| [DeepSeek V3](deepseek_v3.md) | 复用 TorchTitan DeepSeek V3 | [deepseek_v3.py](../../torchtitan_ascend_recipes/models/deepseek_v3.py) | debug packed 文本短程运行及 FSDP/TP/EP 配置 |
| [DeepSeek V4](deepseek_v4.md) | 复用 TorchTitan DeepSeek V4 | [deepseek_v4.py](../../torchtitan_ascend_recipes/models/deepseek_v4.py) | debug packed 文本短程运行及 TP/EP/PP 配置 |
| [DeepSeek V4.1](deepseek_v4_1.md) | 本地 DeepSeek V4.1 实现，复用上游组件 | [deepseek_v4_1.py](../../torchtitan_ascend_recipes/models/deepseek_v4_1.py) | debug/stripped packed 文本配方及 MXFP8、HIF8 接入 |
| [Muse Spark](muse_spark.md) | 复用 TorchTitan Muse Spark | 上游 `torchtitan_recipes.tests.models.muse_spark`；Dist-MoE bf16 见 [muse_spark.py](../../torchtitan_ascend_recipes/models/muse_spark.py) | debug 文本/CP/多模态走上游；Dist-MoE bf16 走 Ascend override |
| [Muse_Glimmer](Muse_Glimmer.md) | 复用 TorchTitan Muse_Glimmer | [muse_glimmer.py](../../torchtitan_ascend_recipes/models/muse_glimmer.py) | 验证完整训练配置，包括 FSDP2、AllGather CP8、BF16 optimizer states、多模态 mm、Ulysses CP2、Ulysses varlen CP2 |
| [GPT-OSS](gpt-oss.md) | 本地 GPT-OSS 实现，复用上游组件 | [gpt_oss.py](../../torchtitan_ascend_recipes/models/gpt_oss.py) | debug packed 文本短程运行及 TP/EP 配置 |
| [FLUX](flux.md) | 复用 TorchTitan FLUX | [flux.py](../../torchtitan_ascend_recipes/models/flux.py) | debug 最小运行与配置派生 |

配方组织、启动接口及旧模块路径迁移见[配方说明](../../torchtitan_ascend_recipes/README.md)。

在 Hy4 等配方中用 `apply_vocab_parallel` 选择层内词表并配置 Host 或 Device VP，见[词表并行](../features/vocab_parallel.md)。

在已有配方中用 `apply_op_replay` 选择重计算目标和回放算子，见 [Op Replay 与 SwapCore](../features/op_replay.md)。
