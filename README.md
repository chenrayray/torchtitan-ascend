<div align="center">

# TorchTitan-Ascend

**面向 Ascend NPU 的 TorchTitan 训练扩展**

[快速开始](#快速开始) · [模型与配方](#模型文档) · [文档导航](#文档导航) · [社区交流](#社区交流) · [参与贡献](#开发) · [问题反馈](https://gitcode.com/Ascend/torchtitan-ascend/issues)

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
![Status](https://img.shields.io/badge/Status-Alpha-E34F26)

</div>

**TorchTitan-Ascend** 为 [TorchTitan](https://github.com/pytorch/torchtitan) 提供昇腾 NPU 适配与优化，复用上游训练流程、配置接口和并行能力，通过 Ascend 配方与组件 override 接入设备实现。

- **上游能力复用**：沿用 TorchTitan 的训练入口、模型配置和并行机制，训练框架继续由上游维护。
- **Ascend 组件优化**：通过 override 接入注意力、归一化及其他算子实现。
- **模型配方入口**：提供 Qwen3、Qwen3.5、Kimi K3 和 DeepSeek V4.1 的 NPU 配方与使用文档。

## 快速开始

当前安装指南面向 **A5（Ascend 950）、Linux aarch64、Python 3.12 和 CANN 9.2.0**。完整依赖版本、安装步骤及其他硬件的兼容性入口见[安装指南](INSTALL.md)。

完成安装，并按[运行验证](INSTALL.md#运行验证)加载训练环境后，在 **TorchTitan 源码目录**执行单卡 Qwen3 debug 配方：

```bash
ASCEND_RT_VISIBLE_DEVICES=0 NGPU=1 ENTRYPOINT=torchtitan_ascend.train \
    MODULE=torchtitan_ascend.recipes.qwen3 CONFIG=qwen3_debugmodel_npu \
    ./run_train.sh
```

示例使用内置 tokenizer 和测试数据，随机初始化模型，预期运行 **10 步并正常退出**。其他模型的数据准备、配方与运行条件见下方模型文档。

## 模型文档

| 模型 | 现有配方 | 数据类型 | 额外依赖 |
|---|---|---|---|
| [Qwen3](docs/models/qwen3.md) | debug | 文本 | 基础环境 |
| [Qwen3.5](docs/models/qwen3_5.md) | debug、0.8B | 文本 | fla-npu 算子包 |
| [Kimi K3](docs/models/kimi_k3.md) | debug | 图文 | fla-npu 算子包 |
| [DeepSeek V4.1](docs/models/deepseek_v4_1.md) | debug | 文本 | 基础环境 |

现有配方不代表完整训练或所有并行组合已完成验证。具体运行条件、限制与验证证据见对应模型文档及公开评审记录；正式支持状态遵循[维护策略](docs/maintenance.md#2-基线与支持状态)。

## 文档导航

| 内容 | 入口 |
|---|---|
| 环境准备与最小运行 | [安装指南](INSTALL.md) |
| 模型依赖、数据与训练配置 | [模型文档](#模型文档) |
| 开发步骤与提交 PR | [贡献指南](CONTRIBUTING.md) |
| 静态检查与测试 | [静态与文档检查](CONTRIBUTING.md#静态与文档检查)、[现有测试入口](CONTRIBUTING.md#现有测试入口) |
| 代码与 Ascend 适配约束 | [开发规范](AGENTS.md) |
| 维护、评审与验收规则 | [维护策略](docs/maintenance.md) |

## 社区交流

欢迎参与 [Ascend for PyTorch Distributed SIG](https://gitcode.com/Ascend/community/blob/master/AscendForPyTorch/sigs/distributed/README.md)，交流 TorchTitan 在昇腾平台上的使用经验，参与模型适配、分布式训练与性能优化讨论。

- **参加 SIG 例会与技术讨论**：通过 [SIG 主页](https://gitcode.com/Ascend/community/blob/master/AscendForPyTorch/sigs/distributed/README.md#联系方式)了解会议日历、交流渠道和参与方式。
- **报告问题或提出建议**：通过[本仓 Issues](https://gitcode.com/Ascend/torchtitan-ascend/issues)提交问题、需求和改进建议，便于公开跟踪与协作。
- **参与设计讨论**：查看[架构设计讨论](https://gitcode.com/Ascend/torchtitan-ascend/issues/5)，了解已有方案与背景。

## 开发

欢迎改进文档、参与验证和提交代码。按[贡献指南](CONTRIBUTING.md)准备环境、选择检查并提交 PR；没有 NPU 也可以参与文档和满足依赖条件的配置检查。

提交前请阅读[开发规范](AGENTS.md)，按改动范围完成[静态检查与相关测试](CONTRIBUTING.md#3-验证改动)，并在 PR 中记录实际验证结果。具体步骤见[提交 PR](CONTRIBUTING.md#4-提交-pr)。

## 许可证

本项目采用 [Apache-2.0](LICENSE) 许可证。第三方组件归属见 [Third_Party_Open_Source_Software_Notice](Third_Party_Open_Source_Software_Notice)。
