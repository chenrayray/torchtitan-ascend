# TorchTitan-Ascend 贡献指南

欢迎参与 TorchTitan-Ascend！你可以在 [Issues](https://gitcode.com/Ascend/torchtitan-ascend/issues) 中报告问题、讨论新功能，也可以直接提交 Pull Request（PR）修复 bug、补充测试或改进文档。

## 提交 Pull Request

1. 在 GitCode 上 fork [TorchTitan-Ascend](https://gitcode.com/Ascend/torchtitan-ascend)，克隆到本地并从 `main` 创建分支。
2. 每个 PR 尽量只解决一个问题。修改接口或用法时，请一并更新文档和示例。
3. 为新功能添加测试。修复 bug 时，尽量补一个能复现问题的用例。
4. [运行相关测试](#运行测试)，然后在仓库根目录执行 `pre-commit run --all-files`。只改文档可以直接做[文档检查](#文档检查)。
5. 将分支推送到自己的 fork，向本仓库的 `main` 分支提交 PR。按 [PR 模板](.gitcode/PULL_REQUEST_TEMPLATE.md)简述问题和解决方案，附上测试命令和结果。

优化训练性能时，请附上相同配置下优化前后的吞吐量和峰值显存。没有合适的设备也可以先提交 PR，说明哪些测试需要协助。

## 运行测试

按[测试指南](tests/README.md#测试环境)准备 CPU 或 NPU 环境。在 [`tests/torchtitan-ascend/`](tests/torchtitan-ascend/) 下选择与改动相关的测试。

- [`unit_tests/cpu/`](tests/torchtitan-ascend/unit_tests/cpu/) 测试配置解析等无需 NPU 的逻辑。
- [`unit_tests/gpu/`](tests/torchtitan-ascend/unit_tests/gpu/) 测试 NPU 算子和分布式通信。
- [`integration_tests/`](tests/torchtitan-ascend/integration_tests/) 测试端到端训练。

在仓库根目录执行以下命令，将 `path/to/test_file.py` 换成测试文件的路径。在路径后加 `::测试函数名` 可以单独运行一个用例。

```bash
python -m pytest path/to/test_file.py
```

## 文档检查

只改文档无需安装训练依赖。激活 Python 3.12 虚拟环境，在仓库根目录执行以下命令，将 `path/to/file.md` 换成你修改的文件。安装 lychee 可启用链接检查。

```bash
uv pip install 'pre-commit>=4,<5'
pre-commit run --files path/to/file.md
```

## 提交 Issue

请先搜索已有的 Issue，看看是否有人遇到过同样的问题。

- 报告 bug 时，请提供软件版本、最小复现步骤、预期结果和实际结果。
- 提出新功能时，请介绍你的使用场景和期望的效果。涉及架构调整或不兼容的接口变更，请先发起 [RFC 讨论](docs/maintenance.md#何时需要-rfc)。

## 许可证

本项目采用 [BSD-3-Clause](LICENSE)。提交自有代码即表示你有权并同意按该许可授权贡献。Python 文件头使用一条 `# SPDX-License-Identifier: BSD-3-Clause`。填写版权声明时，请核实年份和权利人。

引入或修改第三方代码时，保留上游版权、许可和来源声明，并更新[第三方软件声明](Third_Party_Open_Source_Software_Notice)。安装补丁适用的上游条款见[补丁许可说明](fixes/README.md#补丁许可与来源)。

`insert-license` 为缺少声明的 Python 文件补入 BSD-3-Clause。检测到已有版权、来源或其他许可时，脚本保留原文，提示核实缺失或冲突的声明。请在提交前核对自动补入的文件头。
