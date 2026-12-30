<div align="center">

# TorchTitan-Ascend

**TorchTitan training extension for Ascend NPU**

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](LICENSE)
![Status](https://img.shields.io/badge/Status-Alpha-E34F26)

[Quick Start](#quick-start) · [Features](#features) · [Models and Recipes](#models-and-recipes) · [Documentation](#documentation) · [Community](#community) · [Contributing](#contributing) · [Issues](https://gitcode.com/Ascend/torchtitan-ascend/issues)

</div>

**TorchTitan-Ascend** provides Ascend NPU adaptation and optimization for [TorchTitan](https://github.com/pytorch/torchtitan). It connects the device implementation through Ascend recipes and component overrides.

About the Ascend NPU: the Ascend NPU (Neural Processing Unit) is a series of AI accelerators developed by Huawei.

- **Native PyTorch training**: Reuses the models, training flow, and distributed parallelism capabilities of TorchTitan. This extension evolves with the upstream project.
- **Ascend-affinity optimization**: Connects NPU operator implementations, such as attention and normalization operators, through component overrides. It keeps the upstream training interfaces.
- **Flexible training recipes**: Configures models, data, and optimization components with Python functions. Start from a debug sample and then customize your training.

## Quick Start

### 1. Prepare the Environment

Follow the [installation guide](INSTALL.en.md) to install the dependencies. Then [load the training environment](INSTALL.en.md#run-verification). The current installation baseline is Ascend 950PR&DT series products, Linux aarch64, Python 3.12, CANN 9.3.0-beta.2, and TorchTitan 0.5.0. See the installation guide for the complete list of versions and compatibility information.

### 2. Run the Single-Device Sample

Run the Qwen3 debug recipe in the **TorchTitan source directory**:

```bash
ASCEND_RT_VISIBLE_DEVICES=0 NGPU=1 ENTRYPOINT=torchtitan_ascend.train \
    MODULE=torchtitan_ascend_recipes.models.qwen3 CONFIG=qwen3_debugmodel_npu \
    ./run_train.sh
```

The sample uses the built-in tokenizer and the test data and randomly initializes the model. The sample is expected to run **10 steps and exit normally**.

### 3. Select Models and Data

Use `MODULE` to specify the Python recipe module and `CONFIG` to select the function that returns the training configuration. See the model documentation below for model-specific dependencies and data requirements. For Qwen3.5 0.8B, see [Prepare the dataset](docs/models/qwen3_5.md#3-数据集准备). To use a local data file, see the `data_path` parameter of `qwen35_0_8b_npu` in the [Qwen3.5 recipe](torchtitan_ascend_recipes/models/qwen3_5.py).

## Features

<table>
<tr>
<td valign="top" width="50%">

**Distributed parallelism**

- FSDP2, HSDP, and DDP
- Tensor Parallel and Sequence Parallel
- Combinations of FSDP/DDP with TP and CP
- Context Parallel: all-gather KV and Ulysses
- Combinations of Expert Parallel with FSDP and TP

**Memory and performance optimization**

- FlexAttention and varlen attention
- Activation Checkpointing: Full, Selective, and Regional
- Regional `torch.compile` (RoPE regions)
- BF16 optimizer states

**Training capabilities**

- Grain data pipeline: packing, weighted mixing, and checkpointable state
- Pretraining, SFT (multi-turn conversation loss mask), and LoRA
- DistMuon, EMA, and DeepSeek V3 Multi-token Prediction
- Warmup-Stable-Decay LR schedule and validation

</td>
<td valign="top" width="50%">

**Checkpoint**

- Distributed Checkpoint saving and same-topology restore
- Cross-topology model-only restore and asynchronous saving
- Direct loading and saving of Hugging Face safetensors
- Bidirectional conversion between HF (Hugging Face) and DCP (Distributed Checkpoint)

**Debugging and observability**

- Metrics: loss, memory, throughput, TFLOPs, and MFU
- TensorBoard and W&B
- Ascend Profiler and Memory Snapshot
- Structured logging
- Deterministic mode and loss comparison
- SDC Replay

**Extension mechanisms**

- Python recipes
- Component Overrides
- GraphTrainer

</td>
</tr>
</table>

## Models and Recipes

For the complete list, see the [models and recipes index](docs/models/README.md). The index includes the model documentation, the implementation sources, the recipe source code, and the purposes. For the specific run conditions, limitations, and verification evidence, see the corresponding model documentation and the public review records. The existing recipes do not mean that complete training or all parallelism combinations are verified.

## Documentation

**Usage and verification**

- [Installation guide](INSTALL.en.md): environment, dependencies, and minimal run verification.
- [Models and recipes](docs/models/README.md): model dependencies, data preparation, and training configuration.
- [Profiling](docs/profiling.md): performance collection and memory snapshots.
- [Test entry points](CONTRIBUTING.md#运行测试) · [CI images and test case execution](ci/OVERVIEW.zh.md): prerequisites for the checks, execution methods, and coverage.

**Development and extension**

- [Contributing guide](CONTRIBUTING.md) · [Development guidelines](AGENTS.md) · [Maintenance policy](docs/maintenance.md): development steps, adaptation constraints, and review rules.

## Community

Join the **[Ascend for PyTorch Distributed SIG](https://gitcode.com/Ascend/community/blob/master/AscendForPyTorch/sigs/distributed/README.md)** to share your usage experience and to discuss model adaptation, distributed training, and performance optimization.

[Regular meetings and contact methods](https://gitcode.com/Ascend/community/blob/master/AscendForPyTorch/sigs/distributed/README.md#联系方式) · [Issues and suggestions](https://gitcode.com/Ascend/torchtitan-ascend/issues)

## Contributing

You are welcome to improve the documentation, join the verification work, and submit code. You can also contribute documentation and configuration checks that meet the dependency conditions without an NPU.

Start with the [contributing guide](CONTRIBUTING.md). Read the [development guidelines](AGENTS.md). Complete the [static checks and related tests](CONTRIBUTING.md#运行测试) for the scope of your changes. Record the actual verification results in your [PR](CONTRIBUTING.md#提交-pull-request).

## Disclaimer

### For Users

- Use all content provided by TorchTitan-Ascend for non-commercial purposes only.
- The third-party models and datasets in the test cases and samples serve function verification. When you use these resources, comply with their respective licenses and terms of use.
- The third-party open source software that this project depends on is maintained by the respective communities. The corresponding communities follow up on the issues in the third-party software. This project does not guarantee that it can verify or fix all defects in that software.
- If you find function or compliance issues when you use this project, report them through the [repository Issues](https://gitcode.com/Ascend/torchtitan-ascend/issues).

### For Model and Dataset Rights Holders

To update or delete the description of your model or dataset in this project, contact us through the [repository Issues](https://gitcode.com/Ascend/torchtitan-ascend/issues).

## License

This project uses the [BSD 3-Clause License](LICENSE). See [NOTICE](NOTICE), the [third-party notice](Third_Party_Open_Source_Software_Notice) and individual files for copyright and attribution details. The [installation patches](fixes/README.md#补丁许可与来源) retain their upstream terms.
