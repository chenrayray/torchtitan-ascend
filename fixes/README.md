# 安装补丁

依赖版本与安装命令见 [INSTALL.md](../INSTALL.md)。运行时修复见 [`torchtitan_ascend/patches/`](../torchtitan_ascend/patches/README.md)。

## 应用补丁

基础安装与 NPU 镜像通过[后端构建脚本](../scripts/build-npu-wheels.sh)下载指定版本的源码，应用下表的 torch_npu 和 Triton-Ascend 补丁，并安装构建产物。

### HyperParallel FSDP2

DeepSeek V4.1 和 Kimi K3.1 的 HyperParallel FSDP2 配方需要为 HyperParallel 和 TorchTitan 打补丁。完成[基础安装](../INSTALL.md)后，将 HyperParallel `ec4a291d8590c581dd0fbc55b2eab2db883bb7e1` 和 TorchTitan `v0.4.0` 的源码分别放在 `../hyper-parallel/` 和 `../torchtitan/`。在 `torchtitan-ascend/` 根目录执行以下命令。

```bash
git -C ../hyper-parallel apply < fixes/hyper-parallel/hsdp_param_adapt.patch
git -C ../hyper-parallel apply < fixes/hyper-parallel/hsdp_state_adapt.patch
git -C ../hyper-parallel apply < fixes/hyper-parallel/hsdp_utils_adapt.patch
git -C ../torchtitan apply < fixes/torchtitan/titan_adapt.patch
uv pip install -c constraints.txt --override overrides.txt -e ../hyper-parallel -e ../torchtitan
```

`fixes/hyper-parallel/` 按 HyperParallel 源文件维护补丁，同一源文件的改动合在同一份补丁中。

## 补丁列表

| 依赖 | 补丁 | 用途 |
| --- | --- | --- |
| torch_npu `1a25e6be` | [storage.patch](torch_npu/storage.patch) | 支持 remat 使用的空指针、正逻辑大小、不可扩容的 storage 占位对象；跟踪 [!47944](https://gitcode.com/Ascend/pytorch/merge_requests/47944)。 |
| Triton-Ascend `3.6.0` | [TA-3-cxx20-launcher.patch](triton-ascend/TA-3-cxx20-launcher.patch) | 使用 C++20 编译 launcher，与 PyTorch 头文件一致；跟踪 [#1919](https://github.com/triton-lang/triton-ascend/pull/1919)。 |
| Triton-Ascend `3.6.0` | [zero-stride-store.patch](triton-ascend/zero-stride-store.patch) | 为 compiled BlockMask 的 store 保留零步长 pointer 轴和 mask，保持 pointer、value、mask 形状一致。跟踪 [#2783](https://github.com/triton-lang/triton-ascend/pull/2783)。 |
| CANN ops-transformer `v9.2.0` | [sfag-query-heads.patch](ops-transformer/sfag-query-heads.patch) | Ascend 950 的 SFAG 在 1 个 KV 头时接受 1–128 个 Q 头，支持 Kimi K3.1 单次 96 头反向。取自 [#14709](https://gitcode.com/cann/ops-transformer/pull/14709)；见 [Kimi K3.1 安装步骤](../docs/models/kimi_k3_1.md#2-环境安装)。 |
| HyperParallel `ec4a291d` | [hsdp_param_adapt.patch](hyper-parallel/hsdp_param_adapt.patch)、[hsdp_state_adapt.patch](hyper-parallel/hsdp_state_adapt.patch)、[hsdp_utils_adapt.patch](hyper-parallel/hsdp_utils_adapt.patch) | 适配 Torch DeviceMesh 的轴大小和 Torch DTensor 的梯度分片，在同步解分片时将梯度同步策略传递给参数适配器。见 [#102](https://gitcode.com/Ascend/torchtitan-ascend/pull/102) 和 [#322](https://gitcode.com/Ascend/torchtitan-ascend/pull/322)。 |
| TorchTitan `v0.4.0` | [titan_adapt.patch](torchtitan/titan_adapt.patch) | 在分块 loss 中识别 Hyper FSDP2 包装的语言模型头。见 [#102](https://gitcode.com/Ascend/torchtitan-ascend/pull/102)。 |

## 维护

本目录仅存放固定依赖版本运行训练所必需、且无法由运行时修复覆盖的源码补丁，由安装指南显式应用。补丁需列明适用版本、用途和上游跟踪。
