# 安装指南

克隆仓库，选择构建 Docker 镜像或在本机安装。后续命令和[模型示例](docs/models/README.md)都在 `torchtitan-ascend/` 根目录执行。

```bash
git clone https://gitcode.com/Ascend/torchtitan-ascend.git
cd torchtitan-ascend
```

本仓使用 CANN 9.3.0-beta.2。[torch_npu 2.15.0.post1 官方发行说明](https://gitcode.com/Ascend/pytorch/releases/v26.3.0-pytorch2.15.0)列出的配套版本为 CANN 9.3.0。[安装脚本](scripts/build-npu-wheels.sh)下载指定的 CPython 3.12、Linux aarch64 官方 WHL 并校验 SHA-256。[constraints.txt](constraints.txt) 锁定版本，让 FLA 等依赖复用已验证的安装。

## 构建 Docker 镜像

安装 Docker 和 Buildx 后，按芯片执行其中一条命令，依次指定 Python 和 CANN 版本。

```bash
bash ci/build.sh a2 3.12 9.3.0-beta.2  # Ascend 910B
```

```bash
bash ci/build.sh a5 3.12 9.3.0-beta.2  # Ascend 950
```

[NPU 镜像](ci/Dockerfile.npu) 基于[官方 CANN 镜像](https://www.hiascend.com/developer/ascendhub/detail/17da20d1c2b6493cb38765adeba85884)，包含本项目、torch_npu 和带补丁的 Triton-Ascend、对应的 FLA 以及 CI 依赖。工作目录为 `/opt/torchtitan-ascend`。构建脚本根据项目版本、芯片以及传入的 Python 和 CANN 版本生成[镜像标签](ci/OVERVIEW.zh.md#镜像信息)。

## 在已有 CANN 环境中安装

在 Ubuntu 22.04 aarch64 上，按芯片安装[驱动和固件](https://www.hiascend.com/hardware/firmware-drivers/community)、[CANN 9.3.0-beta.2 Toolkit 和对应的 ops 包](https://www.hiascend.com/developer/download/community/result?module=cann)。安装构建工具需要 root 权限。

```bash
apt-get update
apt-get install -y git build-essential gawk clang-15 lld-15 zlib1g-dev libzstd-dev libnuma-dev ca-certificates curl wget rsync unzip
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

[安装 uv](https://docs.astral.sh/uv/getting-started/installation/) 后，在仓库根目录创建 Python 3.12 环境，已有独立环境时可直接激活。安装 CPU 版 PyTorch，再安装 torch_npu 官方 WHL 并编译带补丁的 Triton-Ascend。

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -c constraints.txt --override overrides.txt \
    --index-url https://download.pytorch.org/whl/cpu torch torchvision
bash scripts/build-npu-wheels.sh
```

如需直接使用 Triton-Ascend 发行版，可在 `build-npu-wheels.sh` 命令末尾加 `--release-triton`。

不同芯片需使用各自独立的环境，按当前芯片安装对应的 FLA 包。FLA wheel 在 Python 启动时自动注册 `fla_npu_transformer` 算子路径。

```bash
# Ascend 910B
uv pip install -c constraints.txt --override overrides.txt \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/ flash-linear-attention-npu-a2
```

```bash
# Ascend 950
uv pip install -c constraints.txt --override overrides.txt \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/ flash-linear-attention-npu-a5
```

安装本项目时，uv 会自动安装 TorchTitan wheel。

```bash
uv pip install -c constraints.txt --override overrides.txt -e .
```

运行模型示例还需要 wheel 未包含的文件。以下脚本从 GitHub 下载同版本的源码包，只解压启动脚本、数据下载工具、样例数据和集成测试配方。

```bash
bash scripts/install-training-assets.sh
```

打开新终端后，先加载 CANN 并激活虚拟环境。

```bash
cd /path/to/torchtitan-ascend
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source .venv/bin/activate
```

单机训练时，若主机名无法解析，可在启动命令前加 `PET_LOCAL_ADDR=127.0.0.1`。

## 重点依赖

| 依赖 | 版本或 Git 提交 |
| --- | --- |
| torchtitan | `0.4.0` |
| torch | `2.15.0+cpu` |
| torch_npu | [2.15.0.post1 (v26.3.0-pytorch2.15.0)](https://gitcode.com/Ascend/pytorch/releases/v26.3.0-pytorch2.15.0) |
| attn-gym | `0.0.17` |
| FLA NPU | [`26.11.0.dev20261207+db3d36b`](https://github.com/flashserve/flash-linear-attention-npu/commit/db3d36b36560687f1c119fa155fa6694ab9a4df6) |
| HyperParallel（可选） | `ec4a291d` |
| FSDPTurbo（可选） | `f904bd85` |

## 可选依赖

| 功能 | 安装方法 |
| --- | --- |
| MXFP8 / HIF8 / W4A8 量化 | `uv pip install -c constraints.txt --override overrides.txt -e '.[quant]'` |
| HyperParallel | `uv pip install -c constraints.txt --override overrides.txt -e '.[hyper-parallel]'`。需要补丁的 FSDP2 配方直接按[补丁说明](fixes/README.md#hyperparallel-fsdp2)安装。 |
| TorchFT | 在 aarch64 上先按 [TorchFT 源码构建步骤](https://gitcode.com/Ascend/torchft-ascend/blob/10a932dcfebdeeb416d039aefb26ac27be7278fc/INSTALL.md)准备 Rust 和 protoc，再回到本仓执行 `uv pip install -c constraints.txt --override overrides.txt -e '.[ft]'` 一并安装 torchft 及其 Ascend 插件。 |
| FSDPTurbo | `uv pip install -c constraints.txt --override overrides.txt -e '.[fsdpturbo]'` |
| TileKernels 和 TileLang | `uv pip install -c constraints.txt --override overrides.txt -e '.[tilekernels]'` |
| MoonEP / DSA 训练算子 | 分别按 [MoonEP 安装说明](docs/models/kimi_k3.md#安装-moonep可选)和 [DSA 算子构建步骤](docs/models/kimi_k3_1.md#安装-dsa-训练算子)安装。 |
