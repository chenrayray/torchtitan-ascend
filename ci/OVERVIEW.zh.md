# TorchTitan-Ascend CI Docker 镜像概述

[English](OVERVIEW.md) | [简体中文](OVERVIEW.zh.md)

## 镜像信息

| 目标 | 镜像名称 | 基础镜像 |
| ------ | ------ | ------ |
| CPU | `torchtitan-ascend:0.4.0-cpu-bookworm-py3.12` | `python:3.12-slim-bookworm` |
| Ascend 910B（`a2`） | `torchtitan-ascend:0.4.0-cann9.2.0-910b-ubuntu22.04-py3.12` | `ascendai/cann:9.2.0-910b-ubuntu22.04-py3.12` |
| Ascend 950（`a5`） | `torchtitan-ascend:0.4.0-cann9.2.0-950-ubuntu22.04-py3.12` | `ascendai/cann:9.2.0-950-ubuntu22.04-py3.12` |

[CPU 镜像](Dockerfile.cpu) 和 [NPU 镜像](Dockerfile.npu) 共用[基础依赖安装步骤](install-common.sh)。A2 和 A5 分别使用对应的 CANN 基础镜像和 FLA 包。修改项目代码时，Docker 可复用已安装的依赖和编译好的后端。

镜像工作目录为 `/opt/torchtitan-ascend`。CI 在 `/opt/torchtitan` 运行上游测试，在本仓根目录运行本仓测试。

[运行依赖](../requirements.txt)和[开发依赖](../requirements-dev.txt)共用[版本约束](../constraints.txt)。NPU 源码构建提交与补丁见 [build-npu-wheels.sh](../scripts/build-npu-wheels.sh) 和 [fixes/README.md](../fixes/README.md)。

## 构建镜像

在 aarch64 构建机的仓库根目录执行，主机需已安装 Docker，并能访问依赖下载源。

| 构建变量 | 用途 | 默认值 |
| ------ | ------ | ------ |
| `PLATFORM` | 目标容器架构（NPU 镜像要求 `linux/arm64`） | `linux/arm64` |
| `MAX_JOBS` | 源码编译并行度，按主机内存调整 | `32` |
| `CORPORATE_CA_FILE` | 企业 HTTPS 网关的 PEM 格式 CA 证书路径 | 自动查找宿主机证书 |

```bash
# CPU
bash ci/build.sh cpu 3.12

# Ascend 910B
bash ci/build.sh a2 3.12 9.2.0

# Ascend 950
bash ci/build.sh a5 3.12 9.2.0
```

依次传入目标、Python 版本和 CANN 版本；CPU 构建无需指定 CANN 版本。脚本用这些参数选择基础镜像，并结合[项目版本](../assets/version.txt)生成上表中的标签。

依赖或编译环境变化时更新镜像。完整重建可追加 `--no-cache`。

## 运行用例

以下命令在容器内执行，使用 `/opt/torchtitan-ascend` 中的代码。流水线运行待测提交中的 `ci/run-testlist.sh`。

| 目标 | 用例清单 |
| ------ | ------ |
| CPU | `ci/testlists/cpu.txt` |
| A2 单卡 | `ci/testlists/a2-1card.txt` |
| A2 双卡 | `ci/testlists/a2-2card.txt` |
| A2 8 卡 | `ci/testlists/a2-8card.txt` |

```bash
# CPU
bash /opt/torchtitan-ascend/ci/run-testlist.sh cpu

# A2 单卡
bash /opt/torchtitan-ascend/ci/run-testlist.sh a2-1card

# A2 双卡
bash /opt/torchtitan-ascend/ci/run-testlist.sh a2-2card

# A2 8 卡
bash /opt/torchtitan-ascend/ci/run-testlist.sh a2-8card
```

脚本安装所在仓库的代码、复制适配用例，并执行对应清单与 `tests/torchtitan-ascend/` 下按目标设备层收集的本仓新增用例。A2 用例脚本自动加载 CANN 等运行环境，通过 `docker exec` 执行时也无需手动执行入口脚本。

### 单测专用依赖

CPU 和 NPU 镜像均安装 `ci` 依赖组中的 TorchAO。CPU 镜像还安装 `ci-cpu` 组中的 Triton、Dist-MoE 和项目可选依赖 HyperParallel。版本统一在 [pyproject.toml](../pyproject.toml) 声明，安装使用 `--no-deps` 跳过加速器运行时依赖。

在 GitCode 的 CPU 和 A2 双卡任务中，[`ci/run-testlist.sh`](run-testlist.sh) 按 PR 声明的版本安装测试依赖。本地运行清单直接使用镜像中的依赖。

### 本地验证 CPU

在宿主机执行，使用镜像内 `/opt/torchtitan-ascend` 的代码：

```bash
docker run --rm torchtitan-ascend:0.4.0-cpu-bookworm-py3.12 \
    bash /opt/torchtitan-ascend/ci/run-testlist.sh cpu
```

### 本地验证 A2

以下以 8 卡清单为例。由 Bash 执行，要求宿主机已安装昇腾驱动，设备编号为 `0..7`：

```bash
docker run --rm --network host --ipc host \
    --device=/dev/davinci{0..7} \
    --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
    torchtitan-ascend:0.4.0-cann9.2.0-910b-ubuntu22.04-py3.12 \
    bash /opt/torchtitan-ascend/ci/run-testlist.sh a2-8card
```

分布式用例自行启动 worker，整份清单无需再套一层 `torchrun`。

## 脚本参数与结果

```bash
# 容器的待测仓库根目录：安装、复制并收集 CPU 用例
BATCH=100 bash ci/run-testlist.sh cpu --collect-only
```

| 参数 | 含义 | 默认值 |
| ------ | ------ | ------ |
| `cpu` / `a2-1card` / `a2-2card` / `a2-8card` | 执行对应清单；按组分配设备 | `cpu` |
| `BATCH` | 每批条目数，必须为正整数 | `150` |
| `WORKDIR` | TorchTitan 测试工作目录 | `/opt/torchtitan` |
| pytest 参数 | 透传给每次 pytest，例如 `--collect-only` | 无 |

清单脚本跳过空行和注释。每批只执行一次，失败后继续执行后续批次。pytest 输出各批的详细日志，脚本在末尾汇总失败批次和 pytest 的失败或错误信息。如果 pytest 找不到清单中的某个用例，汇总会标明该批未执行。

使用 `-k` 等条件筛选时，允许单个批次没有匹配项。全部通过时脚本返回 `0`，任一批失败或整轮没有匹配项时返回 `1`，参数无效或清单缺失、为空时返回 `2`。跳过的用例以 pytest 的 `skipped` 统计为准。

## 新增上游用例

### 1. 在个人分支准备测试文件和清单

| 目标 | torchtitan适配用例 | torchtitan-ascend新增用例 | 登记清单 |
| ------ | ------ | ------ | ------ |
| CPU | `tests/torchtitan/unit_tests/cpu/` | `tests/torchtitan-ascend/unit_tests/cpu/` | `ci/testlists/cpu.txt` |
| A2 | `tests/torchtitan/unit_tests/gpu/` | `tests/torchtitan-ascend/unit_tests/gpu/` | `ci/testlists/a2-{1,2,8}card.txt` |

在清单中填写测试文件相对于 TorchTitan 根目录的路径，例如把 `tests/torchtitan/unit_tests/...` 写成 `tests/unit_tests/...`。CI 自动运行 `tests/torchtitan-ascend/` 下与目标匹配的全部用例。

在宿主机的本仓个人分支中修改。需要适配时，准备完整测试文件；直接复用固定版本 TorchTitan 已有且无需修改的测试时，只登记清单。CPU 用例应能在未安装 NPU 包的环境中运行。登记前确认测试文件和 node ID 存在于固定版本的上游仓库；可提交必要的同路径适配，新增本仓自定义用例放 `tests/torchtitan-ascend/`（CI 默认执行该目录，无需登记清单）。

将对应 node ID 加入 TXT 的测试文件分组，新文件则增加分组注释。每行只写一个 node ID，例如：

```text
tests/unit_tests/cpu/config/test_configurable.py::TestConfigurable::test_valid_config
```

以上条目已存在，仅用于展示格式。登记前检查重复；清单中不写 `pytest`、命令参数、引号或行尾注释。新增依赖时，同时更新安装配置。

适配的 torchtitan NPU 用例须按实际所需卡数（分布式用例以 `world_size` 为准），登记到 `a2-1card.txt`、`a2-2card.txt` 或 `a2-8card.txt`；每条用例只登记到一个分组，避免重复。本仓新增 NPU 用例无需登记，CI 按 A2 目标默认收集。

### 2. 准备对应测试镜像

使用对应的 CPU 或 A2 镜像；依赖变更时更新镜像。

### 3. 启动验证容器

在宿主机的本仓根目录执行，将当前目录挂载到 `/workspace/torchtitan-ascend`：

```bash
# CPU
docker run --rm -it -v "$PWD":/workspace/torchtitan-ascend torchtitan-ascend:0.4.0-cpu-bookworm-py3.12 bash
```

```bash
# A2
docker run --rm -it --network host --ipc host \
    --device=/dev/davinci{0..7} \
    --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
    -v "$PWD":/workspace/torchtitan-ascend \
    torchtitan-ascend:0.4.0-cann9.2.0-910b-ubuntu22.04-py3.12 bash
```

### 4. 收集并核对新增用例

在容器内执行以下命令，A2 用例将 `cpu` 替换为对应的 A2 清单目标：

```bash
cd /workspace/torchtitan-ascend
bash ci/run-testlist.sh cpu --collect-only
```

核对新增 node ID 能被收集。参数化用例需保留完整的 `[参数]` 后缀；清单中不加 shell 引号。只添加测试文件、未登记清单的用例不会自动运行。若用例被跳过，先确认设备、数据和依赖是否满足要求。

### 5. 验证完整清单并提交 PR

在对应容器中运行所属目标的完整清单：

```bash
# CPU 容器的待测仓库根目录
bash ci/run-testlist.sh cpu

# A2 容器的待测仓库根目录，按分配卡数执行对应清单
bash ci/run-testlist.sh a2-1card
bash ci/run-testlist.sh a2-2card
bash ci/run-testlist.sh a2-8card
```

完整清单验证通过后，提交测试文件、对应清单及必要的代码和依赖配置，从个人分支向官方目标分支提交 PR；已有 PR 继续使用原分支。PR 中注明待测提交、镜像名称、执行命令和 pytest 的通过、失败、跳过结果；仅有 skip 不能作为验证通过的依据。

## 许可证

本仓基于 Apache License 2.0，详见 [LICENSE](../LICENSE)。第三方许可见 [LICENSE-BSD-3-Clause](../LICENSE-BSD-3-Clause) 和 [Third_Party_Open_Source_Software_Notice](../Third_Party_Open_Source_Software_Notice)。
