# TorchTitan-Ascend CI Docker 镜像概述

[English](OVERVIEW.md) | [简体中文](OVERVIEW.zh.md)

## 镜像信息

| 目标 | 镜像名称 | 基础镜像 |
| ------ | ------ | ------ |
| CPU | `torchtitan-ascend:0.5.0-cpu-bookworm-py3.12` | `python:3.12-slim-bookworm` |
| Ascend 910B（`a2`） | `torchtitan-ascend:0.5.0-cann9.3.0-weekly.20261216.01-910b-ubuntu22.04-py3.12` | `ascendai/cann:9.3.0-beta.2-910b-ubuntu22.04-py3.12` |
| Ascend 950（`a5`） | `torchtitan-ascend:0.5.0-cann9.3.0-weekly.20261216.01-950-ubuntu22.04-py3.12` | `ascendai/cann:9.3.0-beta.2-950-ubuntu22.04-py3.12` |

[CPU 镜像](Dockerfile.cpu) 和 [NPU 镜像](Dockerfile.npu) 共用[基础依赖安装步骤](install-common.sh)。A2 和 A5 分别使用对应的 CANN 基础镜像和 FLA 包。修改项目代码时，Docker 可复用已安装的依赖和编译好的后端。

镜像工作目录为 `/opt/torchtitan-ascend`。CI 在 `/opt/torchtitan` 运行上游测试，在本仓根目录运行本仓测试。

[运行依赖](../requirements.txt)和[开发依赖](../requirements-dev.txt)共用[版本约束](../constraints.txt)。NPU 源码构建提交与补丁见 [build-npu-wheels.sh](../scripts/build-npu-wheels.sh) 和 [fixes/README.md](../fixes/README.md)。

## 构建镜像

在仓库根目录使用 Docker Buildx 和 BuildKit 在线构建，构建上下文为整个仓库。CPU 示例对应 x86_64 流水线。A2 和 A5 在 aarch64 构建机上执行，无需挂载 NPU 或提前安装 CANN。

| 构建变量 | 用途 | 默认值 |
| ------ | ------ | ------ |
| `PLATFORM` | 目标容器架构 | CPU 使用 Docker 默认架构，NPU 使用 `linux/arm64` |
| `MAX_JOBS` | 源码编译并行度，按主机内存调整 | `32` |
| `CORPORATE_CA_FILE` | 企业 HTTPS 网关的 PEM 格式 CA 证书路径 | 自动查找宿主机证书 |

```bash
# CPU
bash ci/build.sh cpu 3.12

# Ascend 910B
bash ci/build.sh a2 3.12 9.3.0-weekly.20261216.01

# Ascend 950
bash ci/build.sh a5 3.12 9.3.0-weekly.20261216.01
```

[构建脚本](build.sh) 根据目标选择 Dockerfile。CPU 不传 CANN 版本。NPU 周包构建从上表的 beta.2 镜像开始，[安装脚本](install-cann-weekly.sh) 在镜像内卸载旧版，在线下载并校验 Toolkit、对应芯片的 Ops 和 NNAL，安装后核验 HCOMM 周包时间戳。下载文件名保留 `~`，输出镜像标签用 `-`。第三个参数传 `9.3.0-beta.2` 可沿用原基础镜像中的 CANN。

直接调用 Docker 时，CPU 用 `-f ci/Dockerfile.cpu`。NPU 用 `-f ci/Dockerfile.npu --build-arg DEVICE=a2 --build-arg CANN_CHANNEL=weekly`，A5 改为 `DEVICE=a5`。`CANN_VERSION` 仅用于选择基础镜像，保留默认值 `9.3.0-beta.2`。NPU CI 镜像使用 `TORCHINDUCTOR_NPU_BACKEND=triton_experimental` 并应用 [MLA 编译修复](../fixes/README.md)。A5 镜像按 [Kimi K3.1 安装说明](../docs/models/kimi_k3_1.md#安装-dsa-训练算子)调用[构建脚本](install-kimi-dsa.sh)安装 SFAG 和 LIG 算子，支持 96 个查询头的梯度测试。

可追加 `--build-arg CPU_BASE_IMAGE=...`、`--build-arg A2_BASE_IMAGE=...` 或 `--build-arg A5_BASE_IMAGE=...` 选择同版本、同架构的镜像源。CPU 支持 `--build-arg DEBIAN_MIRROR=https://mirrors.huaweicloud.com`。NPU 支持用 `PIP_INDEX_URL` 和 `UV_INDEX_URL` 构建参数指定公开的 PyPI 镜像。上游测试源码须与 `ci/install-common.sh` 中的提交一致。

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

脚本安装所在仓库的代码、复制适配用例，并通过 [`ci/run_testlist.py`](run_testlist.py) 执行对应清单与 `tests/torchtitan-ascend/` 下按目标设备层收集的本仓新增用例。A2 用例脚本自动加载 CANN 等运行环境，通过 `docker exec` 执行时也无需手动执行入口脚本。

### 单测专用依赖

CPU 和 A2 镜像使用 `ci` 依赖组中的 TorchAO。A5 镜像使用 `quant` 中配套的 TorchAO 和 TorchAO-Ascend，供 MXFP8、HIF8 和 W4A8 用例使用。CPU 镜像还安装 `ci-cpu` 组中的 Triton、Dist-MoE 和项目可选依赖 HyperParallel 和 FSDPTurbo。版本统一在 [pyproject.toml](../pyproject.toml) 声明，安装使用 `--no-deps` 跳过加速器运行时依赖。

在 GitCode 的 CPU 和 A2 双卡任务中，当 PR 修改了依赖声明或镜像尚未预装对应包时，[`ci/run-testlist.sh`](run-testlist.sh) 按 PR 声明的版本刷新测试依赖；版本未变化且包已就绪时直接复用镜像内环境。本地运行清单直接使用镜像中的依赖。

GitCode 的 A2 任务调用[安装脚本](../scripts/build-npu-wheels.sh) 的 `--ensure-torch-npu` 模式。校验官方 WHL 的 SHA-256 后安装。此步骤保留镜像中的 Triton。

### 本地验证 CPU

在宿主机执行，使用镜像内 `/opt/torchtitan-ascend` 的代码：

```bash
docker run --rm torchtitan-ascend:0.5.0-cpu-bookworm-py3.12 \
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
    torchtitan-ascend:0.5.0-cann9.3.0-weekly.20261216.01-910b-ubuntu22.04-py3.12 \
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
| `BATCH` | 每个 worker 单批条目数，必须为正整数。不可拆分的文件组可超过该值 | `250` |
| `JOBS` | 并发 pytest 进程数（每个进程使用独立冷编译缓存） | `cpu` / `a2-1card` 按可用核数自动选择（上限分别为 `8` / `6`），其余目标或传入 pytest 参数时为 `1` |
| `SHARD` | 分片编号 `INDEX/TOTAL`（正整数且 `INDEX <= TOTAL`） | `1/1` |
| `WORKDIR` | TorchTitan 测试工作目录 | `/opt/torchtitan` |
| `TESTLIST` | 自定义上游清单，相对路径以调用目录为准 | `ci/testlists/<target>.txt` |
| pytest 参数 | 透传给每次 pytest，例如 `--collect-only` | 无 |

`cpu` 和 `a2-1card` 会执行 `tests/torchtitan-ascend/unit_tests/` 下对应设备层的全部文件；`a2-2card` 和 `a2-8card` 仅筛选其中标记了 `@pytest.mark.multi_gpu` 的多卡用例，避免重复运行单卡编译用例。

清单忽略空行和注释。CPU 并行时先收集本仓用例，再按 pytest 节点分配。上游 CPU 清单中共用固定端口的测试和 A2 单卡测试按文件分组，分片、分配和分批时保持同组。添加共用固定端口的 CPU 测试时，在 [run_testlist.py](run_testlist.py) 的 `FIXED_PORT_FILES` 中登记。

并行 worker 只使用本次创建的编译缓存、pytest 缓存和临时目录，不更新本地 `--lf` 记录。需要保留重跑记录时从首轮开始使用 `JOBS=1`。命令行传入 pytest 参数或设置非空 `PYTEST_ADDOPTS` 时，脚本使用串行模式，显式指定 `JOBS>1` 会在安装前报错。每个来源和批次独立启动 pytest，共用同一输出文件的参数（如 `--junitxml`）只保留最后一次写入。需要单份报告时对目标用例直接执行一次 pytest。

### 查看 Actions 日志

- `START` 列出目标、并发数和分片。`RUN` 和 `DONE` 标明来源、worker 和批次，如 `ascend/w2/b1`。每 30 秒的 `LIVE` 显示已完成用例数和等待最久的 worker。逐例保留完整节点名和 pytest 状态，方便检索。
- `FAIL` 显示错误阶段和诊断，`REPRO` 给出在同一环境中复跑单例的命令。失败批次保留 pytest 原始输出，后续批次继续执行。CPU 预收集失败时停止本仓阶段。
- 末尾表格分列上游和本仓结果。收集期间跳过的模块和筛掉的用例单独统计。`ALL_SKIPPED` 表示该来源全部跳过，需核对跳过原因和设备条件。`multi_gpu` 只负责筛选，需要 `torchrun` 的用例仍需按用例要求启动。
- 任一批失败或整轮无匹配时返回 `1`，参数无效或清单缺失、为空时返回 `2`，其余返回 `0`。单个来源全部跳过时保留告警。仅收集时显示 `Collection Summary`。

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
docker run --rm -it -v "$PWD":/workspace/torchtitan-ascend torchtitan-ascend:0.5.0-cpu-bookworm-py3.12 bash
```

```bash
# A2
docker run --rm -it --network host --ipc host \
    --device=/dev/davinci{0..7} \
    --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
    -v "$PWD":/workspace/torchtitan-ascend \
    torchtitan-ascend:0.5.0-cann9.3.0-weekly.20261216.01-910b-ubuntu22.04-py3.12 bash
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

本项目采用 [BSD-3-Clause](../LICENSE)。第三方代码来源及版权归属见[第三方软件声明](../Third_Party_Open_Source_Software_Notice)。
