# 测试指南

## 测试环境

在仓库根目录执行以下命令。选择 CPU 或 NPU 环境，安装依赖后按[贡献指南](../CONTRIBUTING.md#运行测试)运行测试。

### CPU

使用 [uv](https://docs.astral.sh/uv/getting-started/installation/) 创建独立的 Python 3.12 环境。

```bash
uv venv --python 3.12 .venv-cpu
source .venv-cpu/bin/activate
uv pip install -c constraints.txt --override overrides.txt \
    --index-url https://download.pytorch.org/whl/cpu torch torchvision
uv pip install -c constraints.txt --override overrides.txt \
    --group cpu -e '.[hyper-parallel]' -r requirements-dev.txt
# 词表并行测试使用与 CI 相同的 FSDPTurbo，跳过设备运行时依赖。
uv pip install -c constraints.txt --override overrides.txt --no-deps \
    -r pyproject.toml --extra fsdpturbo --excludes requirements.txt
```

### NPU

按[安装指南](../INSTALL.md#在已有-cann-环境中安装)安装 TorchTitan-Ascend，在同一环境中安装开发依赖。

```bash
uv pip install -c constraints.txt --override overrides.txt -r requirements-dev.txt
```

## 目录总览

`tests/torchtitan/` 存放本仓修改过的上游测试。CI 将这些文件复制到 TorchTitan 源码目录（`/opt/torchtitan`）后运行。`tests/torchtitan-ascend/` 存放本仓新增测试，CI 直接从本仓收集这些用例。测试环境与验证要求见[开发规范](../AGENTS.md)。

pytest 在 [conftest.py](conftest.py) 中调用 `setup()`。上游多卡测试通过 `spawn` 启动的子进程不执行 `conftest.py`，由 [GPU 测试包](torchtitan/unit_tests/gpu/__init__.py) 在导入时调用 `setup()`。

```
tests/
├── conftest.py            # 收集前统一执行 setup()，CI 也将此文件复制到上游 tests/ 目录
├── assets/                # 安装时从 TorchTitan 获取的样例数据和 tokenizer
├── integration_tests/     # 安装时从 TorchTitan 获取的示例配方
├── torchtitan/            # 与上游同路径测试的本仓修改版，内部路径镜像上游 tests/ 相对路径；
│                          # CI 将这些文件复制到上游 tests/ 目录
│   ├── integration_tests/
│   └── unit_tests/
│       ├── cpu/
│       └── gpu/
└── torchtitan-ascend/     # 本仓新增测试（上游没有对应路径），CI 直接从本仓收集，不复制
    ├── assets/            # 测试数据资源（loss 对照记录等），按本仓相对路径引用
    ├── integration_tests/ # NPU 集成训练用例
    └── unit_tests/
        ├── cpu/           # 纯 CPU 可执行
        └── gpu/           # 需要 NPU 硬件
```

## 规则一：按上游路径归位

按 CI 使用的上游测试目录 `/opt/torchtitan/tests/` 确定文件位置。

| 情况 | 位置 | 示例 |
| --- | --- | --- |
| 修改/重写上游已有测试 | `tests/torchtitan/<上游相对路径>` | 上游 `tests/unit_tests/cpu/models/common/test_dist_moe.py` 的修改版放 `tests/torchtitan/unit_tests/cpu/models/common/test_dist_moe.py` |
| 新增测试（上游无此路径） | `tests/torchtitan-ascend/` | `tests/torchtitan-ascend/unit_tests/gpu/distributed/test_collective_wait.py` |

与上游同路径的文件只存放有实际修改的版本；与上游完全一致的文件不要放入 `tests/torchtitan/`，CI 直接运行上游版本。合并上游改动时不要依赖 git 的 rename 判断，逐文件核对实际内容后归位。

## 规则二：新增测试按执行设备分

`tests/torchtitan-ascend/` 内：

- `unit_tests/cpu/`：能在未安装 `torch_npu` 的环境独立执行——配置解析、纯逻辑、注入 fake 模块的 mock 测试、参考计算。
- `unit_tests/gpu/`：需要 `torch_npu` 可导入——真实 NPU 路径、monkeypatch `torch_npu` 算子的契约测试、`pytest.mark.npu`、HCCL 进程组、torchrun 多卡。
- `integration_tests/`：NPU 集成训练（真实训练入口、多卡/多节点组合）。
- `assets/`：测试数据资源。

同一文件内混有两类用例时拆成两个文件：CPU 可独立执行的用例保留原文件名放 `unit_tests/cpu/`，其余放 `unit_tests/gpu/` 并在文件名中加 `npu`（如 `test_npu_rotary_mul.py`）。

## 规则三：子目录与源码结构一一对应

`tests/{torchtitan,torchtitan-ascend}/unit_tests/{cpu,gpu}/` 下的子目录与源码结构一一对应，按被测代码所在的源码模块归组，沿用目录内既有命名：

- `models/<模型名>/`：对应 `torchtitan_ascend/models/<模型名>/` 等模型源码（如 `kimi_k3_1/`、`deepseek_v4_1/`）；`models/common/` 对应跨模型共享组件。
- `experiments/<实验名>/`：对应 `torchtitan_ascend/experiments/<实验名>/` 下的实验，如 `qwen4_sft/`。
- `distributed/`：对应 `torchtitan/distributed/` 及本仓并行适配（含 `flex_shard/` 等子域）。
- `components/`、`config/`、`overrides/`、`recipes/`、`observability/`：分别对应上游 `torchtitan/` 同名模块与本仓 `torchtitan_ascend/overrides/`、`torchtitan_ascend_recipes/` 等源码位置。
- 无明确源码模块归属时才放 `unit_tests/<设备>/` 根；建议新文件优先归入对应源码模块子目录。

## CI 测试清单登记

CI 通过 `ci/run-testlist.sh` 执行用例，两类来源的收集方式不同：

- CI 将 `tests/torchtitan/` 下的文件复制到上游 `tests/` 目录，清单填写相对于上游仓库根目录（`/opt/torchtitan`）的路径。

  ```
  本仓路径 tests/torchtitan/unit_tests/cpu/models/common/test_dist_moe.py
  清单条目 tests/unit_tests/cpu/models/common/test_dist_moe.py
  ```

- `tests/torchtitan-ascend/` 本仓新增用例：**无需登记清单**，CI 直接从本仓收集目标设备对应的单元测试（多卡 NPU 用例需标记 `@pytest.mark.multi_gpu`，以便双卡和八卡目标按标记筛选）。

查看 [CI 清单脚本参数与结果](../ci/OVERVIEW.zh.md#脚本参数与结果)了解并行分组、重跑和 Actions 日志。需要 `torchrun` 的用例按用例要求单独启动。核对本仓实际执行数量及 `ALL_SKIPPED` 提示。

修改 `tests/torchtitan/` 适配用例的登记时同步清理失效条目；提交前用 `python -m py_compile` 检查，CPU 用例本地跑通后再登记。

## 与上游同名文件的处理

- `tests/torchtitan/` 中的文件复制到上游后覆盖原版，原版用例不再执行，清单中指向上游原版类名的条目需同步删除或改为整文件条目。
- 本仓专属测试即使测的是同一组件，也要放入 `tests/torchtitan-ascend/` 并用不同文件名区分（如 `test_npu_profiler.py`、`test_npu_rmsnorm.py`），不要占用上游镜像路径；改名后原版不再被覆盖。

测试专用 recipe 配置放 `torchtitan_ascend_recipes/tests/models/`（见 AGENTS.md），不进 `tests/`。
