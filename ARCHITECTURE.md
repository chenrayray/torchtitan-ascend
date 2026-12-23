# 架构

`torchtitan-ascend` 通过 TorchTitan 的配置、组件 override 和正式扩展接口提供 Ascend NPU 适配。TorchTitan 拥有训练流程；本仓维护必要的设备实现和接入逻辑；通用 kernel 由对应算子库维护。

本文说明代码组织、三层正交配置接缝、依赖方向与可执行门禁。

## 代码组织

核心适配代码位于 `torchtitan_ascend/`，配方位于 `torchtitan_ascend_recipes/`，按修改职责查找入口并阅读对应目录的局部 `AGENTS.md`：

```text
torchtitan_ascend/
├── train.py       # 初始化后调用上游训练入口
├── _setup.py      # 显式安装后端注册与获准的运行时补丁
├── device.py      # 统一获取设备型号、缓存和检查硬件要求（get_device_name / require_device）
├── config/        # 辅助生成 override 目标与启用配置（add_override / swap_override）
├── models/        # 上游基线尚未提供的模型语义与模型级拓扑扩展（见 models/AGENTS.md）
├── overrides/     # NPU 算子与组件 override 适配（见 overrides/AGENTS.md）
├── extensions/    # 经批准的可选外部并行框架桥接（如 hyper_parallel）
├── experiments/   # 实验性训练栈（rl、graph_trainer、torchft，见 experiments/AGENTS.md）
└── patches/       # 后端注册与受限的运行时补丁（见 patches/AGENTS.md 与 patches/README.md）
torchtitan_ascend_recipes/
├── models/        # 公开模型训练配方与 apply_<功能> 组装入口（见 torchtitan_ascend_recipes/AGENTS.md）
├── rl/            # 实验性强化学习配方（配套 experiments/rl/）
├── graph_trainer/ # 实验性整图编译配方（配套 experiments/graph_trainer/）
└── torchft/       # 实验性容错训练配方（配套 experiments/torchft/）
pre-commit/        # 许可证与架构分层/补丁隔离静态检查（check_architecture.py）
fixes/             # 按维护策略保存依赖源码补丁
tests/             # 配置、算子、模型及训练集成验证
```

本仓实现依赖 TorchTitan 的接口，上游代码不依赖本仓的具体实现。模块间的单向依赖、AST 架构规则与私有补丁隔离由 [`pre-commit/check_architecture.py`](pre-commit/check_architecture.py) 自动检查；存量豁免项只减不增。

## 三层正交配置接缝

配置改写严格按职责走以下三道正交接缝，禁止在 `models/` 或 `overrides/` 编写接收 `Trainer.Config` 的手工改树函数：

| 层次 | 唯一合法机制 | 输入与输出类型 | 职责边界 |
| --- | --- | --- | --- |
| 模型拓扑层（`torchtitan_ascend/models/`） | `ModelConfigTransform` 子类 | `Model.Config -> Model.Config` | 仅替换模型组件拓扑（如 `CP=1` 到 `CP>1` 模型组件），不读写 `Trainer.Config`，不感知或导入 `overrides/`。 |
| 硬件后端层（`torchtitan_ascend/overrides/`） | `@override` 工厂 + `derive(...)` | `Component.Config -> AscendComponent.Config` | 将模型组件配置派生为 NPU 实现（保持 `Ascend<ModelClass>` 一一对应），兼容基类与并行子类，不维护半融合子类矩阵。 |
| 训练配方层（`torchtitan_ascend_recipes/`） | `<model>_<flavor>_npu` 与 `apply_<feature>` | `Trainer.Config` 组装与派生 | 唯一持有 `Trainer.Config` 的层：校验并行度与 `loss.num_chunks` 对齐、调用 `apply_transforms`、通过 `add_override` / `swap_override` 登记后端，并隔离浅拷贝边界。 |

## 设计原则

1. **优先复用上游实现。** 模型、训练循环、优化器和 checkpoint 优先使用 TorchTitan 已有实现。需要适配 NPU 时，先使用上游配置、注册或 override 接口；需要继承时，只抽取并重写窄钩子方法（如 `_prepare_qkv`），禁止复制整段 `forward` 或独立 `Trainer`。缺少扩展接口时优先补齐上游。

2. **配方只修改自己的配置。** recipe 负责选择模型、参数和 NPU 实现，不修改上游全局函数或类，也不初始化设备或通信。修改嵌套配置或 `override.imports` 前须拷贝隔离，不污染其他配方；父级 override 接管整个子树时在内部完成子模块组合，不让调用者依赖隐藏顺序。

3. **选中 NPU 实现就执行该实现。** 用户选择 NPU override 后，不静默转到 CPU 或另一套 eager 参考实现。不满足输入条件或缺少可选依赖时明确报错；调用已配置的子模块（如 `Linear` 及其量化/高精度包装）时不绕过模块直接裸取 `.weight`。

4. **明确资源的创建与释放。** 新增通信 buffer、stream 等资源时，明确由哪个训练对象创建、持有并负责释放，其他模块只使用借用的资源。异步 checkpoint 仍在读取 buffer 时须等待保存结束再释放；初始化失败也要清理已取得的资源。

5. **区分正式扩展、实验特性与全局补丁。** 常规适配通过上游配置、override 或公开注册接口完成；实验性能力（RL、GraphTrainer、TorchFT）及其外部依赖（`vllm`、`monarch` 等）自包含于 `torchtitan_ascend/experiments/`，公开 `models/` 与 `overrides/` 不得反向依赖实验层或未声明的外部私有包。直接改写外部符号属于运行时补丁，须记录于 [`patches/README.md`](torchtitan_ascend/patches/README.md) 并遵守[补丁准入与退出](docs/maintenance.md#补丁准入与退出)。

6. **导入期零副作用与构造期硬件检查。** 包导入、测试收集和 CPU 配置生成均不得触发 `torch_npu` 或可选算子扩展顶层加载，也不查询硬件状态。型号判断统一在组件 `__init__` 中调用 `torchtitan_ascend.device` 的 `require_device(...)` 或 `get_device_name()`，计算热路径不重复查询环境。

## 启动生命周期

1. 包的普通导入不加载设备运行时或启动训练资源；显式启动入口 `torchtitan_ascend.setup()` 安装公开注册和获准补丁，按需私有补丁（`patches/**/_*.py`）仅在对应特性启用函数中显式安装。
2. recipe 构造独立 `Trainer.Config`，沿用上游 `apply_transforms` 与 `apply_overrides` 确定组件实现，全程可在无 NPU 的纯 CPU 环境完成校验。
3. 上游绑定 worker 设备、初始化分布式环境，再构造需要设备或通信的对象并在 `__init__` 中完成型号校验与可选算子延迟加载。
4. 模型、参数和并行布局就绪后建立优化器及 checkpoint 状态，随后进入上游训练流程。
5. 资源退出顺序由真实依赖决定：先完成异步读写，再释放其引用的资源；初始化失败时也有清晰的清理或终止路径。

开发约定见 [AGENTS.md](AGENTS.md)，验证与提交步骤见 [CONTRIBUTING.md](CONTRIBUTING.md)，合入条件见[维护策略](docs/maintenance.md#合入条件)。
