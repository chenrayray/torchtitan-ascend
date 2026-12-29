# Op Replay 与 SwapCore

本接入在 TorchTitan 的重计算边界内选择算子输出进行回放，并通过 SwapCore 管理缓存和设备与主机之间的交换。训练循环、优化器调度和 FSDP 仍由 TorchTitan 负责。

## 原生配置与生命周期

配方通过 [`apply_op_replay`](../../torchtitan_ascend_recipes/models/op_replay.py) 扩展已选的 Trainer，保留模型自己的配置、Engine 和优化器。原来使用 `derive(config, TurboOpReplayTrainer.Config, ...)` 的配方改为调用此函数，仍可传入以下参数。

| 配置 | 作用 |
|---|---|
| `recompute_plan` | Turbo 的 `RecomputePlanConfig`，直接传入 checkpoint 模块或方法模式。 |
| `op_replay_scopes` | Turbo 的 `OpReplayScopeConfig` 对象组成的 tuple；空 tuple 表示不启用回放。 |
| `swap_plan` | 配置共享缓存的容量、预取和主机内存资源；它不是启用回放的开关。 |

调用前先显式关闭原有的 `activation_remat`。下例对含有 `layers.1.attention` 的模型做整层重计算，只在注意力模块中回放指定算子。目标模块需实际调用所选算子。

```python
from dataclasses import replace

from fsdp_turbo.memory.op_replay.op_replay import OpReplayScopeConfig
from fsdp_turbo.memory.recompute.recompute import RecomputePlanConfig
from torchtitan_ascend_recipes.models.op_replay import apply_op_replay

config = apply_op_replay(
    replace(config, activation_remat=None),
    recompute_plan=RecomputePlanConfig(apply_modules=["layers.1"]),
    op_replay_scopes=(
        OpReplayScopeConfig(
            name="attention",
            apply_modules=["layers.1.attention"],
            cache_ops=["torchtitan_ascend.varlen_attention.default"],
        ),
    ),
)
```

每次构建 Trainer 都有独立的运行状态。[`TurboOpReplayRematConfig`](../../torchtitan_ascend/overrides/memory/op_replay_checkpoint.py) 在上游 `ActivationRematConfig.apply()` 阶段按完整模型路径安装 scope 和 checkpoint，随后继续上游模型分片流程。多模态模型的视觉编码器须带上完整路径，例如 `vision_encoder.layers.0`。

有回放缓存时，在原优化器容器上注册 `register_step_post_hook`。每次参数更新后结算一次缓存，梯度累积期间不会提前清空。关闭 Trainer 时移除该 hook，等待设备拷贝完成后释放主机资源。构建中途失败也会清理已分配的缓存。

配置对象直接交给 Turbo；本仓不再展开全局规则、合并模块规则或提供 `exclude_patterns`。需要排除模块时，在 recipe 中生成实际需要的 `apply_modules` 列表，或使用 Turbo 的数字范围模式。

`op_replay_scopes` 为空时只安装重计算，不创建回放缓存。非空的有序 scope 序列按 Turbo 的接口要求提供共享缓存，包括其中存在空白名单或未命中模式的情况。

## Scope 参数

一个 scope 定义一组模块中的回放规则。`recompute_plan.apply_modules` 选择 checkpoint 的重算边界；scope 的 `apply_modules` 标记哪些模块运行时采用该规则，只有位于 checkpoint 覆盖内才会生效。

`save_rng`、`quantizer` 和 `fp8_block_size` 直接使用 Turbo 原生字段，没有额外的选项继承层。

| 字段 | 含义 |
|---|---|
| `name` | 用于日志的 scope 标签，不决定模块匹配或优先级。 |
| `apply_modules` | 标记回放区域的模块模式；不负责创建 checkpoint。 |
| `cache_ops=None` | 使用 Turbo 当前的内置默认白名单；本仓不复制该名单。 |
| `cache_ops=[]` | 该 scope 不缓存算子，可遮蔽祖先 scope；不等于删除这个 scope。 |
| `cache_ops=[...]` | 只缓存显式指定的算子，错误算子名仍报错。 |
| `save_rng=True` | 保存缓存算子的前向执行后 RNG 状态，并在回放时恢复；不是 checkpoint 自身的 RNG 保存开关。 |
| `quantizer=None` | 不量化缓存；支持的量化器名称由 Turbo 的公开注册表决定。 |
| `fp8_block_size` | FP8 缓存量化的列块大小，默认值和支持集合由 Turbo 定义；非 FP8 配置须保留默认值。 |

只有确认缓存算子不消耗需要保留的随机状态时，才应关闭 `save_rng`。回放随机算子却不恢复其执行后状态，可能使后续随机操作与原前向不一致。

`int8_pertoken` 和 `fp8_blockwise` 属于有损缓存。启用后应单独约定输出、梯度和训练质量的比较方法与容差；功能通过不能代替精度验收。张量是否满足量化条件及不满足条件时的处理，沿用 Turbo 的实现。

当前 Turbo 默认白名单不包含 `torchtitan_ascend.varlen_attention.default`。使用本仓 varlen attention 时，应显式配置该算子；不能仅凭 `cache_ops=None` 推断它已经命中回放。

## 匹配与优先级

- Scope 模式未命中或位于 checkpoint 覆盖外时，沿用 Turbo 的未生效行为，本仓不再额外报错。
- Checkpoint 模块或方法目标必须命中。流水线并行时，每个 stage 只安装自己的目标。所有本地 stage 构建完后，沿用 TorchTitan 的 PP 组检查每条规则，所有 stage 都未命中才报错。例如只有第一个 stage 持有 `layers.0` 时，其他 stage 跳过该目标。
- 同一个模块匹配多条 scope 时，列表中第一条优先；父子模块各有 scope 时，运行中最内层生效。
- 特定模块的例外应放在通配 scope 前；也可以让全局 scope 覆盖 checkpoint block，例外 scope 覆盖其子模块。

例如，先让 `recompute_plan.apply_modules` 覆盖 `layers.{0-6}`；再让一个 scope 覆盖这些 block，显式回放 varlen attention，并为 `layers.3.attention` 设置 `cache_ops=[]`，即可保留该 attention 的重算。两个 scope 位于不同层级，不依赖同一模块的重复覆盖。

## 依赖与初始化

- 按[可选依赖](../../INSTALL.md#可选依赖)安装 FSDPTurbo。配置由 `torchtitan_ascend_recipes.models.op_replay` 组装。自定义配方引用旧的 `overrides.memory.op_replay_training` 时，请按上例更新导入路径。
- 标准训练入口在 worker 选择设备后，为启用回放的策略复用 [Turbo 设备初始化](../../torchtitan_ascend/patches/distributed/host_cpu_backend.py)，不请求额外的 Gloo 进程组。显式使用 NPU 后端，不触发 CUDA 迁移，无需在配方中额外调用。PP 各阶段按配方启用代理，即使本阶段没有命中目标。该代理影响同一进程后续使用的 `torch.accelerator`，关闭缓存不会卸载代理。仅重计算不会为此安装代理。

## 运行约束

- 当前接入要求 NPU。TorchTitan 本地 MoE 的 checkpoint 和回放 scope 都可以覆盖整层。保留的路由决策、辅助损失更新以及只在前向执行的专家计数不进入回放队列。该路径依赖 `torch_remat` 的内部接口 `_checkpoint_context_fn` 和 `_active_save_op`。
- Turbo 在每次 checkpoint 内按算子重载、调用顺序取回结果。自定义模块若还有只在前向执行的计算，应在模型侧明确保留这些计算，或把 scope 缩小到前向和重算调用顺序一致的子模块。
- TP、CP、EP 和 PP 由模型配方和 TorchTitan 配置。CP 需使用对应的并行注意力实现。跨 rank 通信位于重计算范围内时，建议显式设置 `recompute_plan.early_stop=False`，让各 rank 完整执行通信。分布式通信算子本身不能回放。并行组合和流水线调度需分别验证。
- 关闭模型局部编译，保持 `model.local_compile.regions` 为空。
- 要求 `training.disable_accelerator_graphs=True`、`optim.enable_accelerator_graph=False`。不叠加 `torch_remat` 的 saved-tensor hooks。
- 分布式 MoE 的运行时由原配方和 TorchTitan 管理。Op Replay 按实际执行的保留区域处理重算。若区域记录了反向所需的输入恢复方式，checkpoint 在输出处触发重算，先恢复输入再执行区域内部的反向。此处依赖 `torch_remat` 的内部接口 `_state`、`saved_input_recipes` 和 `_checkpoint_recompute_boundary`。
- 以 [MoonEP](../models/kimi_k3.md) 为例，整层重算时保留专家输出，通信和专家反向重算仍由 MoonEP 管理。只选择 Attention 模块时，仅为该子树配置重算区域名。选择方法时，区域名覆盖方法所属模块的子树。若后端仅凭区域名决定是否重算，方法外调用的专家也可能额外重算。其他后端的保留区域和通信顺序需单独验证。
- 当前不支持 validator、SDC replay 和 seed checkpoint 创建，对应配置须关闭。
- TorchTitan 模型上的 checkpoint 不能相互嵌套，包括仅重计算、未启用算子回放的情况。Turbo 在安装时检查父子模块重复覆盖，方法调用实际进入嵌套 checkpoint 时会报错。模块和方法模式直接由 Turbo 解释。
- 当前只交换回放输出，未接入 checkpoint 输入交换，`recompute_plan.swap_inputs=True` 会明确报错。

## 算子支持范围

回放会跳过所选算子的再次执行。为保持当前接入的通信、副作用和别名语义，装配阶段拒绝以下回放目标：

- 已识别的通信 collective 算子。
- 会原地修改输入的 mutable 算子。
- 返回值带别名关系的算子。

启用回放或显式传入交换计划时，在设备选定后使用 Turbo 的配置校验检查回放和交换参数。声明回放 scope 时必须提供非空的重计算目标。算子解析、默认白名单和内置忽略集合沿用 Turbo 实现，本仓额外检查上述算子限制。

这些限制描述本接入当前支持的范围。其他回放实现可能采用不同的别名或副作用处理方式，不能据此推断其行为；不应通过删除校验来宣称支持新增算子类别。

## 验证范围

CPU 回归检查原生参数透传、装配和生命周期契约；真实回放、异步交换和释放仍需 NPU 集成验证。单卡短程功能结果不等于多卡通信、数值、性能或长期收敛验收。
