# Op Replay 与 SwapCore

本接入在 TorchTitan 的重计算边界内选择算子输出进行回放，并通过 SwapCore 管理缓存和设备与主机之间的交换。训练循环、优化器调度和 FSDP 仍由 TorchTitan 负责。

## 原生配置与生命周期

配方需显式选择 [`TurboOpReplayTrainer.Config`](../../torchtitan_ascend/overrides/memory/op_replay_training.py)，并组合以下配置：

| 配置 | 作用 |
|---|---|
| `recompute_plan` | Turbo 的 `RecomputePlanConfig`，直接传入 checkpoint 模块或方法模式。 |
| `op_replay_scopes` | Turbo 的 `OpReplayScopeConfig` 对象组成的 tuple；空 tuple 表示不启用回放。 |
| `swap_plan` | 配置共享缓存的容量、预取和主机内存资源；它不是启用回放的开关。 |

`activation_remat` 必须为 `None`，表示不叠加 TorchTitan 原有的重计算策略。打印配置时，应查看上述计划和 scope 字段；Engine 在构造模型时才生成带缓存回调的 remat 适配对象。

[`TurboOpReplayRematConfig`](../../torchtitan_ascend/overrides/memory/op_replay_checkpoint.py) 通过上游 `ActivationRematConfig.apply()` 时机安装回放 scope 和 checkpoint，随后继续上游模型分片流程。Engine 持有共享缓存，在优化器步末结算，并在关闭时等待设备操作后释放主机资源。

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
- Checkpoint 模块或方法目标未命中时，保留 Turbo 原生错误，不在本仓另做过滤。
- 同一个模块匹配多条 scope 时，列表中第一条优先；父子模块各有 scope 时，运行中最内层生效。
- 特定模块的例外应放在通配 scope 前；也可以让全局 scope 覆盖 checkpoint block，例外 scope 覆盖其子模块。

例如，先让 `recompute_plan.apply_modules` 覆盖 `layers.{0-6}`；再让一个 scope 覆盖这些 block，显式回放 varlen attention，并为 `layers.3.attention` 设置 `cache_ops=[]`，即可保留该 attention 的重算。两个 scope 位于不同层级，不依赖同一模块的重复覆盖。

## 依赖与初始化

- 基础环境按 [INSTALL](../../INSTALL.md) 准备；FSDPTurbo 是显式选择本特性时才需要的可选依赖。
- 使用 FSDPTurbo 主仓 `main` 上包含 [提交 `c483b05`](https://gitcode.com/Ascend/FSDPTurbo/commit/c483b053b1adcc34cd08db2c1b75e579604fc368) 的版本。
- 每个训练进程加载 NPU 后端后，在训练组件首次使用 Turbo 设备接口前，由启动代码调用 `set_accelerator_compatible(torch.npu)`。
- 当前标准 `torchtitan_ascend.train` 入口不会自动安装 Turbo 设备代理；安装 Turbo 包本身也不完成这一步初始化。

## 运行约束

- 当前接入要求 NPU 和稠密模型；不支持 MoE。
- 要求 `TP=CP=EP=PP=1`，并关闭模型局部编译：`model.local_compile_regions` 为空。
- 要求 `training.disable_cuda_graphs=True`、`optim.enable_cuda_graph=False`；不叠加 `torch_remat` 的 saved-tensor hooks。
- 当前不支持 validator、SDC replay、分布式 MoE runtime 和 seed checkpoint 创建；对应配置须关闭。
- 有回放 scope 时，Turbo 会拒绝嵌套的模块 checkpoint；方法目标仅提供警告，使用时须自行避免嵌套。模块和方法模式直接由 Turbo 解释。
- 当前只交换回放输出，未接入 checkpoint 输入交换，`recompute_plan.swap_inputs=True` 会明确报错。

## 算子支持范围

回放会跳过所选算子的再次执行。为保持当前接入的通信、副作用和别名语义，装配阶段拒绝以下回放目标：

- 已识别的通信 collective 算子。
- 会原地修改输入的 mutable 算子。
- 返回值带别名关系的算子。

Turbo 自身的算子解析、默认白名单和内置忽略集合由库处理。原生 scope 类型并不自动运行整个 Turbo 训练配置的校验，本接入只补充布尔 RNG 选项、公开量化器注册表、公开块大小集合及上述算子支持边界的必要检查。

这些限制描述本接入当前支持的范围。其他回放实现可能采用不同的别名或副作用处理方式，不能据此推断其行为；不应通过删除校验来宣称支持新增算子类别。

## 验证范围

CPU 回归检查原生参数透传、装配和生命周期契约；真实回放、异步交换和释放仍需 NPU 集成验证。单卡短程功能结果不等于多卡通信、数值、性能或长期收敛验收。
