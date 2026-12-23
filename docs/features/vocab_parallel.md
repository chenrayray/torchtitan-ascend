# 词表并行与 Host 词表

本接入通过 FSDPTurbo 的 VP 将选中的模型内部 Ngram Embedding 按词表行分片。TorchTitan 继续管理训练循环、普通参数的 FSDP、学习率调度和 checkpoint；Turbo 管理词表分片、查表通信以及 Host 词表的稀疏更新。

VP 只改变词表的存储和查表执行方式。Ngram 的哈希、历史 token、分桶、投影和门控仍由模型定义；给普通 token Embedding 开启 VP，不代表模型已经具备 Ngram 功能。

## 配置入口

在原有 recipe 中调用 [`apply_vocab_parallel`](../../torchtitan_ascend/overrides/vocab_parallel/parallelize.py)，返回的配置保留原有 Trainer 和 TrainingEngine。使用旧版 `AscendVocabParallelTrainer.Config` 的试用配方需要改用此入口。下面以已经声明查表输入、输出布局的 Hy4 配置 `config` 为例。

```python
from fsdp_turbo.fsdp_turbo_config import FSDPPlanConfig, VPPlanConfig
from torchtitan_ascend.overrides.vocab_parallel import apply_vocab_parallel

config = apply_vocab_parallel(
    config,
    vocab_parallel_size=2,
    vp_plan=VPPlanConfig(
        apply_modules=["layers.{*}.engram_layer.multi_head_embedding.embedding"]
    ),
    vocab_fsdp_plan=FSDPPlanConfig(
        param_dtype=config.training.mixed_precision_param,
        reduce_dtype=config.training.mixed_precision_reduce,
    ),
)
```

| 字段 | 含义 |
|---|---|
| `vocab_parallel_size` | 一张词表分到多少个 VP rank，必须大于 1 且整除训练 world size。 |
| `vp_plan` | Turbo 的 `VPPlanConfig`；`apply_modules` 选择 Embedding 配置，`host_by_cpu` 选择 Host 存储。 |
| `vocab_fsdp_plan` | Turbo 的 `FSDPPlanConfig`；用于词表的精度及原生 V-FSDP 处理，不替换普通参数的 Titan FSDP。 |

`apply_modules` 沿用 Turbo 的模块名匹配规则，目标应为模型内部的原生 `Embedding.Config`。模型的配置字段名须与实际模块名对应，例如 Hy4 Engram 的 `layers.{*}.engram_layer.multi_head_embedding.embedding`。未命中或目标已经选择其他 Embedding 实现时明确报错。Decoder 的 `tok_embeddings` 有上游独立的 FSDP 装配流程，当前不作为 VP 目标。

当前 `apply_vfsdp_modules` 可以省略（默认 `None`），显式设置时须与 `apply_modules` 相同。词表要求原生 FSDP，并且不配置 `hook_modules`。Host 路径使用计划中的输出精度。Device 路径同时复用原生 V-FSDP 的混合精度与副本同步。

模型配方负责声明查表的输入和输出布局。例如 Hy4 Engram 沿用模型的 batch 和序列布局，Engram 的头和向量维度保持本地。配方只标记目标表。TorchTitan 在应用 override 时检测同一张表或其父模块的替换冲突。

设置 `vp_plan.host_by_cpu=True` 时，配方保留原有 `Optim` 实现，在优化器子树中仅对 `optim.gradient_clipper` 注册 override。模型物化后，构建优化器时将同一份行梯度映射交给 SparseAdam 和联合裁剪器。学习率调度和只匹配普通参数的优化器 override 可以同时生效。若改动的参数组也包含 Host 词表，须保留原生 Adam 或 AdamW 配置类型。

Host 权重继承首个匹配的 Adam 或 AdamW 参数组的 `lr`、`betas` 和 `eps`。普通参数和 Host 权重命中同一组时，框架自动拆分，`weight_decay` 只作用于普通参数。如需单独调整词表的学习率，沿用 Titan 的参数组规则，将匹配词表的组放在通用组之前。只含 Host 权重的组须设置 `weight_decay=0`。

Device VP 使用 `host_by_cpu=False` 和原有优化器配置。`prefetch` 和 `prefetch_split` 仅适用于 Host VP。要让查表与其他计算重叠，模型还需提前发起预取。

## 并行布局与生命周期

worker 绑定 NPU 并初始化默认进程组后，第一张目标表在 `_parallelize()` 中创建同一并行上下文内共享的 `(vdp, vfsdp, vp)` mesh，形状为 `(world_size // vocab_parallel_size, 1, vocab_parallel_size)`，命名与 Turbo、FSDPTraining 保持一致。当前不提供独立的 V-FSDP 分片度选项；`vfsdp` 轴固定为 1，其余 rank 作为 VDP 副本。

Device VP 沿用 Titan 默认进程组。Host VP 在配方的 `build()` 阶段调用 Titan 的 `init_distributed(enable_cpu_backend=True)`，让 Turbo 创建的 CPU 副本组能用 Gloo 规约稀疏梯度。外部预建的默认组需同时提供 `cpu:gloo,npu:hccl`。两种模式均由原配方的 Trainer 和 Engine 执行训练。

每个选中的 Embedding 复用 Turbo 的 `vocab_parallelize_modules` 和 `vocab_fully_shard_modules`。Host 路径使用 Turbo 创建的 CPU mesh，保持相同 rank 布局；不另外定义 CPU mesh 命名或分片规则。词表拥有独立的参数归属边界，祖先 Titan FSDP 不会再次接管它。

词表 DTensor 记录模型的原始逻辑形状。词表行数不能整除 VP 度时，最后的分片按实际行数保存。Device VP 支持模型自身的 `padding_idx`，这个配置指的是词表中一个已有的 token ID。Host VP 要求词表权重可训练且 `padding_idx=None`。

外部 VP 通信和 autograd 函数作为不透明计算区域执行，外围仍通过 Titan 的 `local_map` 检查声明的输入、输出布局。SPMD 检查不分析 Turbo 内部通信，内部正确性由真实多卡对照验证。当前按 Embedding 调用装配入口，因此多个 Host 表会分别创建 CPU mesh；未引入全局 mesh 缓存。

```mermaid
flowchart TD
    A[Recipe 选择 VP 配置] --> B[Titan 绑定设备并初始化分布式环境]
    B --> C[Embedding 创建或复用词表 mesh]
    C --> D[Turbo 执行词表分片与查表通信]
    D --> E[Titan 分片普通参数并物化模型]
    E --> F[Optim 为普通参数和 Host 表分组]
    F --> G[Titan 训练与 checkpoint 流程]
    G --> H[完成保存并释放资源]
```

Titan 通过全局有效 token 数归一化 loss，并在其 FSDP 路径中关闭额外的梯度平均。因此本接入将词表 `gradient_divide_factor` 明确设为 1；不能直接使用其他训练框架的 world size 除数，否则词表梯度会被再次缩小。显式传入其他除数会报错，Turbo 的独立使用默认值不受影响。

## Host 更新与 checkpoint

Host 权重保留在 CPU，前向只传输需要的行；反向写入模块持有的 `VocabRowGrad`，不生成完整词表的稠密 `weight.grad`。优化器复用 Turbo `VocabSparseAdam`，只更新命中的行。

- 包含 Host 参数的 Adam 或 AdamW 参数组要求 `moment_dtype="parameter"`。Host 词表由 SparseAdam 更新，且不使用权重衰减。
- 参数组的 `lr` 必须为非负有限值，两个 `betas` 均在 `[0, 1)` 内，`eps` 必须为正有限值。即使将 `lr` 设为 0，`eps=0` 也可能让命中行中梯度为零的分量发生除零。
- 普通参数继续使用原生 first-match 规则、原优化器和原学习率；Host 分组与普通分组共享 Titan 学习率调度入口。
- 最后一次反向后，Turbo 启动 VDP 行梯度同步。普通参数和专家参数按各自的 DTensor mesh 统计范数。Turbo 将同一个 VP 组内多张表的范数统计量合并规约，空分片仍参与。合并顺序可能改变浮点舍入。
- 普通梯度和稀疏梯度共用一个全局 L2 裁剪系数。`max_norm=0` 会将有限梯度裁剪到零。SparseAdam 直接复用已同步并裁剪的行梯度。
- 保存时由 Turbo SparseAdam 准备一阶和二阶动量分片。新建优化器直接加载时，先建立动量分片，再由 Titan 按参数全名恢复状态。准备这些分片不会生成整表梯度或推进优化器步数。

每步通过 SparseAdam 的 `zero_grad()` 清理稀疏行。反向中断时，优化器被回收或 Python 正常退出时会同步设备并清理剩余行。长驻进程中，`Trainer.close()` 不保证立即回收仍被引用的优化器。

旧 checkpoint 的兼容性取决于原始布局。模型权重转换、优化器恢复和数据进度恢复需按实际布局分别验证。

## 依赖与当前约束

基础环境按 [INSTALL](../../INSTALL.md) 准备。FSDPTurbo 是显式选择本特性时需要的可选依赖。所用版本须支持当前 PyTorch 版本下的原生 FSDP 策略。Host VP 还需要包含 [FSDPTurbo #651](https://gitcode.com/Ascend/FSDPTurbo/pull/651) 的 `add_vocab_grad_norm_stat`、`VocabRowGrad.scale` 和 `VocabSparseAdam` 梯度复用逻辑的版本。启用异步回传或分段预取时，还需支持设备原生流。

当前要求 `TP=CP=PP=1`，EP 由模型配方和 TorchTitan 配置，关闭 Titan CPU offload、模型局部编译、训练图执行和优化器 CUDA graph。不支持 EMA、validator、SDC replay 和 seed checkpoint 创建。

Host VP 需要原生 `OptimizersContainer.Config` 和默认 `GradientClipper.Config` 作为输入。请勿同时替换整个 `optim`、优化器容器或同一裁剪器。两次独立裁剪无法保证所有参数使用同一个全局范数。

CPU 回归检查配置、优化器路由、裁剪公式、命中行更新以及优化器动量的保存与恢复。多卡查表、跨 rank 通信和训练续跑需要单独验证。Ngram 模型接入还须检查实际表名、索引范围、padding、历史 token 边界和 checkpoint 语义。

## 验证入口

安装所需 Turbo、TorchTitan 及本仓依赖后，CPU 检查可单独运行：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest --noconftest \
    tests/torchtitan-ascend/unit_tests/cpu/overrides/test_vocab_parallel.py \
    tests/torchtitan-ascend/unit_tests/cpu/overrides/test_host_vocab_optimizer.py -q
```
