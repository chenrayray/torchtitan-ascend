# 词表并行与 Host 词表

本接入通过 FSDPTurbo 的 VP 将模型层内部的 Ngram Embedding 按词表行分片。TorchTitan 继续管理训练循环、普通参数的 FSDP、学习率调度和 checkpoint；Turbo 管理词表分片、查表通信以及 Host 词表的稀疏更新。

VP 只改变词表的存储和查表执行方式。Ngram 的哈希、历史 token、分桶、投影和门控仍由模型定义；给普通 token Embedding 开启 VP，不代表模型已经具备 Ngram 功能。

## 配置入口

**已有配方请把 `apply_vocab_parallel` 的导入路径从 `torchtitan_ascend.overrides.vocab_parallel` 改为 `torchtitan_ascend_recipes.models.vocab_parallel`。** [配方辅助函数](../../torchtitan_ascend_recipes/models/vocab_parallel.py)接受原有的 Turbo 计划对象，也接受字典。使用字典时，配置阶段无需导入 Turbo 的设备相关模块。

以下示例从 [Hy4 调试配方](../../torchtitan_ascend_recipes/models/hy4_flash.py)派生 Host VP 配置。把 `host_by_cpu` 改为 `False` 即为 Device VP。两种方式都保留原有 `Trainer`、`TrainingEngine` 和 `Optim`，不修改 `base`。

```python
from torchtitan_ascend_recipes.models.hy4_flash import hy4_flash_debugmodel_npu
from torchtitan_ascend_recipes.models.vocab_parallel import apply_vocab_parallel

base = hy4_flash_debugmodel_npu()
config = apply_vocab_parallel(
    base,
    vocab_parallel_size=2,
    vp_plan={
        "host_by_cpu": True,
        "apply_modules": ["layers.{*}.engram_layer.multi_head_embedding.embedding"],
    },
    vocab_fsdp_plan={
        "param_dtype": base.training.mixed_precision_param,
        "reduce_dtype": base.training.mixed_precision_reduce,
    },
)
```

- `vocab_parallel_size` 须大于 1 且整除训练 world size。布局由模型提供。[Hy4 Engram](../../torchtitan_ascend/models/hy4_flash/sharding.py) 的索引形状为 `[tokens, heads]`，输出为 `[tokens, heads, dim]`，只有 token 维分片。
- 省略 `apply_modules` 时按模型顺序选择所有层内原生 `Embedding.Config`。指定时按 Turbo 模式顺序选择并去重，支持选取部分表。空列表、无匹配模式、专用 Embedding 子类和 Decoder 顶层 `tok_embeddings` 均会报错。`apply_vfsdp_modules` 设置时须与 `apply_modules` 一致。
- Host 配方先派生优化器容器，再由 TorchTitan 应用各普通参数组和学习率调度的 override。因此只匹配普通权重的 `npu_dist_muon` 可以保留。Host 参数组仍须使用原生 Adam 或 AdamW。
- 词表使用原生 FSDP，不配置 `hook_modules`。查表使用浮点精度，整数输出会切断词表梯度。Host 路径使用计划中的输出精度。Device 路径复用原生 V-FSDP 混合精度与副本同步。

### 直接选择组件

仅需覆盖全部层内原生表时，也可通过 `add_override` 或 `--override` 直接选择[组件](../../torchtitan_ascend/overrides/vocab_parallel/__init__.py)。以下参数可追加到 Hy4 配方的 `torchtitan_ascend.train` 启动命令。

```bash
--override 'torchtitan_ascend.overrides.vocab_parallel.vocab_sharded_embedding.npu_vocab_parallel_embedding={"vocab_parallel_size":2,"vp_plan":{"host_by_cpu":true},"vocab_fsdp_plan":{"param_dtype":"bfloat16","reduce_dtype":"float32"}}' \
--override torchtitan_ascend.overrides.vocab_parallel.host_vocab_optimizer.npu_host_vocab_optim \
--override torchtitan_ascend.overrides.vocab_parallel.host_vocab_optimizer.npu_host_vocab_clipper
```

Device VP 只传第一项并将 `host_by_cpu` 设为 `false`。JSON 开关须为布尔值。直接选择组件时，`npu_vocab_parallel_embedding` 按 `*.layers.*` 和确切的 `Embedding.Config` 类型匹配，显式启用但未命中表时在建组前报错。此入口不接受 `apply_modules` 和 `apply_vfsdp_modules`。

Host 的第二项会认领 `optim.optimizer`，第三项认领 `optim.gradient_clipper`。TorchTitan 拒绝直接同时替换父节点及其子节点。需要给普通参数组单独登记 override 或指定部分表时，使用上面的配方辅助函数。自行用 `add_override` 派生配方时，必须先隔离 `override`、`optim` 和模型子树，例如先执行 `config = deepcopy(base)`。

Host 权重继承首个匹配的 Adam 或 AdamW 参数组的 `lr`、`betas` 和 `eps`。普通参数和 Host 权重命中同一组时，框架自动拆分，`weight_decay` 只作用于普通参数。如需单独调整词表的学习率，沿用 Titan 的参数组规则，将匹配词表的组放在通用组之前。只含 Host 权重的组须设置 `weight_decay=0`。

Device VP 使用 `host_by_cpu=False` 和原有优化器配置。`prefetch` 和 `prefetch_split` 仅适用于 Host VP。要让查表与其他计算重叠，模型还需提前发起预取。

## 并行布局与生命周期

worker 绑定 NPU 并初始化默认进程组后才构造 Turbo 计划。第一张目标表在 `_parallelize()` 中创建同一并行上下文内共享的 `(vdp, vfsdp, vp)` mesh，形状为 `(world_size // vocab_parallel_size, 1, vocab_parallel_size)`，命名与 Turbo、FSDPTraining 保持一致。当前不提供独立的 V-FSDP 分片度选项；`vfsdp` 轴固定为 1，其余 rank 作为 VDP 副本。

Device VP 沿用 Titan 默认进程组。Host VP 由 [`host_cpu_backend.py`](../../torchtitan_ascend/patches/distributed/host_cpu_backend.py) 在 `TrainingEngine._initialize_distributed_runtime` 期间声明当前引擎的通信需求。[分布式初始化](../../torchtitan_ascend/patches/distributed/pipeline_parallel.py)仅对该引擎转发 `enable_cpu_backend=True`，使 Turbo 可以用 Gloo 规约稀疏梯度，全程保持 Titan CPU offload 配置不变。外部预建的默认组需同时提供 `cpu:gloo,npu:hccl`。两种模式均由原配方的 Trainer 和 Engine 执行训练。

每个选中的 Embedding 复用 Turbo 的 `vocab_parallelize_modules` 和 `vocab_fully_shard_modules`。Host 路径使用 Turbo 创建的 CPU mesh，保持相同 rank 布局；不另外定义 CPU mesh 命名或分片规则。词表拥有独立的参数归属边界，祖先 Titan FSDP 不会再次接管它。

词表 DTensor 记录模型的原始逻辑形状。词表行数不能整除 VP 度时，最后的分片按实际行数保存。Device VP 支持模型自身的 `padding_idx`，这个配置指的是词表中一个已有的 token ID。Host VP 要求词表权重可训练且 `padding_idx=None`。

外部 VP 通信和 autograd 函数作为不透明计算区域执行，外围仍通过 Titan 的 `local_map` 检查声明的输入、输出布局。SPMD 检查不分析 Turbo 内部通信，内部正确性由真实多卡对照验证。当前按 Embedding 调用装配入口，因此多个 Host 表会分别创建 CPU mesh；未引入全局 mesh 缓存。

```mermaid
flowchart TD
    A[Recipe 登记 VP 组件 Override] --> B[Trainer 应用 Override 并校验约束]
    B --> C[TrainingEngine 绑定设备并按需开启 cpu:gloo]
    C --> D[Embedding 创建或复用词表 mesh]
    D --> E[Turbo 执行词表分片与查表通信]
    E --> F[Titan 分片普通参数并物化模型]
    F --> G[Optim 为普通参数和 Host 表分组]
    G --> H[Titan 训练与 checkpoint 流程]
```

Titan 通过全局有效 token 数归一化 loss，并在其 FSDP 路径中关闭额外的梯度平均。因此本接入将词表 `gradient_divide_factor` 明确设为 1；不能直接使用其他训练框架的 world size 除数，否则词表梯度会被再次缩小。显式传入其他除数会报错，Turbo 的独立使用默认值不受影响。

## Host 更新与 checkpoint

Host 权重保留在 CPU，前向只传输需要的行；反向写入模块持有的 `VocabRowGrad`，不生成完整词表的稠密 `weight.grad`。优化器复用 Turbo `VocabSparseAdam`，只更新命中的行。

- 包含 Host 参数的 Adam 或 AdamW 参数组要求 `moment_dtype="parameter"`。Host 词表由 SparseAdam 更新，且不使用权重衰减。
- 参数组的 `lr` 必须为非负有限值，两个 `betas` 均在 `[0, 1)` 内，`eps` 必须为正有限值。即使将 `lr` 设为 0，`eps=0` 也可能让命中行中梯度为零的分量发生除零。
- 普通参数继续使用原生 first-match 规则、原优化器和原学习率；Host 分组与普通分组共享 Titan 学习率调度入口。
- 最后一次反向后，Turbo 启动 VDP 行梯度同步。普通参数和专家参数按各自的 DTensor mesh 统计范数。Turbo 将同一个 VP 组内多张表的范数统计量合并规约，空分片仍参与。合并顺序可能改变浮点舍入。
- 普通梯度和稀疏梯度共用一个全局 L2 裁剪系数。`max_norm=0` 会将有限梯度裁剪到零。SparseAdam 直接复用已同步并裁剪的行梯度。
- 保存时由 Turbo SparseAdam 准备一阶和二阶动量分片。新建优化器直接加载时，先建立动量分片，再由 Titan 按参数全名恢复状态。准备这些分片不会生成整表梯度或推进优化器步数。重复加载同一份 DCP 检查点时，Host 参数组保持原有的字段集合。

每步通过 SparseAdam 的 `zero_grad()` 清理稀疏行。反向中断时，优化器被回收或 Python 正常退出时会同步设备并清理剩余行。长驻进程中，`Trainer.close()` 不保证立即回收仍被引用的优化器。

旧 checkpoint 的兼容性取决于原始布局。模型权重转换、优化器恢复和数据进度恢复需按实际布局分别验证。

## 依赖与当前约束

基础环境按 [INSTALL](../../INSTALL.md) 准备。FSDPTurbo 是显式选择本特性时需要的可选依赖。安装 `.[fsdpturbo]` 即可使用项目锁定的版本，已包含 [FSDPTurbo #651](https://gitcode.com/Ascend/FSDPTurbo/pull/651) 的 `add_vocab_grad_norm_stat`、`VocabRowGrad.scale` 和 `VocabSparseAdam` 梯度复用逻辑。Host VP 在引擎绑定 NPU 后调用 Turbo 的 `set_accelerator_compatible(torch.npu)`，以支持异步回传和分段预取使用的设备流。该代理在当前进程内持续生效，不会启用 CUDA 迁移。

当前要求 `TP=CP=PP=1`，EP 由模型配方和 TorchTitan 配置，关闭 Titan CPU offload、模型局部编译、训练图执行和优化器 CUDA graph。不支持 EMA、validator、SDC replay 和 seed checkpoint 创建。

Host VP 需要原生 `OptimizersContainer.Config` 和默认 `GradientClipper.Config` 作为输入。请勿同时替换整个 `optim`、优化器容器或同一裁剪器。两次独立裁剪无法保证所有参数使用同一个全局范数。

CPU 回归检查配置、优化器路由、裁剪公式、命中行更新、优化器动量恢复以及同一检查点的重复加载。[A5 四卡集成用例](../../tests/torchtitan-ascend/integration_tests/test_vocab_parallel_training.py)使用 Hy4 调试配方与 C4 样本，检查 Host 词表、普通参数的更新和两个词表副本的一致性。断点续训需要单独验证。Ngram 模型接入还须检查实际表名、索引范围、padding、历史 token 边界和 checkpoint 语义。

## 验证入口

安装所需 Turbo、TorchTitan 及本仓依赖后，CPU 检查可单独运行：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest --noconftest \
    tests/torchtitan-ascend/unit_tests/cpu/overrides/test_vocab_parallel.py \
    tests/torchtitan-ascend/unit_tests/cpu/overrides/test_host_vocab_optimizer.py -q
```
