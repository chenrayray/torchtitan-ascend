# 词表并行（VP）

词表并行（VP）将模型层内的 Embedding 按行分片。模型生成查表索引，FSDPTurbo 从各分片取回对应的向量。

按[安装指南](../../INSTALL.md#可选依赖)安装 FSDPTurbo，在 `vp_plan` 中选择词表的存放位置。

| 模式 | `host_by_cpu` | 词表存储与更新 |
| --- | --- | --- |
| Device VP | `False`（默认） | 权重分片保存在 NPU 上，由原配方的优化器更新。 |
| Host VP | `True` | 权重分片和动量保存在 CPU 上，`VocabSparseAdam` 只更新本步用到的行。 |

## 在配方中启用 VP

以下示例为 [Hy4 调试配方](../../torchtitan_ascend_recipes/models/hy4_flash.py)中的 Engram 词表启用 Host VP。4 卡训练时，每张词表有 2 个副本，每个副本分为 2 片。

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
        "param_dtype": base.precision.param_dtype,
        "reduce_dtype": base.precision.reduce_dtype,
    },
)
```

[`apply_vocab_parallel`](../../torchtitan_ascend_recipes/models/vocab_parallel.py) 接受 Turbo 计划对象或字典，返回新的训练配置。旧配方若从 `torchtitan_ascend.overrides.vocab_parallel` 导入该函数，请改用示例中的路径。

### 分片与选表

- `vocab_parallel_size` 是每张词表的分片数，须大于 1。训练进程总数必须是分片数的整数倍，词表行数没有此要求。
- `vp_plan.apply_modules` 指定相对于模型根节点的模块路径。示例中的 `{*}` 匹配任意层号。省略该字段时，默认选择所有层内的原生 `VocabParallelEmbedding.Config`。
- 显式指定时，列表不能为空，每条规则都要匹配到原生词表。按规则顺序选表，重复匹配只保留第一次。若设置 `apply_vfsdp_modules`，其值须与 `apply_modules` 一致。
- 不支持 `VocabParallelEmbedding` 子类或 Decoder 顶层的 `tok_embeddings`。

## 通过命令行启用 VP

对全部层内原生词表启用 Host VP 时，可在 Hy4 启动命令后追加以下参数。需要指定部分词表或组合其他优化器时，请使用配方入口。

```bash
--override 'torchtitan_ascend.overrides.vocab_parallel.vocab_sharded_embedding.npu_vocab_parallel_embedding={"vocab_parallel_size":2,"vp_plan":{"host_by_cpu":true},"vocab_fsdp_plan":{"param_dtype":"bfloat16","reduce_dtype":"float32"}}' \
--override torchtitan_ascend.overrides.vocab_parallel.host_vocab_optimizer.npu_host_vocab_optim \
--override torchtitan_ascend.overrides.vocab_parallel.host_vocab_optimizer.npu_host_vocab_clipper
```

Device VP 只需第一项，并将 `host_by_cpu` 设为 `false`。

## Host VP 的参数更新

普通参数沿用配方指定的优化器和状态交换策略。Host 词表的权重和动量常驻 CPU，不参与 Optimizer Swap。

词表从第一个匹配的参数组继承 `lr`、`betas` 和 `eps`。

- 与普通参数共用 AdamW 组时，无需手动拆组，权重衰减只作用于普通参数。
- 若匹配的参数组缺少上述任一字段，或词表需要单独的学习率，请在通用组之前添加只匹配词表的 Adam 或 AdamW 组，并设置 `weight_decay=0`。

## 运行约束

- 当前要求 `TP=CP=PP=1`，EP 沿用模型配方。词表仅支持原生 FSDP 和浮点精度。
- `vocab_fsdp_plan` 不设置 `hook_modules`。`vp_plan.gradient_divide_factor` 留空或设为 `1`。
- Host VP 要求词表权重可训练且 `padding_idx=None`。仅 Host VP 支持 `prefetch` 和 `prefetch_split`，预取需由模型提前发起。
- Host VP 自动启用 Gloo。若自行初始化默认进程组，需同时配置 `cpu:gloo,npu:hccl`。
- 包含 Host 词表的参数组不能启用 `amsgrad` 或 `maximize`。若设置 `moment_dtype`，须为 `"parameter"`。
- Host VP 需要配方保留默认的 `GradientClipper.Config`，以便统一裁剪普通梯度和词表梯度。
- 关闭 TorchTitan CPU offload、模型局部编译、训练图和优化器图执行。当前不支持 EMA、validator、SDC replay 和创建 seed checkpoint。

## 测试

按[测试指南](../../tests/README.md#测试环境)准备环境，在仓库根目录运行 CPU 用例，检查选表、参数更新和优化器状态恢复。

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest --noconftest \
    tests/torchtitan-ascend/unit_tests/cpu/overrides/test_vocab_parallel.py \
    tests/torchtitan-ascend/unit_tests/cpu/overrides/test_host_vocab_optimizer.py -q
```

[Hy4 四卡集成用例](../../tests/torchtitan-ascend/integration_tests/test_vocab_parallel_training.py)检查 Host 词表和普通参数的更新，以及词表副本是否一致。
