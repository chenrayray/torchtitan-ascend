# DeepSeek V4.1

## 安装

完成[基础安装](../../INSTALL.md)后，在 `torchtitan-ascend/` 根目录执行后续命令。默认配方无需额外安装模型专用算子包。`deepseek_v4_1_debugmodel_head512_npu` 与可选融合路径的依赖见下文。

选择 Hyper 配方时，按 [HyperParallel FSDP2 安装步骤](../../fixes/README.md#hyperparallel-fsdp2) 准备固定版本和补丁。

## 训练配置

配置模块：`torchtitan_ascend_recipes.models.deepseek_v4_1`。

| CONFIG | 模型 | 默认上下文长度 | 默认优化器 | 数据 |
|---|---|---|---|---|
| `deepseek_v4_1_debugmodel_npu` | 40 层 debug，`head_dim=64`，含 Engram | 512 | DistMuon + AdamW | 上游自带 tokenizer 和 C4 测试数据 |
| `deepseek_v4_1_debugmodel_head512_npu` | 40 层 debug，`head_dim=512`，32x128 indexer，`index_topk=512`，含 Engram | 512 | DistMuon + AdamW | 同上 |
| `deepseek_v4_1_debugmodel_hyper_npu` | 40 层 debug，HyperParallel FSDP2 | 512 | AdamW | 同上 |
| `deepseek_v4_1_debugmodel_npu_mxfp8` | 40 层 debug，MXFP8 | 512 | AdamW | 同上 |
| `deepseek_v4_1_debugmodel_npu_hif8` | 40 层 debug，HIF8 | 512 | AdamW | 同上 |
| `deepseek_v4_1_stripped_npu` | 3 层完整宽度，4 个路由专家，BF16 | 4096 | DistMuon + AdamW | 同上 |
| `deepseek_v4_1_stripped_npu_mxfp8` | 3 层完整宽度，4 个路由专家，MXFP8 | 4096 | AdamW | 同上 |
| `deepseek_v4_1_stripped_npu_hif8` | 3 层完整宽度，4 个路由专家，HIF8 | 4096 | AdamW | 同上 |

MXFP8 和 HIF8 配方使用纯 AdamW（`muon=False`）。stripped 配方通过 `seq_len` 调整上下文长度。

默认使用 BF16 混合精度和 eager 执行，并启用 Ascend partial rotary RoPE、RMSNorm、SwiGLU override，以及 mHC pre/post mixing 的 AscendC 融合算子 override。每个 DP rank 每个 microbatch 128 tokens，共 10 步。模型随机初始化，不保存检查点。

mHC 的 AscendC 实现在模块构造时完成配置和设备检查，随后加载 `cann_ops_transformer`。仅导入 override 或生成配方配置不会触发 mHC 算子加载。

上述配方共用上游 loss 和训练入口。`deepseek_v4_1_debugmodel_npu` 与 `deepseek_v4_1_debugmodel_head512_npu` 使用 DistMuon（ns_steps=10）与 AdamW 分工：Muon 接管 attention、compressor、indexer 的 2D 权重与 MoE 参数，其余参数交给 AdamW；per-step Newton-Schulz 系数与 update RMS 0.18 由本仓的 override 与 patch 提供；head 布局在本配方中用上游 `BlockShard` 声明。`deepseek_v4_1_debugmodel_hyper_npu` 使用纯 AdamW，DistMuon 与 HyperParallel FSDP 的组合尚未验证。

DeepSeek V4.1 的 Hyper 配方当前支持 TP=EP=1。`deepseek_v4_1_debugmodel_npu` 应用 `npu_changes`，CSA2 稀疏注意力复用上游 `_gather_attn` 和 `SparseIndexerLoss`，归一化分母由训练引擎通过 `aux_loss_denominators` 传入。`deepseek_v4_1_debugmodel_head512_npu` 应用 `npu_fused_changes(config, fused_compressor=False)`，在 `npu_changes` 之上叠加 `npu_csa_with_indexer_kl` 与 `npu_quant_lightning_indexer`，依赖 Ascend 侧的 CSA2 与量化 indexer 融合算子（见下文）。

## 可选 CSA2 融合 override

`deepseek_v4_1_debugmodel_head512_npu` 已通过 `npu_fused_changes` 启用该路径。自定义配方可调用 `npu_fused_changes`，或单独叠加：

```python
from torchtitan_ascend.config.override_utils import add_override
from torchtitan_ascend.overrides.deepseek_v4_1.csa import npu_csa_with_indexer_kl
from torchtitan_ascend.overrides.deepseek_v4_1.indexer import npu_quant_lightning_indexer

for override_fn in (npu_csa_with_indexer_kl, npu_quant_lightning_indexer):
    add_override(config, override_fn)
```

`npu_csa_with_indexer_kl` 是 CSA2 唯一的 override 入口：派生 fused CSA 的同时，经 `derive_indexer_loss` 把 `aux_loss` 派生为 `AscendSparseIndexerLoss`（`aux_loss=None` 时行为与原独立 CSA override 相同）。student Q/K/weights 梯度走 `sparse_lightning_indexer_kl_loss_grad`，teacher target 由 `sparse_flash_mla_softmax_l1_norm` 从主 attention 的完整 LSE 一次算出，替代上游按 `chunk_size` 分块的 key gather + fp32 einsum；TP 缩放与 `AuxLoss.inject()` 归一化不变。`derive_indexer_loss` 供 CSA2 父级 override 调用而非独立入口（`aux_loss` 在 CSA2 子树内，单独声明会与父节点冲突），仅支持 unweighted loss。

该路径需要 `cann_ops_transformer` 提供 `sparse_flash_mla`、`sparse_flash_mla_softmax_l1_norm` 及对应 metadata/grad 接口，并要求 `head_dim=512`、每个 TP rank 1 到 128 个 query head、Top-K 不超过 1024、BF16 或 FP16 的 Q/KV，以及带非空压缩池的 packed varlen 输入；不满足条件时直接报错，不回退到参考实现。`deepseek_v4_1_debugmodel_npu` 的 `head_dim=64` 不满足，只应用 `npu_changes`；override 只替换 CSA2 内部计算，参数布局与 checkpoint 契约不变。

## 可选 SWA 融合 override

`npu_sliding_window_attention` 把 ratio-0 层的 `SlidingWindowAttention` 替换为 `AscendSlidingWindowAttention`：上游实现在非 CUDA 设备上走 Attention Gym 参考实现（每 token 一次 batched head GEMM），该 override 以 `sparse_flash_mla` 的 ori-only 形态（kernel 契约要求 `cmp_ratio=1`）+ `ori_mask_mode=4` band 掩码（`ori_win_left=window-1`、`ori_win_right=0`）一次前向、一次反向完成因果窗口与 attention sink 计算；sink 强制转 fp32（kernel 要求），文档最大长度直接取 `attention_metadata.max_q` 并在反向复用。它已包含在 `npu_fused_changes` 中，要求 `cann_ops_transformer` 提供 `sparse_flash_mla`/`sparse_flash_mla_grad` 及对应 metadata 接口，缺失时直接报错。

## 可选融合 indexer override

`npu_quant_lightning_indexer` 在 FULL/普通选择中调用 QLI，在候选源层生成候选块，并在 REINDEX 消费候选时调用 QSLI。该路径要求 32x128 indexer、`index_topk=512`、PA page size 64 或 128，以及 `cannbot-dsl-ops`（0.3.0）打包的 `ops` 包提供的 QLI/QSLI 与 metadata 接口。MXFP4 只用于离散选择，student logits 仍由原精度 `_student_logits` 计算；packed 多文档按文档调用，候选块与现有布尔候选池之间需显式转换。

除 `deepseek_v4_1_debugmodel_head512_npu` 已启用外，这些实现均为显式 opt-in，缺失依赖或不满足几何条件时直接报错，不静默回退到 eager。

## 可选 Compressor 融合

`npu_fused_changes(config)` 默认启用 `npu_compressor`，并调整 RMSNorm/RoPE 的匹配范围，避免父子 override 冲突。现有 head512 debug 配方因 hidden=512 显式传入 `fused_compressor=False`；其余现有配方仍使用 `npu_changes`，不启用 Compressor 融合。满足尺寸条件的自定义配方可调用该融合入口。

该路径要求 Ascend 910B 或 Atlas 950 SuperPoD，以及提供 Compressor 训练前后向的 `cann_ops_transformer`。输入要求 BF16/FP16、`head_dim=128/512`、hidden 为 1024～10240 内的 512 倍数，普通 debug 模型尺寸不满足约束。`compress_ratio > 1` 时，支持的压缩比由 CANN 根据设备和版本校验。缺失依赖或 kernel 执行失败时直接报错，不回退 eager。

ratio=1 和共享 KV 复用层保留原行为，参数布局与 checkpoint 契约不变。融合投影将权重转为输入 dtype，与原 FP32 投影存在精度差异；A2 反向的部分 FP16 中间量还会限制小梯度精度。

## 可选 partial rotary RoPE override

`npu_partial_rotary_rope` 把每层的 `ComplexRoPE.Config`（`attention.rope`、compressor 与 indexer 的 `rope`）派生为 `AscendPartialRotaryRoPE`。该类继承 `AscendComplexRoPE`：前向旋转（q/kv、compressor、indexer）仍走 `npu_rotary_mul`，只有 `Attention` 对输出 `o` 的逆旋转改用 `cann_ops_transformer.ops.inplace_partial_rotary_mul`，在 `o_rope` 的连续副本（`[1, T, H, rope_head_dim]`，`partial_slice=[0, rope_head_dim]`）上计算，反向调用 `inplace_partial_rotary_mul_backward`。

`npu_changes` 已默认启用该入口，无需再叠加 `npu_real_cache_rope`。两者命中同一批节点，自定义配方中只能启用一个；已调用 `npu_real_cache_rope` 的配方需先替换：

```python
from torchtitan_ascend.config.override_utils import swap_override
from torchtitan_ascend.overrides.common.rope import npu_real_cache_rope
from torchtitan_ascend.overrides.deepseek_v4_1.partial_rotary import npu_partial_rotary_rope

swap_override(config, remove=npu_real_cache_rope, add=npu_partial_rotary_rope)
```

该入口可与 `npu_rmsnorm`、`npu_csa_with_indexer_kl`、`npu_quant_lightning_indexer` 叠加。不能改为覆盖 `Attention.Config` 来接管该路径：上游拒绝一个 override 声明另一个 override 所声明节点的祖先，而 `Attention.Config` 是 rope、CSA2、indexer 与 norm 节点的祖先，与其中任一 override 同时启用都会报错。

启用 Compressor 融合（`npu_fused_changes(..., fused_compressor=True)`）时，Compressor 子树由 `npu_compressor` 接管，attention 与 indexer 的 RoPE 改由 `npu_compressor_model_rope` 承接，该入口不再生效；`fused_compressor=False` 时保持启用。

数值上该逆旋转由 eager fp32 计算改为按输入精度计算（系数按输入精度转换）；精度与耗时对照用例见 `tests/torchtitan-ascend/unit_tests/gpu/models/deepseek_v4_1/test_partial_rotary.py`。

## Engram 条件 n-gram 记忆

`deepseek_v4_1_flash` 与全部 debug 配方启用 Engram：block 1/14 的开头在 hc 残差流上按最近 1-3 阶 n-gram（逐 head）哈希查素数桶表，经融合投影与门控加回残差。数学以官方推理代码（deepseek-ai/DeepSeek-V4.1-Flash-1017）为基准 vendored（`engram.py`/`engram_fp8.py`），表复用 torchtitan 词表并行 `Embedding`（权重 `Shard(0)`@TP、本地掩码查表、边界归约），训练侧 fp8 直通估计（STE，前向等于精确反量化值）使训练前向与推理前向 bit-exact；`deepseek_v4_1_stripped` 为 3 层裁剪，无发布 engram 布局，显式关闭。

带 Engram 的 flavor 构建时需 `engram_tokenizer_path` 指向含 `tokenizer.json` 的目录（配方与 `hf_assets_path` 共用同一路径——两者要的是同一份 tokenizer，按运行目录解析）：压缩词表大小决定全部哈希乘子，tokenizer 是权重空间常数，与 `engram_compressed_vocab_size` 不一致会在构建时断言失败。debug 系的素数基与压缩词表与发布模型不同，debug 训练产物不兼容发布权重。

checkpoint 兼容 hub 存储格式：`engram.embed` 为 fp8 E4M3 加行向 32 元素 UE8M0 网格，`engram.wkv` 为 fp8 E4M3 加 32x32 块网格；加载时精确反量化折叠为 bf16 master（键走 V4 同名映射，仅折叠值），导出直接量化，后端不支持 fp8 存储 dtype 时量化转换直接报错。表行数在配置期补齐到 TP 倍数（补齐行为死行：哈希 id 不超过素数和；adapter 加载补零、导出裁剪），flash 表（每层 3.84 亿行，bf16 约 197 GB）按 `Shard(0)`@TP 词表并行放置。

大 microbatch（8192 token 级）长程验证时，NPU token 轴归约核不逐位可复现（原子累加的舍入平局），跨 run 对比须用统计判据；`debugmodel_ctx4096` flavor 本身保留在模型栈，仅不上库配套配方。

## 数据准备

默认使用 `tests/assets/tokenizer` 和 `tests/assets/c4_test`，无需下载。

## 启动

```bash
ASCEND_RT_VISIBLE_DEVICES=0 NGPU=1 ENTRYPOINT=torchtitan_ascend.train \
    MODULE=torchtitan_ascend_recipes.models.deepseek_v4_1 \
    CONFIG=deepseek_v4_1_debugmodel_npu \
    ./run_train.sh
```

使用 HyperParallel FSDP2 时设置 `CONFIG=deepseek_v4_1_debugmodel_hyper_npu`，运行 512 维融合配方时设置为 `deepseek_v4_1_debugmodel_head512_npu`。

## 跨文档上下文并行（CP）

在现有配方上设置 CP 并行度并关闭负载均衡。先确定 loss、TP/CP 和每步 token 数，最后调用 `apply_cp_transform`。修改 `num_chunks` 等配置后，需从原始配方重新转换。

```python
from torchtitan_ascend_recipes.models.deepseek_v4_1 import (
    apply_cp_transform,
    deepseek_v4_1_stripped_npu,
)


def my_deepseek_v4_1_cp():
    config = deepseek_v4_1_stripped_npu()
    config.parallelism.context_parallel_degree = 2
    config.parallelism.context_parallel_load_balancer = None
    return apply_cp_transform(config)
```

启动时将 `MODULE` 和 `CONFIG` 指向上述配方，卡数满足 `NGPU = tp * cp * dp`。当前 DeepSeek V4.1 跨文档 CP 不支持与 HyperParallel FSDP2 组合使用，请使用原生 FSDP 配方。本节仅适用于纯文本 CP，请保持 `activation_remat` 关闭。图文训练的重计算选项见图文训练章节。

### 数据与切分

文档对齐粒度 `A` 为有效压缩比的最小公倍数（stripped 为 2）。使用 `ChunkedLossWrapper` 时，切分粒度 `G = lcm(A, num_chunks)`，否则 `G = A`。下表中的 `T` 指每个 DP rank 每个微批次在 CP 切分前的 token 数。

| 项目 | 要求 |
| --- | --- |
| 文档长度 | 每篇文档长度为 `A` 的倍数。标准 `TextProcessor.Config` 自动补齐，自定义处理器需自行对齐。已有 `_AlignedTextProcessor.Config` 的 alignment 必须是 `A` 的倍数 |
| 上下文长度 | `training.max_context_length` 和 `model.max_context_length` 均为 `A` 的正整数倍 |
| 仅 CP（tp=1） | `T` 为 `lcm(cp, G)` 的倍数且 `T >= cp * G`。允许不等长切分，例如 cp=2、G=8、T=136 时切为 64 和 72 |
| TP+CP（tp>1） | 等长切分，`T` 必须是 `cp * lcm(tp, G)` 的正整数倍 |

### 融合选项

跨文档 CP 使用 Ascend 融合注意力和 Indexer，推荐 stripped 或 debugmodel_head512。普通 debugmodel 的算子尺寸不满足 CP 要求。head512 使用普通 Compressor。依赖 Ascend 950、`cann_ops_transformer` 和 `cannbot-dsl-ops`，融合 Compressor 的环境要求见上文「可选融合 Compressor」。

- `apply_cp_transform` 始终注册融合 CSA/SWA 和 QLI/QSLI Indexer override；`fused_compressor=None`（默认）根据模型尺寸自动选择，head512 使用普通 Compressor。设为 `False` 可单独关闭 Compressor 融合，设为 `True` 时不支持的尺寸会在配置阶段报错。

## MXFP8 和 HIF8 低精度训练

在 Atlas 950 SuperPoD 上，按[低精度训练](../features/quantization.md)准备依赖，将 `CONFIG` 设为[训练配置](#训练配置)表中的 MXFP8 或 HIF8 配方。

MXFP8 和 HIF8 配方默认量化每层的 `attention.wq_a`、`wq_b`、`wkv`、`wo_b` 和路由专家的 `w13`、`w2`。如需只量化注意力投影，调用 MXFP8 配方时传入 `experts_in_mxfp8=False`，调用 HIF8 配方时传入 `experts_in_hif8=False`。此时路由专家保留 BF16 Ascend grouped GEMM。

HIF8 配方通过 `quantization` 参数为所有启用 HIF8 的投影设置相同的缩放策略。

`wo_a` 直接读取权重执行分组 `einsum`，保留 BF16。路由器、共享专家、压缩器、indexer、mHC、LM head 和 embedding 保留原精度。

## 自定义数据

配方通过 `tp` 和 `ep` 设置并行度。`deepseek_v4_1_debugmodel_npu` 和 stripped BF16 配方可用 `muon=False` 选择纯 AdamW，stripped 配方还接受 `seq_len`。数据源固定为 C4 测试数据；自定义数据和其他训练参数需在单独的配方模块中配置。

默认 TP=1、EP=1，使用 FSDP2。DistMuon 配方要求 TP=1；`tp>1` 会在配置构造时直接拒绝，因为 Muon 需要完整梯度矩阵。EP 仍可设置。

## 图文训练

自定义图文配方可参考[集成测试](../../tests/torchtitan-ascend/integration_tests/test_deepseek_v4_1_vision.py)。`VisionEmbeddings` 和 `VisionCollator` 共用 `layout` 和 `image_token_id`。图像和 padding 不作为预测目标，也不参与 Engram 记忆更新。n-gram 不跨图像或文档。

本地 JSONL 中的 `<｜deepseek_image｜>` 与 `images` 按顺序一一对应，图片相对路径从 `image_root` 解析。测试 tokenizer 会丢弃中文字符。训练时应使用覆盖数据语言的 tokenizer，模型词表须包含全部文本 ID 和预留的图像 ID。

```json
{"text": "Compare <｜deepseek_image｜> and <｜deepseek_image｜>.", "images": ["a.png", "b.jpg"]}
{"text": "This row contains only text."}
```

语言模型结构和 Engram 配置相同时，可用 `load_state_dict(..., strict=False)` 加载文本权重，确认仅缺少 `vision.*` 参数。

在仓库根目录运行双卡集成测试。测试使用合成图像，默认启用 Engram，最大上下文长度为 512，每个 DP rank 每个 microbatch 的容量为 128 tokens。

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 V41_VISION_REMAT=off \
    torchrun --standalone --nproc-per-node=2 -m pytest --noconftest -q -s \
    tests/torchtitan-ascend/integration_tests/test_deepseek_v4_1_vision.py
```

将 `V41_VISION_REMAT` 设为 `default` 或 `full` 可分别启用选择性或全量重计算。设置 `V41_VISION_ENGRAM=0` 可关闭 Engram。

## 支持范围

现有配方支持 packed 文本训练和 Engram 条件 n-gram 记忆。纯文本训练支持上下文并行（CP）。图文训练使用原生 FSDP2、eager 和 TP=EP=CP=1。暂不支持视频、多 token 预测和流水线并行（PP）。完整训练需自行配置数据、训练步数、学习率计划和检查点。

## W4A8 QAT

环境预检、CPU / NPU 用例、BF16 对照、并行调测示例及结果记录见 [W4A8 调测文档](../features/w4a8.md)。

W4A8 配方要求 Ascend 950，使用本仓 `W4A8QATTransform` 和公开 `torchao.w4a8.w4a8_grouped_mm` 接口。固定 TorchAO、TorchAO-Ascend 版本及 CANN 算子安装步骤见 [W4A8 调测文档](../features/w4a8.md)。完成依赖准备后，沿用上述训练入口，将 `CONFIG` 设置为下列配方：

| CONFIG | 模型 | 默认上下文长度 |
|---|---|---|
| `deepseek_v4_1_debugmodel_npu_w4a8` | 40 层 debug，路由专家 W4A8 QAT | 512 |
| `deepseek_v4_1_stripped_npu_w4a8` | 3 层完整宽度，4 个路由专家，W4A8 QAT | 4096 |

量化范围仅包含每层路由专家的 `w13`、`w2` 投影，debug 配方共 40 层，stripped 配方共 3 层。注意力、路由器、共享专家、压缩器、indexer、mHC、LM head 和 embedding 保留原实现。转换保留上游专家参数、初始化与 dispatcher 配置；缺少依赖或不满足硬件要求时直接报错。

共享实现位于 [`quantization/w4a8/`](../../torchtitan_ascend/overrides/quantization/w4a8/__init__.py)，分别由 `backend.py`、`grouped.py` 和 `transform.py` 管理后端加载、投影计算和配置转换。

两份 W4A8 配方使用纯 AdamW 和上述 C4 测试数据。BF16 对照调用对应基础配方时需显式设置 `muon=False`，避免同时改变优化器；数值对照还需对齐输入、初态、精度和并行配置，并预先约定指标与容差。`tp`、`ep` 参数沿用基础配方，stripped 配方还接受 `seq_len`。W4A8 与 DistMuon 的组合尚未验证。

CPU [配置用例](../../tests/torchtitan-ascend/unit_tests/cpu/models/deepseek_v4_1/test_deepseek_v4_1_w4a8.py)检查量化范围、配置隔离和分片声明，不证明 NPU 数值或多卡正确性。[W4A8 组件用例](../../tests/torchtitan-ascend/unit_tests/gpu/overrides/test_npu_w4a8.py)保留一个泛化 grouped 投影的输出及梯度精度对照，覆盖合并投影布局与空专家。DeepSeek V4.1 的完整训练、真实 TP/FSDP/EP 组合、训练质量和 checkpoint 续训仍待验证。stripped 配方仅有 4 个路由专家，不代表完整 384 专家模型。
