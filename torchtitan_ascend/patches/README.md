# 运行时修复

## 加载与应用

训练入口在导入 TorchTitan 前调用 `torchtitan_ascend.setup()`，由 `apply_all()` 发现并安装修复。仅导入本包不会安装修复。Python API 使用者应在构造 Trainer 前调用 `torchtitan_ascend.setup()`。CI 的 CPU 和 A2 测试均在执行 pytest 的同一 Python 进程中调用 `setup()`。

注册器收集根目录的公开补丁文件，以及一级分类目录中的公开模块和补丁包，再统一按模块名排序导入。根目录的 `registry.py` 和以 `_` 开头的条目跳过。注册时不导入目标模块，安装时才解析目标。修复必须先于调用方保存原函数引用。

`deferred=True` 在目标模块加载完成、返回调用方前安装修复；已加载的目标立即安装。此选项用于避免提前加载可选编译后端，不向独立 Python 子进程传播修复。

## 声明修复

在根目录或分类目录的公开模块，或分类内补丁包的 `__init__.py` 中使用 `@patch(target="module:function", kind="replace")` 声明目标，无需修改注册表。被装饰的函数接收原函数并返回替代函数，示例见 [varlen_attention](common/varlen_attention/__init__.py)。

- `wrap`：返回调用 `original` 的包装函数，原函数必须存在。
- `replace`：返回替代实现，原函数必须存在。
- `polyfill`：仅为缺失目标提供实现，此时 `original` 为 `None`。

## 约束

- 目标格式为 `module:function` 或 `module:Class.method`，保留静态方法和类方法的绑定方式。
- 每个目标仅注册一次；重复安装同一修复时跳过，避免多层包装。
- 即时修复按注册顺序安装，延迟修复按模块导入时机安装；不提供依赖排序。
- 导入、解析和安装失败直接抛出异常；模块顶层不得初始化硬件或执行计算。

原生依赖要求见[安装补丁](../../fixes/README.md)，构建步骤见[安装指南](../../INSTALL.md)。

## 目录约定

按补丁实际修改的子系统选择位置：

- `common/` 放共享模型组件的修复，如注意力、RoPE 和激活函数。
- `distributed/` 放进程组、并行运行时和 SPMD 规则的修复，如流水线通信组的初始化。
- `inductor/` 放编译器 lowering、调度、模板和内核启动的修复。集合通信算子的 lowering 也归入此处。

独立的底层修复可直接放在根目录，如 `storage.py`。已有分类无法涵盖新的子系统时，可用该子系统名称新建一级目录，并添加 `__init__.py` 供注册器发现。按需启用的私有补丁文件以 `_` 开头（如 `distributed/_hyper_parallel_fsdp.py`），不在模块顶层使用 `@patch` 装饰器，而是通过 `@functools.cache` 安装函数在校验条件后注册并安装。新增、移动或删除补丁后，同步更新[当前修复](#当前修复)中的路径和说明（由 `pre-commit/check_architecture.py` 检查）。局部开发规范见 [AGENTS.md](AGENTS.md)。

## 当前修复

| 分类 | 修复 | 当前行为 |
| --- | --- | --- |
| `rl/` | [_qwen4.py](rl/_qwen4.py) | 仅用于 Qwen4 专用生成进程。构造引擎时临时跳过 vLLM 0.34 的未绑定代理，退出上下文即恢复。[生成端](../experiments/rl/generator/vllm/qwen4_kernels.py)在设备与策略就绪、GDN 能力校验通过后提供内核，由 `setup_qwen4_rollout()` 按需注册并安装 GDN 预填充、残差和 QSA 补丁。每个进程只运行一个引擎，补丁持续至进程退出。vLLM-Ascend 提供相应确定性实现后移除。 |
| `common/` | [attention_gym.py](common/attention_gym.py) | 对可选 CUDA 后端缺失复用 Attention Gym 的占位实现；实际构造缺失内核及基础依赖缺失时仍报错。 |
| `common/` | [gather_attn.py](common/gather_attn.py) | 在 NPU 上使用扁平行号和 embedding 读取 KV，避免多轴高级索引。其他设备仍调用原函数。 |
| `common/` | [kimi_vision_scatter.py](common/kimi_vision_scatter.py) | Kimi K3/K3.1 将有序的多个视觉占位段合并为一次索引写入，减少反向的整张文本梯度复制。仅替换 Kimi 模块的绑定，保留公共函数的非原地写入语义。TorchTitan 基线包含 [#6217](https://github.com/pytorch/torchtitan/pull/6217) 或等价实现后可删除。 |
| `common/` | [rope.py](common/rope.py) | 将复数 RoPE 缓存拆分索引后重建。NPU 编译时用 embedding 读取实数 RoPE 缓存，避免高级索引读错第 0 行。Qwen3.5、Qwen3.8 的三轴 MRoPE 编译可按需添加 `--override torchtitan_ascend.overrides.common.rope.npu_mrope`。 |
| `common/` | [varlen_attention](common/varlen_attention/__init__.py) | 将公共 varlen API 连接到 NPU 前后向，按 Q/K 配对过滤空文档槽，保留文档边界及参数校验。 |
| `inductor/` | [collectives.py](inductor/collectives.py) | 仅补齐 NPU 函数式 broadcast 的 FakeTensor 布局。实际输出为连续张量，沿用非连续输入的步长会导致 wait 后的 reshape 读错元素。 |
| `inductor/` | [flex_attention.py](inductor/flex_attention.py) | 视觉分块对角掩码的查询长度为 1 至 127 时强制使用通用 Flex Attention 内核，避免解码内核合并空分片时产生非有限值。在默认和 triton_experimental 后端构造模板时限制反向 compact-mask 的读取索引；原生有效位置和最终 mask 保持不变。确定性模式下按固定顺序预编译 Flex 候选，选取首个可编译的分块，避免 MLA 反向直接选中超出 UB 容量的分块。 |
| `inductor/` | [inductor.py](inductor/inductor.py) · `pointwise_config` | torch_npu `triton_experimental` 后端按轴校验 PyTorch 2.16 的 `size_hints`，保留 NPU 分块规则。 |
| `inductor/` | [sort_layout.py](inductor/sort_layout.py) | 为当前固定的 torch_npu 版本约束稳定排序 fallback 的输入布局，避免错误读取 BlockMask 反向索引。 |
| `inductor/` | [split_with_sizes_copy.py](inductor/split_with_sizes_copy.py) | 在 GraphTrainer 终端 Inductor 编译（`regional`/`full`）期间移出 `aten.split_with_sizes_copy.{out,default}` 分解并通过 aten PrivateUse1 实现复用原生 out/SplitV，使用作用域缓存版本标记隔离旧产物，退出时恢复全部相关状态。普通 setup() 不安装该修改。后续移入 `torch_npu`。 |
| `inductor/` | [flex_attention_determinism.py](inductor/flex_attention_determinism.py) | 启用严格确定性时，Flex 从首次调用尝试动态形状编译，并使用固定的缓存版本标记隔离修复前的图。 |
| 根目录 | [storage.py](storage.py) | 使用 NPUStorageImpl 构造外部 storage，包括 remat 的空数据占位对象。 |
| `distributed/` | [fsdp_unit_gradient_sum.py](distributed/fsdp_unit_gradient_sum.py) | `torch==2.16.0+cpu` 基线随 `setup()` 加载。FSDP2 显式单位梯度除数的 FP32/BF16 路径直接选择 SUM，其他路径沿用上游。临时绕过 HCCL 在 `PREMUL_SUM(1)` 下对输入执行的乘一操作。HCCL 修复进入依赖基线并通过回归后移除。 |
| `distributed/` | [_hyper_parallel_fsdp.py](distributed/_hyper_parallel_fsdp.py) | 选择 HyperParallel FSDP2 后安装参数构造器分派。带有 Ascend 布局元数据的参数使用 Torch DTensor 存储，其他参数走 Hyper 原构造器。独立分片的输出头使用分块损失时，先保留解分片参数，最后一块沿用调用方的梯度同步策略，退出时恢复外层调度。 |
| `distributed/` | [pipeline_parallel.py](distributed/pipeline_parallel.py) | 在 NPU 上复用上游分布式初始化，并在构造 PipelineStage 前关闭独立的 PP per-edge 通信组（`pipeline_per_edge_p2p`），使用共享 HCCL 通信组；其他设备和进程组已初始化路径沿用上游实现。1F1B、Interleaved1F1B 和 PP/FSDP 组合已在 NPU 上完成短程拉起验证。 |
| `distributed/` | [deepep.py](distributed/deepep.py) | 在 TrainingEngine 关闭阶段释放 DeepEP EPBuffer pool，先于进程组销毁；未启用 DeepEP 后端时为空操作，不导入 `deep_ep`。 |
| `distributed/` | [host_cpu_backend.py](distributed/host_cpu_backend.py) | TorchTitan 的引擎仅从 CPU offload 推断是否需要 Gloo。显式启用[词表并行](../../docs/features/vocab_parallel.md)时校验组件组合，Host 模式通过 `ContextVar` 将 Gloo 请求限定在当前引擎的 `CommConfig`，正常和异常返回时均清理。Host VP 或重计算策略声明需要 Turbo 主机交换流时，NPU 初始化后安装一次进程级原生设备代理，供异步拷贝使用。仅启用 Op Replay 不请求 Gloo。两者都未选择时直通。上游引擎支持独立声明 CPU 通信需求、Turbo 直接支持原生流接口后移除。 |
| `distributed/` | [dist_muon_learning_rate.py](distributed/dist_muon_learning_rate.py) | 为 dsv4 专用的 `match_rms_adamw_dsv4` 模式提供 update RMS 0.18；`match_rms_adamw` 等其他模式不受影响。 |
| `distributed/` | [real_pp_fake_spmd.py](distributed/real_pp_fake_spmd.py) | real_pp_fake_spmd 后端：真实 PP 组按设备改用 HCCL 并去掉 NCCL 专属 eager device_id；fake 默认组跳过 PG 超时同步 barrier，并跳过 DTensor RNG tracker 的状态同步广播。 |
| `observability/` | [metrics.py](observability/metrics.py) | 910B 按子型号选 BF16 Cube 峰值，950 按 Cube 核数选档。为 [TorchTitan 的量化检测](https://github.com/pytorch/torchtitan/blob/2bef44c09751886939c422498eb2d32233f33957/torchtitan/quantization/utils.py#L84)补充 Ascend MXFP8 和 W4A8 配置识别，同步更新 TrainingEngine 对检测函数的引用。子型号或核数未知、或启用量化时，终端显示 `mfu: N/A`，指标记录省略 `mfu(%)`，仍记录 TPS 和 TFLOPS。待所用 TorchTitan 基线支持外部量化配置检测后，移除这两处量化检测补丁。 |
| `torchft/` | [torchft_c10d_restart_keys.py](torchft/torchft_c10d_restart_keys.py) | 在进程首个 `init_process_group` 前（facade 与 `distributed_c10d` 两个入口）按 torchrun 重启计数偏移 c10d 组名计数器，使本代全部 c10d 组落在全新 store 前缀；重启 worker 不再读到上一代的 HCCL rootInfo / Gloo 端点键（world 组 EI0015、checkpointer 拒连）。首次尝试保持上游行为。 |
| `torchft/` | [dcp_gloo_plan.py](torchft/dcp_gloo_plan.py) | 同步 DCP 保存（`AsyncMode.DISABLED`）在 FT 检查点已建立 Gloo 组（`self.pg`）时传入 `process_group=self.pg`，把 plan 交换放到 CPU 张量上，避开 torch_npu 对象集合通信在 HCCL world 组上的设备侧 staging（恢复抖动下可读到垃圾尺寸并 OOM）。ASYNC 模式与 HF 导出保持上游行为。 |
