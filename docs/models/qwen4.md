# Qwen4-35B-A3B 原生预训练

## 1. 模型概述

Qwen4-35B-A3B 的 35B 指不含 PLE 的参数（约 34.5B），加上 21.0B 的 embed/PLE 表后总参数为 55.5B；模型共 40 层（10 QSA + 30 GDN），256 个路由专家 top-8 + 1 个共享专家，词表 248,320。本仓实现位于 `torchtitan_ascend/models/qwen4/`，复用 [Qwen3.8-Flash-Next](qwen3_8_flash_next.md) 的 decoder，提供模型规格、Host PLE、QSA 融合注意力和可选的图文训练适配。

## 2. 模型规格与配方

| flavor | 参数量 | 上下文 | MODULE | RECIPE |
|---|---|---|---|---|
| `35B-A3B` | 55.5B（含 21B PLE） | 4096 | `torchtitan_ascend_recipes.models.qwen4` | `qwen4_35b_a3b` |
| `35B-A3B_mm` | 55.5B（含 21B PLE）+ 视觉编码器 | 4096 | 同上 | `qwen4_35b_a3b_mm`，接入方式见第 6.2 节 |

`qwen4_35b_a3b` 使用 C4-test、FSDP8 + EP8、每 rank 8192 token/microbatch、GA=1、bf16 计算 + fp32 master、lr 1e-5。PLE 表及其 Adam 状态驻留 host，单卡节省约 30.7 GB 显存；QSA 走 `npu_fusion_attention` 融合路径，长序列回退分块 reference。

## 3. 环境与数据

依赖与 [Qwen3.8-Flash-Next](qwen3_8_flash_next.md) 相同。默认使用 `./tests/assets/` 下的 C4-test 数据，tokenizer 从 `./assets/hf/Qwen4-35B-A3B` 读取（可通过 `hf_assets_path` 参数覆盖）。

## 4. 启动文本预训练

按[安装指南](../../INSTALL.md#在已有-cann-环境中安装)准备上游训练脚本和数据后，在仓库根目录执行。

```bash
NGPU=8 ENTRYPOINT=torchtitan_ascend.train \
  MODULE=torchtitan_ascend_recipes.models.qwen4 \
  CONFIG=qwen4_35b_a3b ./run_train.sh
```

配方默认 seq 4096、每 rank 8192 token/microbatch、10 步，随机初始化；`seq_len`、`tokens_per_microbatch`、`steps`、`lr` 是配方参数，可在调用处覆盖。

## 5. 约束

- 仅验证 FSDP2 + EP；TP/PP/CP/SP 未验证，TP 下 DistMuon 会直接报错。
- 默认 QSA fusion 在 `T > 16384` 时回退分块 reference。第 6 节的定长路径为每条样本单独构造掩码。
- `35B-A3B_mm` 需要配置图文 tokenizer 和 dataloader，输入约束见第 6 节。

## 6. 可选的定长图文训练融合

`apply_multimodal_fusions` 仅供 Ascend 950 上的 `35B-A3B_mm` 训练使用。默认 C4-test 配方不启用该功能。图文示例使用默认的 4096 token，可通过 `qwen4_35b_a3b_mm` 的 `seq_len` 参数调整。每条样本包含一篇文档，右侧填充至 `seq_len`。每卡每个 microbatch 的 token 数需为 `seq_len` 的整数倍。

每篇文档的有效 token 在 `positions` 中从 0 连续编号。`padding_mask` 标记的右侧填充区可以从 0 重新编号。图文批次另外传入形状为 `[T, 3]` 的 `mrope_positions`，纯文本批次只需一维 `positions`。T 为当前 microbatch 的 token 总数。

`seq_len` 需能被 QSA 压缩比整除，且不超过单篇文档的 `fusion_max_tokens`。当所有可见块都在索引预算内时，默认索引器直接保留这些块。

### 6.1 依赖

按[安装指南](../../INSTALL.md#可选依赖)准备 Ascend 950 训练环境，在仓库根目录安装 FSDPTurbo 可选依赖。具体版本由 `pyproject.toml` 的 `fsdpturbo` 选项锁定。

```bash
uv pip install -c constraints.txt --override overrides.txt -e '.[fsdpturbo]'
```

- 需要支持 `npu_mhc_post` 和反向计算的 torch_npu、FLA-NPU 的 AscendC 算子、Triton-Ascend 和 CANN 的 `lightning_indexer` 与 `lightning_indexer_metadata` 接口。
- 在每个训练进程加载 NPU 后端后，按[设备初始化说明](../features/op_replay.md#依赖与初始化)调用一次 `set_accelerator_compatible(torch.npu)`。融合分块交叉熵需要 FSDPTurbo 的流和事件接口。初始化在训练入口完成，配方只构造配置。

#### 安装 QHC 的 Ascend C 算子

默认的 `qhc="ascendc"` 需要 [ops-transformer 的自定义 wheel](https://gitcode.com/cann/ops-transformer/blob/v9.3.0-beta2/torch_extension/README.md) 和配套的算子包（OPP）。`cann_ops_transformer_custom` 须包含 `text_gated_residual` 接口，OPP 须包含 `TextGatedResidual` 和 `TextGatedResidualGrad`。使用 `qhc="triton"` 时可跳过本小节。

以下**源码构建示例**使用 [ops-transformer v9.3.0-beta2](https://gitcode.com/cann/ops-transformer/tree/v9.3.0-beta2/mhc/text_gated_residual)（`a739e89c`）。按[上游环境说明](https://gitcode.com/cann/ops-transformer/blob/v9.3.0-beta2/docs/zh/install/quick_install.md)准备 CANN 9.3.0-beta.2 和系统依赖，在本仓根目录执行。

```bash
git clone --depth 1 --branch v9.3.0-beta2 https://gitcode.com/cann/ops-transformer.git ../ops-transformer-qhc
(
    set -e
    cd ../ops-transformer-qhc
    uv venv --python 3.12 .venv
    source .venv/bin/activate
    uv pip install -r requirements.txt build wheel
    bash build.sh --pkg --soc=ascend950 --vendor_name=custom \
        --ops=text_gated_residual,text_gated_residual_grad -j16
    bash build.sh --torch_extension --vendor_name=custom --ops=text_gated_residual
)
```

在本仓根目录加载 CANN 并激活训练虚拟环境后，执行以下命令安装并检查两个包。使用预编译包时，替换为实际路径和文件名。新终端需重新执行 `source` 命令加载 OPP。检查应能导入 Python 接口并列出前向和反向两个符号。

```bash
QHC_DIR=../ops-transformer-qhc/build_out
bash "$QHC_DIR"/cann-ops-transformer-custom_linux-aarch64.run --install-path="$HOME/qwen4-qhc"
uv pip install --no-deps "$QHC_DIR"/cann_ops_transformer_custom-*.whl
source "$HOME/qwen4-qhc/vendors/custom_transformer/bin/set_env.bash"

python -c 'from cann_ops_transformer_custom.ops.mhc.text_gated_residual import text_gated_residual'
nm -D --defined-only "$HOME/qwen4-qhc/vendors/custom_transformer/op_api/lib/libcust_opapi.so" \
    | grep -E ' aclnnTextGatedResidual(Grad)?$'
```

### 6.2 图文配方接入

以下示例由调用方提供图文 tokenizer 和 dataloader。设置 `fused=True` 启用融合算子，保留可训练的视觉塔和索引辅助损失。

```python
from torchtitan_ascend_recipes.models.qwen4 import (
    apply_multimodal_fusions,
    qwen4_35b_a3b_mm,
)


def multimodal_config(assets, tokenizer, dataloader, *, fused=False):
    cfg = qwen4_35b_a3b_mm(steps=1000, hf_assets_path=assets)
    cfg.tokenizer = tokenizer
    cfg.dataloader = dataloader
    if fused:
        apply_multimodal_fusions(cfg)
    return cfg
```

`apply_multimodal_fusions(cfg)` 同时配置分块交叉熵（CCE）和配套的输出头。调用后可通过 `cfg.loss.loss_fn.vt` 设置词表分块大小（默认 8192），通过 `cfg.loss.loss_fn.store_logits` 控制是否保留 logits（默认 `True`）。

## 7. 单机同步 GRPO（实验性）

用于 8 张 Ascend 950DT 上的 Qwen4-35B-A3B 文本策略RL训练。训练端使用 FSDP4、EP4，生成端使用独立的 vLLM TP4。需要 TorchTitan 0.4.0 的 RL 和 DAPO-Math 依赖、Monarch、vLLM 0.34.0、带 A5 自定义算子的 vLLM-Ascend `2bd343b`、本仓的 `fsdpturbo` 依赖及 CANN 9.3。

`TITANRL_HF_ASSETS` 使用权重目录的绝对路径，目录下的 `tokenizer-compat/` 应包含 HuggingFace 分词器和对话模板。数据为 JSONL，每行包含单条用户消息组成的 `prompt` 列表和整数 `label`。按原顺序读取，过滤模板渲染后超过 1024 token 的问题，保留最后 30 个不同问题用于验证。仅对思考结束后最后一个 `\boxed{整数}` 计分。

```bash
(
    export TITANRL_HF_ASSETS=/path/to/Qwen4-35B-A3B
    export TITANRL_DATASET=/path/to/dapo-math-17k.jsonl
    export TITANRL_OUTPUT=/path/to/new-output
    export HCCL_DETERMINISTIC=strict LCCL_DETERMINISTIC=1
    export VLLM_RELOAD_MODE=direct VLLM_BATCH_INVARIANT=0
    export ASCEND_CUSTOM_OPP_PATH="$VIRTUAL_ENV/lib/python3.12/site-packages/fla_npu/opp/vendors/fla_npu_transformer:${ASCEND_CUSTOM_OPP_PATH:-}"
    export MONARCH_RDMA_DISABLE_IBVERBS=1 GLOO_SOCKET_IFNAME=lo
    python -m torchtitan_ascend.experiments.rl.train \
        --module torchtitan_ascend_recipes.rl.qwen4_dapo \
        --config rl_grpo_qwen4_35b_a3b_dapo_math
)
```

`rl_grpo_qwen4_35b_a3b_dapo_math` 训练 60 步，每步 16 个问题、每题 5 个回答。将 `--config` 改为 `rl_grpo_qwen4_35b_a3b_dapo_math_smoke` 可运行两步检查，每步 2 个问题、每题 4 个回答。

两种配方均从 HF 权重启动，在训练开始前和最后一次更新后各验证一次。完整配方每次使用全部 30 个留出问题，两步检查每次使用其中前 2 个问题。验证时每题贪心生成一个回答。

每个训练槽只放一条右填充至 3072 token 的序列。启用 `torch_npu.npu.set_deterministic_level(3)`，关闭前缀缓存和路由回放（R3），不使用冻结的参考模型。

在升级到`torch_npu 2.15.0`后，训练端默认使用Vector归约，vLLM-Ascend仍使用Cube归约。即使两端都启用确定性等级3，不同的归约顺序也会引入舍入差异。为对齐归约顺序，Qwen4训练和生成进程启动时默认将`torch.npu.matmul.cube_math_type`设为`torch.npu.CubeMathType.KEEP_DTYPE`，保留FP32输入。

训练端独立选路并模拟 TP4 的 BF16 归约顺序，训练和生成端的 QSA 前向均使用相同的 Triton 内核，对所有有效位置按固定顺序做 FP32 归约，包括前 2048 个位置。反向仍使用掩码融合注意力重算。GRPO 裁剪前逐位核对所有回答 token 的 FP32 对数概率，包括零优势样本。非有限值或训推不bitwise一致会中止更新。检查 `bit_wise/checked_tokens/frac` 接近 1、`bit_wise/logprob_diff/max` 为 0，且第二步使用更新后的策略。该检查不覆盖其他词表项或反向梯度。
