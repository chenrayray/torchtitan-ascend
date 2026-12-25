# Qwen4-35B-A3B 文本 SFT 与 FP8 导出

实验配方使用官方 [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) 的 `4d35041fcd017a5608bd83bb65388757919d029c`。底座冻结，前反向使用 BF16。LoRA 主参数、累积梯度、AdamW 状态和交叉熵使用 FP32，LoRA 投影使用 BF16。配方适用于本仓当前固定的 TorchTitan 0.4.0 基线，提供单进程接口和 FSDP2 配方。更新 TorchTitan 基线后，应通过其原生 Qwen4 模型重新验证这些配方。生产模型的容量及多卡可用性以对应环境实测为准。

完成[基础安装](../../INSTALL.md)后，在 `torchtitan-ascend/` 根目录执行后续命令。本模型还需要 `transformers>=5.26.0`、`tiktoken` 和 `xgrammar`。

训练保留 Transformers Qwen4 的 GDN、索引稀疏注意力、路由专家与 PLE 参考实现。TorchTitan 负责数据、并行、优化和 checkpoint。每个 microbatch 放一个文本样本，上限 2,048 token。训练和导出共用以下 BF16 投影清单。

| 层 | 投影 | 数量 |
| --- | --- | ---: |
| GDN | `linear_attn.in_proj_qkv`、`linear_attn.out_proj` | 60 |
| 索引稀疏注意力 | `self_attn.q_proj`、`self_attn.o_proj` | 20 |

## 准备训练权重

用 `qwen4_dir` 指定保存权重、数据和训练结果的绝对路径。将 `/path/to/qwen4-work` 换成实际路径。

```bash
qwen4_dir=/path/to/qwen4-work
mkdir -p "$qwen4_dir"
```

将固定 revision 的完整权重放在 `$qwen4_dir/fp8/`，准备 `$qwen4_dir/official-fp8.sha256` 清单。清单每行包含一个官方 LFS SHA-256、两个空格和分片文件名，按文件名排序。清单自身的 SHA-256 为 `dc930bbb60fb864a4562b0cfae2e7ad8668d20cc20e74e967ceaf86485cbf19b`。下载和生成清单的命令见[独立 SemEval 文本 LoRA 配方](#独立-semeval-文本-lora-配方)。

```bash
python -m torchtitan_ascend.experiments.sft.qwen4.prepare_bf16 \
  --source "$qwen4_dir/fp8" \
  --manifest "$qwen4_dir/official-fp8.sha256" \
  --output "$qwen4_dir/bf16"
```

预处理验证全部源分片。块量化权重在 FP32 应用各自 128×128 尺度后转 BF16，PLE 使用单独的全局尺度。128 个 PLE 分片按行写成一张表供 TorchTitan 读取。原始 FP8 文件保存在源目录中，导出时从源目录复制。

## 训练与恢复

将预先编码的 SFT JSONL 放在 `$qwen4_dir/tokens/train.jsonl`。每行提供 `id`、`input_ids` 和未移位的 `labels`。使用官方聊天编码器生成 token，并把非助手位置标为 `-100`。配方执行一次 next-token 移位并校验掩码。默认每次更新全局消费 8 条样本，250 步配方对应 2,000 条数据。较小的数据集可以沿用训练配置并调整总步数。

正式配方默认将文本 pad 到 2,048 token。核验冻结样本的最大移位后长度后，可通过 `QWEN4_SFT_CONTEXT_LENGTH` 指定能容纳全部样本的固定长度。每步样本数仍为 8，两个短程验证配方各自保留 128 和 2,048 token 的固定长度。

下方命令中的 `QWEN4_BF16_WEIGHTS` 须为绝对路径（TorchTitan 加载初始 checkpoint 时要求）；`NGPU=4` 需要四张可通信的 950DT。

```bash
QWEN4_BF16_WEIGHTS="$qwen4_dir/bf16" QWEN4_SFT_TOKEN_DATA="$qwen4_dir/tokens/train.jsonl" \
NGPU=4 ENTRYPOINT=torchtitan_ascend.train \
  MODULE=torchtitan_ascend_recipes.experiments.sft.qwen4 CONFIG=qwen4_fp8_source_lora_sft \
  ./run_train.sh --output-dir "$qwen4_dir/outputs/lora"
```

多卡配方在数据并行网格上按词表行切分冻结的 PLE n-gram 表，并把该参数排除在 FSDP2 的全量聚合之外。查表只交换本批请求的 token 索引和命中的词向量。数据并行各 rank 使用相同的 padding 长度。

单张 950DT 可使用下列配方。仅冻结的 PLE n-gram 表常驻 CPU，哈希索引在 NPU 生成，查表后将结果送回 NPU。配方使用同样的 2,000 条样本和优化设置，去掉每条文本的右侧 padding，对解码层做激活重算，并通过昇腾分组矩阵乘法执行冻结的路由专家。容量和峰值显存以实际运行记录为准。

```bash
QWEN4_BF16_WEIGHTS="$qwen4_dir/bf16" QWEN4_SFT_TOKEN_DATA="$qwen4_dir/tokens/train.jsonl" \
NGPU=1 ENTRYPOINT=torchtitan_ascend.train \
  MODULE=torchtitan_ascend_recipes.experiments.sft.qwen4 CONFIG=qwen4_fp8_source_lora_sft_one_npu \
  ./run_train.sh --output-dir "$qwen4_dir/outputs/lora-one-npu"
```

以相同配置和输出目录重新启动时，TorchTitan 从最新原生 DCP checkpoint 恢复模型、优化器和数据进度。初次加载使用准备好的 BF16 文本权重，冷启动时 LoRA B 矩阵为零。

多卡正式配方保留最近两个可恢复 checkpoint，并在 TensorBoard 中为每个 rank 记录逐步 loss、梯度范数和显存峰值。

## 导出 FP8 与评测

示例导出第 250 步的 DCP checkpoint。可按实际保存的步数替换该目录。LoRA 默认 rank 8、alpha 16，导出时使用训练对应的参数。

```bash
python -m torchtitan_ascend.experiments.sft.qwen4.export_fp8 \
  --source "$qwen4_dir/fp8" \
  --manifest "$qwen4_dir/official-fp8.sha256" \
  --checkpoint "$qwen4_dir/outputs/lora/checkpoint/step-250" \
  --output "$qwen4_dir/fp8-export"
```

导出在 FP32 计算增量，并只回写白名单内的 BF16 权重。四个涉及的分片保留原始头部和张量布局。所有其余张量逐字节校验，未改动分片整文件校验。`qwen4_fp8_lora_export.json` 记录变更范围和校验数。

用同一 vLLM-Ascend 版本对官方原版和导出目录设置 `--additional-config '{"fp8_mode":"native","enable_fused_mc2":0}'`，以运行日志确认加载路径。两组评测固定同一测试集、提示、解码配置和判分规则，并按题目 ID 核对前后结果。所用 vLLM-Ascend 版本需支持 Qwen4 原生 FP8。

## 独立 SemEval 文本 LoRA 配方

此配方在单机八张 950DT 上使用固定的 SemEval-2026 Task 11 Subtask 1。训练只在助手答案位置计算损失，长度为 256。默认完成 99 步，也可选择第 24、60 步作为开发集候选。

下载[固定 FP8 权重](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/4d35041fcd017a5608bd83bb65388757919d029c)、生成清单并转换为 BF16。已有上述产物时，从克隆 SemEval 数据集开始。

```bash
set -euo pipefail
hf download Qwen/Qwen4-35B-A3B-FP8 \
  --revision 4d35041fcd017a5608bd83bb65388757919d029c --local-dir "$qwen4_dir/fp8"
python - "$qwen4_dir/official-fp8.sha256" <<'PY'
import hashlib
import sys
from pathlib import Path
from huggingface_hub import HfApi

info = HfApi().model_info('Qwen/Qwen4-35B-A3B-FP8',
                          revision='4d35041fcd017a5608bd83bb65388757919d029c',
                          files_metadata=True)
weights = sorted((entry.rfilename, entry.lfs.sha256) for entry in info.siblings
                 if entry.rfilename.endswith('.safetensors'))
data = ''.join(f'{digest}  {name}\n' for name, digest in weights).encode()
if hashlib.sha256(data).hexdigest() != 'dc930bbb60fb864a4562b0cfae2e7ad8668d20cc20e74e967ceaf86485cbf19b':
    raise ValueError('Unexpected Qwen4 FP8 weight manifest')
Path(sys.argv[1]).write_bytes(data)
PY
python -m torchtitan_ascend.experiments.sft.qwen4.prepare_bf16 \
  --source "$qwen4_dir/fp8" --manifest "$qwen4_dir/official-fp8.sha256" --output "$qwen4_dir/bf16"

git clone --no-checkout https://github.com/neuro-symbolic-ai/semeval_2026_task_11.git "$qwen4_dir/semeval"
git -C "$qwen4_dir/semeval" checkout --detach 6f71ea846770f9418c7d2845ec6c25e59f885bd7
export HF_HUB_OFFLINE=1
python -m torchtitan_ascend.experiments.sft.qwen4.prepare_semeval --semeval "$qwen4_dir/semeval" \
  --model "$qwen4_dir/fp8" --output "$qwen4_dir/semeval-tokens"
```

数据脚本核对官方输入的 SHA-256，删除训练侧与测试正文重复的两条记录，固定 160 条开发题和 792 条实际训练样本，并完整保留 191 道官方测试题。训练使用 rank 8、alpha 16、学习率 `3e-5` 和全局 batch 8。用同一个输出目录依次运行，复用训练器原生 DCP 续训。

```bash
set -euo pipefail
for step in 24 60 99; do
  QWEN4_BF16_WEIGHTS="$qwen4_dir/bf16" QWEN4_SFT_TOKEN_DATA="$qwen4_dir/semeval-tokens/logic-train.jsonl" \
  QWEN4_SFT_STOP_STEP="$step" python -m torch.distributed.run --nproc_per_node=8 \
    --rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:0 \
    -m torchtitan_ascend.train --module torchtitan_ascend_recipes.experiments.sft.semeval \
    --config qwen4_fp8_source_lora_semeval --output-dir "$qwen4_dir/trainer"
  python -m torchtitan_ascend.experiments.sft.qwen4.export_fp8 \
    --source "$qwen4_dir/fp8" --manifest "$qwen4_dir/official-fp8.sha256" \
    --checkpoint "$qwen4_dir/trainer/checkpoint/step-$step" \
    --output "$qwen4_dir/native-step-$step" --rank 8 --alpha 16
done
```

在两个独立端口使用同一 vLLM-Ascend 环境加载官方原版和候选导出模型。固定服务模型名 `qwen4-text-lora`、tokenizer 模式 `qwen4`、`dtype=bfloat16`、`max_model_len=4096` 和 `--additional-config '{"fp8_mode":"native","enable_fused_mc2":0}'`。根据服务日志确认两边实际使用原生 FP8。按开发集准确率选择候选，同分取较早一步，然后把 `LORA_ENDPOINT` 指向锁定的候选，跑完整官方测试集。

```bash
python -m torchtitan_ascend.experiments.sft.qwen4.evaluate_semeval \
  --data "$qwen4_dir/semeval-tokens/logic-test.jsonl" --baseline "$BASE_ENDPOINT" \
  --adapter "$LORA_ENDPOINT" --output "$qwen4_dir/test-paired.json"
```

评测使用相同提示 token、贪心解码、最多 8 个生成 token 和相同的二值答案提取。开发集使用相同入口，将 `--data` 换成 `$qwen4_dir/semeval-tokens/logic-dev.jsonl`，并为各个候选使用独立的输出文件。

## 量化全参 SFT（实验性）

### MXFP4 与 VQ4

两个实验配方使用 TorchTitan Trainer、Grain 数据加载、八卡 FSDP2 和 DCP 检查点。沿用上节固定的 FP8 源版本及 SemEval token 文件。每卡每步一条，移位后上下文固定为 160。MXFP4 消费 792 条、99 步，VQ4 消费前 512 条、64 步。

| 配方 | 专家训练计算 | 学习率 |
| --- | --- | --- |
| MXFP4 | 正向为原生 MXFP8 激活与 MXFP4 权重，反向为 BF16 | 全部 `3e-6` |
| VQ4 | 固定码本、G32 和 3-bit 尺度差约束 W2，按同一侧车约束 W4/W8，专家前反向为 BF16 | 非专家 `3e-6`，W2 `2e-4`，W4/W8 `2e-5` |

两条配方均预热 8 步。主权重、AdamW 状态和梯度归约使用 FP32。PLE 按词表维分片，查表输出及其梯度在卡间用 BF16 通信。此实现的 PLE 分片放在 NPU，需在 8 张 Ascend 950DT 上复核峰值显存和训练数值。

MXFP4 使用上节准备的 `$qwen4_dir/bf16/`。VQ4 从[同格式 PTQ 底座](https://huggingface.co/ai-v5/Qwen4-35B-A3B-Ascend-2bit-VQ4-PTQ)准备初始权重。将下载内容放在 `$qwen4_dir/vq4-ptq/`，校验后解码侧车以加载检查点。训练时从原始侧车读取量化约束。

```bash
export HF_HUB_OFFLINE=1
(cd "$qwen4_dir/vq4-ptq" && sha256sum -c SHA256SUMS)
python -m torchtitan_ascend.experiments.sft.qwen4.prepare_vq4 \
  --source "$qwen4_dir/vq4-ptq" --output "$qwen4_dir/vq4-bf16"

for mode in mxfp4 vq4; do
  weights=bf16
  if [ "$mode" = vq4 ]; then weights=vq4-bf16; fi
  QWEN4_BF16_WEIGHTS="$qwen4_dir/$weights" QWEN4_SFT_TOKEN_DATA="$qwen4_dir/semeval-tokens/logic-train.jsonl" \
  QWEN4_VQ4_EXPERTS="$qwen4_dir/vq4-ptq/experts" python -m torch.distributed.run --nproc_per_node=8 \
    --rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:0 \
    -m torchtitan_ascend.train --module torchtitan_ascend_recipes.experiments.sft.semeval \
    --config "qwen4_35b_a3b_${mode}_semeval_sft" --output-dir "$qwen4_dir/outputs/$mode"
done
```

可设置 `QWEN4_SFT_STOP_STEP=2` 做短程验证，再使用同一输出目录和默认步数续训。DCP 保存 FP32 主权重和优化器状态。原始独立真机实验的打包权重和评分见 [MXFP4-SFT](https://huggingface.co/ai-v5/Qwen4-35B-A3B-Ascend-MXFP4-SFT) 和 [VQ4-SFT](https://huggingface.co/ai-v5/Qwen4-35B-A3B-Ascend-2bit-VQ4-SFT)，本配方待八卡复跑。

### 原生 MXFP8 与 BF16 反向对照

两条配方共用同一个正向实现，只切换路由专家 `gate_up_proj` 和 `down_proj` 的反向计算。两者均为全参训练，保持注意力、路由、共享专家和 PLE 的现有精度策略。这里的 MXFP8 描述矩阵乘的操作数精度。模型仍从上节准备的 `$qwen4_dir/bf16/` 加载，DCP 保存 FP32 主权重和训练状态。

| 运算 | `mxfp8` | `mxfp8_bf16_backward` |
| --- | --- | --- |
| 正向 `X @ W.T` | MXFP8，输出 BF16 | 同左 |
| 输入梯度 `dY @ W` | MXFP8，输出 BF16 | BF16 矩阵乘 |
| 权重梯度 `dY.T @ X` | MXFP8，输出 FP32 | BF16 矩阵乘，结果转 FP32 |

专家权重用独立的 FSDP2 包装保留 FP32。直接将每个 32×32 权重块量化为 E4M3，同一块的正向和转置共用相同的 E8M0 指数。输入和输出梯度按行分组，每组 32 个元素，分别使用 `scale_alg=0` 和 `1`。计算 MXFP8 权重梯度前，把每位专家的 token 数补齐到 32 的倍数，对两个操作数的 token 维做相同的归一化 Hadamard 变换。该变换在量化前保持内积不变。两条路径均按路由位置以 FP32 累加同一 token 的输入梯度。

在 Ascend 950 上使用提供 `npu_dynamic_mx_quant` 和 `npu_quant_matmul` 的 torch_npu。每条配方独立使用 8 个 FSDP2 rank，固定种子 139、上下文 160、全局 batch 8。按训练文件顺序消费 792 条，AdamW 学习率预热 8 步至 `3e-6`，共 99 步。请为两条路径指定各自全新的输出目录，先比较首次更新前的完整精度 loss。若首步不同，先核对权重、样本、初始化、恢复位置和正向配置，再比较更新后的轨迹。

按约 555 亿个可训练参数（含 PLE）估算，每卡仅 FP32 权重、梯度和两份 AdamW 状态约需 103 GiB，尚未计入激活与临时缓冲区。下例在两组中都启用融合 AdamW 和状态交换，运行前按[安装指南](../../INSTALL.md#可选依赖)安装 HyperParallel。使用常规 AdamW 时，将 `QWEN4_MXFP8_OPTIMIZER_SWAP` 设为 `0`。交换需要额外主机内存，两种配置的八卡峰值及长期收敛仍待验证。

```bash
set -euo pipefail
export HF_HUB_OFFLINE=1
export QWEN4_MXFP8_OPTIMIZER_SWAP=1
export QWEN4_SFT_STOP_STEP=2
for mode in mxfp8_bf16_backward mxfp8; do
  QWEN4_BF16_WEIGHTS="$qwen4_dir/bf16" QWEN4_SFT_TOKEN_DATA="$qwen4_dir/semeval-tokens/logic-train.jsonl" \
  python -m torch.distributed.run --nproc_per_node=8 \
    --rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:0 --local-addr=127.0.0.1 \
    -m torchtitan_ascend.train --module torchtitan_ascend_recipes.experiments.sft.semeval \
    --config "qwen4_35b_a3b_${mode}_semeval_sft" --output-dir "$qwen4_dir/outputs/$mode"
done
```

执行 `unset QWEN4_SFT_STOP_STEP` 后，仅重跑上面的循环即可从各自的 DCP 续训至 99 步。对照时固定优化器后端。单卡算子测试使用合成输入和真实专家投影宽度，检查正向一致性及两种反向与 FP32 参考的相对 L2 误差。整模评测需要另行加载训练后的主权重并使用同精度的未训练模型作对照。

## 验证入口

```bash
python -m pytest tests/torchtitan-ascend/unit_tests/cpu/experiments/sft/qwen4/
python -m pytest -rs -s tests/torchtitan-ascend/unit_tests/gpu/experiments/sft/qwen4/test_qwen4_mxfp8_npu.py
python -m torch.distributed.run --nproc_per_node=8 --local-addr=127.0.0.1 \
  --rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:0 -m pytest -rs -s \
  tests/torchtitan-ascend/unit_tests/gpu/experiments/sft/qwen4/test_qwen4_mxfp8_fsdp.py
QWEN4_BF16_WEIGHTS="$qwen4_dir/bf16" QWEN4_REFERENCE_WEIGHTS="$qwen4_dir/reference" \
  python -m pytest -s tests/torchtitan-ascend/integration_tests/test_qwen4_reference.py
```

八卡测试在合成专家模块上检查嵌套 FSDP2 下的梯度、首步 loss 和两步 AdamW 更新。最后一条命令对齐固定文本的 logits 和 FP32 loss。`$qwen4_dir/reference/` 存放用同一 FP8 revision 独立反量化的 Transformers checkpoint。真实 NPU 验证记录步数、显存峰值、LoRA 实际更新、冻结权重、重载与续训结果。

八卡真实权重短程配方使用 128 token 的 microbatch，每卡每步一条，共两步。将至少 16 条由官方聊天编码器生成的短文本保存为 `$qwen4_dir/tokens/probe.jsonl`，可独立于正式训练样本。配方载入完整 BF16 底座，将每个 rank 的峰值活跃和预留显存写入 TensorBoard，并跳过大模型 checkpoint 保存。

```bash
QWEN4_BF16_WEIGHTS="$qwen4_dir/bf16" QWEN4_SFT_TOKEN_DATA="$qwen4_dir/tokens/probe.jsonl" \
NGPU=8 ENTRYPOINT=torchtitan_ascend.train \
  MODULE=torchtitan_ascend_recipes.experiments.sft.qwen4 CONFIG=qwen4_fp8_source_lora_probe \
  ./run_train.sh --output-dir "$qwen4_dir/outputs/probe"
```
