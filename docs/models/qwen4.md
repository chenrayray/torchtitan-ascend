# Qwen4-35B-A3B 文本 SFT 与 FP8 导出

实验配方使用官方 [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) 的 `4d35041fcd017a5608bd83bb65388757919d029c`。底座冻结，前反向使用 BF16。LoRA 主参数、累积梯度、AdamW 状态和交叉熵使用 FP32，LoRA 投影使用 BF16。配方适用于本仓当前固定的 TorchTitan 0.4.0 基线，提供单进程接口和 FSDP2 配方。更新 TorchTitan 基线后，应通过其原生 Qwen4 模型重新验证这些配方。生产模型的容量及多卡可用性以对应环境实测为准。

安装按[项目基线](../../INSTALL.md)，本模型使用 `transformers==5.26.0`、`tiktoken` 和 `xgrammar`。训练保留 Transformers Qwen4 的 GDN、索引稀疏注意力、路由专家与 PLE 参考实现。TorchTitan 负责数据、并行、优化和 checkpoint。每个 microbatch 放一个文本样本，上限 2,048 token。训练和导出共用以下 BF16 投影清单。

| 层 | 投影 | 数量 |
| --- | --- | ---: |
| GDN | `linear_attn.in_proj_qkv`、`linear_attn.out_proj` | 60 |
| 索引稀疏注意力 | `self_attn.q_proj`、`self_attn.o_proj` | 20 |

## 准备训练权重

设置 `QWEN4_FP8_SOURCE` 为固定 revision 的完整下载目录。`QWEN4_FP8_MANIFEST` 每行记录一个官方 LFS SHA-256 与分片文件名，以两个空格分隔，按原文件名排序。清单自身的 SHA-256 为 `dc930bbb60fb864a4562b0cfae2e7ad8668d20cc20e74e967ceaf86485cbf19b`。`QWEN4_BF16_WEIGHTS` 指向新的输出目录。

```bash
python -m torchtitan_ascend.models.qwen4.prepare_bf16 \
  --source "$QWEN4_FP8_SOURCE" \
  --manifest "$QWEN4_FP8_MANIFEST" \
  --output "$QWEN4_BF16_WEIGHTS"
```

预处理验证全部源分片。块量化权重在 FP32 应用各自 128×128 尺度后转 BF16，PLE 使用单独的全局尺度。128 个 PLE 分片按行写成一张表供 TorchTitan 读取。原始 FP8 文件保存在源目录中，导出时从源目录复制。

## 训练与恢复

把 `QWEN4_SFT_TOKEN_DATA` 指向预先编码的 SFT JSONL。每行提供 `id`、`input_ids` 和未移位的 `labels`。使用官方聊天编码器生成 token，并把非助手位置标为 `-100`。配方执行一次 next-token 移位并校验掩码。默认每次更新全局消费 8 条样本，250 步配方对应 2,000 条数据。较小的数据集可以沿用训练配置并调整总步数。

正式配方默认将文本 pad 到 2,048 token。核验冻结样本的最大移位后长度后，可通过 `QWEN4_SFT_CONTEXT_LENGTH` 指定能容纳全部样本的固定长度。每步样本数仍为 8，两个短程验证配方各自保留 128 和 2,048 token 的固定长度。

在固定版本的 TorchTitan 源码目录运行以下配置。`NGPU=4` 要求四张已核实健康且可通信的 950DT。

```bash
NGPU=4 ENTRYPOINT=torchtitan_ascend.train \
  MODULE=torchtitan_ascend_recipes.models.qwen4 CONFIG=qwen4_fp8_source_lora_sft \
  ./run_train.sh --output-dir "$QWEN4_RUN_DIR"
```

多卡配方在数据并行网格上按词表行切分冻结的 PLE n-gram 表，并把该参数排除在 FSDP2 的全量聚合之外。查表只交换本批请求的 token 索引和命中的词向量。数据并行各 rank 使用相同的 padding 长度。

单张 950DT 可使用下列配方。仅冻结的 PLE n-gram 表常驻 CPU，哈希索引在 NPU 生成，查表后将结果送回 NPU。配方使用同样的 2,000 条样本和优化设置，去掉每条文本的右侧 padding，对解码层做激活重算，并通过昇腾分组矩阵乘法执行冻结的路由专家。容量和峰值显存以实际运行记录为准。

```bash
NGPU=1 ENTRYPOINT=torchtitan_ascend.train \
  MODULE=torchtitan_ascend_recipes.models.qwen4 CONFIG=qwen4_fp8_source_lora_sft_one_npu \
  ./run_train.sh --output-dir "$QWEN4_RUN_DIR"
```

以相同配置和输出目录重新启动时，TorchTitan 从最新原生 DCP checkpoint 恢复模型、优化器和数据进度。初次加载使用准备好的 BF16 文本权重，冷启动时 LoRA B 矩阵为零。

多卡正式配方保留最近两个可恢复 checkpoint，并在 TensorBoard 中为每个 rank 记录逐步 loss、梯度范数和显存峰值。

## 导出 FP8 与评测

用训练产生的 DCP 目录作为 `QWEN4_TRAINED_CHECKPOINT`。LoRA 默认 rank 8、alpha 16，导出时使用训练对应的参数。

```bash
python -m torchtitan_ascend.models.qwen4.export_fp8 \
  --source "$QWEN4_FP8_SOURCE" \
  --manifest "$QWEN4_FP8_MANIFEST" \
  --checkpoint "$QWEN4_TRAINED_CHECKPOINT" \
  --output "$QWEN4_FP8_EXPORT"
```

导出在 FP32 计算增量，并只回写白名单内的 BF16 权重。四个涉及的分片保留原始头部和张量布局。所有其余张量逐字节校验，未改动分片整文件校验。`qwen4_fp8_lora_export.json` 记录变更范围和校验数。

用同一 vLLM-Ascend 版本对官方原版和导出目录设置 `--additional-config '{"fp8_mode":"native","enable_fused_mc2":0}'`，以运行日志确认加载路径。两组评测固定同一测试集、提示、解码配置和判分规则，并按题目 ID 核对前后结果。所用 vLLM-Ascend 版本需支持 Qwen4 原生 FP8。

## 独立 SemEval 文本 LoRA 配方

此配方在单机八张 950DT 上使用固定的 SemEval-2026 Task 11 Subtask 1。训练只在助手答案位置计算损失，长度为 256。默认完成 99 步，也可选择第 24、60 步作为开发集候选。

在已按 [安装指南](../../INSTALL.md) 准备好的环境中，下载 [固定 FP8 权重](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/4d35041fcd017a5608bd83bb65388757919d029c)，并将 `QWEN4_FP8_SOURCE`、`QWEN4_BF16_WEIGHTS` 和 `QWEN4_RUN_DIR` 设置为绝对路径。以下步骤从该仓提供的数据脚本、训练配置、checkpoint 转换和评估入口完成。

```bash
set -euo pipefail
mkdir -p "$QWEN4_RUN_DIR"
export QWEN4_FP8_MANIFEST="$QWEN4_RUN_DIR/official-fp8.sha256"
hf download Qwen/Qwen4-35B-A3B-FP8 \
  --revision 4d35041fcd017a5608bd83bb65388757919d029c --local-dir "$QWEN4_FP8_SOURCE"
python - "$QWEN4_FP8_MANIFEST" <<'PY'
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
python -m torchtitan_ascend.models.qwen4.prepare_bf16 \
  --source "$QWEN4_FP8_SOURCE" --manifest "$QWEN4_FP8_MANIFEST" --output "$QWEN4_BF16_WEIGHTS"

git clone --no-checkout https://github.com/neuro-symbolic-ai/semeval_2026_task_11.git "$QWEN4_RUN_DIR/semeval"
git -C "$QWEN4_RUN_DIR/semeval" checkout --detach 6f71ea846770f9418c7d2845ec6c25e59f885bd7
export HF_HUB_OFFLINE=1
python -m torchtitan_ascend.models.qwen4.prepare_semeval --semeval "$QWEN4_RUN_DIR/semeval" \
  --model "$QWEN4_FP8_SOURCE" --output "$QWEN4_RUN_DIR/tokens"
export QWEN4_SFT_TOKEN_DATA="$QWEN4_RUN_DIR/tokens/logic-train.jsonl"
```

数据脚本核对官方输入的 SHA-256，删除训练侧与测试正文重复的两条记录，固定 160 条开发题和 792 条实际训练样本，并完整保留 191 道官方测试题。训练使用 rank 8、alpha 16、学习率 `3e-5` 和全局 batch 8。用同一个输出目录依次运行，复用训练器原生 DCP 续训。

```bash
set -euo pipefail
export TORCH_DEVICE_BACKEND_AUTOLOAD=1
for step in 24 60 99; do
  QWEN4_SFT_STOP_STEP="$step" python -m torch.distributed.run --nproc_per_node=8 \
    --rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:0 \
    -m torchtitan_ascend.train --module torchtitan_ascend_recipes.models.qwen4 \
    --config qwen4_fp8_source_lora_semeval --output-dir "$QWEN4_RUN_DIR/trainer"
  python -m torchtitan_ascend.models.qwen4.export_fp8 \
    --source "$QWEN4_FP8_SOURCE" --manifest "$QWEN4_FP8_MANIFEST" \
    --checkpoint "$QWEN4_RUN_DIR/trainer/checkpoint/step-$step" \
    --output "$QWEN4_RUN_DIR/native-step-$step" --rank 8 --alpha 16
done
```

在两个独立端口使用同一 vLLM-Ascend 环境加载官方原版和候选导出模型。固定服务模型名 `qwen4-text-lora`、tokenizer 模式 `qwen4`、`dtype=bfloat16`、`max_model_len=4096` 和 `--additional-config '{"fp8_mode":"native","enable_fused_mc2":0}'`。根据服务日志确认两边实际使用原生 FP8。按开发集准确率选择候选，同分取较早一步，然后把 `LORA_ENDPOINT` 指向锁定的候选，跑完整官方测试集。

```bash
python -m torchtitan_ascend.models.qwen4.evaluate_semeval \
  --data "$QWEN4_RUN_DIR/tokens/logic-test.jsonl" --baseline "$BASE_ENDPOINT" \
  --adapter "$LORA_ENDPOINT" --output "$QWEN4_RUN_DIR/test-paired.json"
```

评测使用相同提示 token、贪心解码、最多 8 个生成 token 和相同的二值答案提取。开发集使用相同入口，将 `--data` 换成 `logic-dev.jsonl`，并为各个候选使用独立的输出文件。

## MXFP4 与 VQ4 全参 SFT（实验性）

两个实验配方使用 TorchTitan Trainer、Grain 数据加载、八卡 FSDP2 和 DCP 检查点。沿用上节固定的 FP8 源版本及 SemEval token 文件。每卡每步一条，移位后上下文固定为 160。MXFP4 消费 792 条、99 步，VQ4 消费前 512 条、64 步。

| 配方 | 专家训练计算 | 学习率 |
| --- | --- | --- |
| MXFP4 | 正向为原生 MXFP8 激活与 MXFP4 权重，反向为 BF16 | 全部 `3e-6` |
| VQ4 | 固定码本、G32 和 3-bit 尺度差约束 W2，按同一侧车约束 W4/W8，专家前反向为 BF16 | 非专家 `3e-6`，W2 `2e-4`，W4/W8 `2e-5` |

两条配方均预热 8 步。主权重、AdamW 状态和梯度归约使用 FP32。PLE 按词表维分片，查表输出及其梯度在卡间用 BF16 通信。此实现的 PLE 分片放在 NPU，需在 8 张 Ascend 950DT 上复核峰值显存和训练数值。

MXFP4 使用上节准备的 `QWEN4_BF16_WEIGHTS`。VQ4 从[同格式 PTQ 底座](https://huggingface.co/ai-v5/Qwen4-35B-A3B-Ascend-2bit-VQ4-PTQ)准备初始权重。先在下载目录执行 `sha256sum -c SHA256SUMS`，然后解码侧车以加载检查点。训练时从原始侧车读取量化约束。

```bash
export HF_HUB_OFFLINE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=1
export QWEN4_VQ4_EXPERTS="$VQ4_PTQ/experts"
python -m torchtitan_ascend.models.qwen4.prepare_vq4 \
  --source "$VQ4_PTQ" --output "$VQ4_BF16"

for mode in mxfp4 vq4; do
  weights="$QWEN4_BF16_WEIGHTS"
  if [ "$mode" = vq4 ]; then weights="$VQ4_BF16"; fi
  QWEN4_BF16_WEIGHTS="$weights" python -m torch.distributed.run --nproc_per_node=8 \
    --rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:0 \
    -m torchtitan_ascend.train --module torchtitan_ascend_recipes.models.qwen4 \
    --config "qwen4_35b_a3b_${mode}_semeval_sft" --output-dir "$QWEN4_RUN_DIR/$mode"
done
```

可设置 `QWEN4_SFT_STOP_STEP=2` 做短程验证，再使用同一输出目录和默认步数续训。DCP 保存 FP32 主权重和优化器状态。原始独立真机实验的打包权重和评分见 [MXFP4-SFT](https://huggingface.co/ai-v5/Qwen4-35B-A3B-Ascend-MXFP4-SFT) 和 [VQ4-SFT](https://huggingface.co/ai-v5/Qwen4-35B-A3B-Ascend-2bit-VQ4-SFT)，本配方待八卡复跑。

## 验证入口

```bash
python -m pytest --noconftest tests/unit_tests/cpu/models/test_qwen4_lora.py
python -m pytest --noconftest tests/unit_tests/cpu/models/test_qwen4_quantized_sft.py
QWEN4_BF16_WEIGHTS="$QWEN4_BF16_WEIGHTS" \
QWEN4_REFERENCE_WEIGHTS="$QWEN4_REFERENCE_WEIGHTS" \
  python -m pytest --noconftest -s tests/integration_tests/test_qwen4_reference.py
```

第二条对齐固定文本的 logits 和 FP32 loss。`QWEN4_REFERENCE_WEIGHTS` 使用同一 FP8 revision 独立反量化的 Transformers checkpoint。真实 NPU 验证记录步数、显存峰值、LoRA 实际更新、冻结权重、重载与续训结果。

八卡上的真实权重短程入口使用 128 token 的 microbatch，每卡每步一条，共两步。`QWEN4_SFT_TOKEN_DATA` 指向至少 16 条由官方聊天编码器生成的短文本，可独立于正式训练样本。配方载入完整 BF16 底座，将每个 rank 的峰值活跃和预留显存写入 TensorBoard，并跳过大模型 checkpoint 保存。

```bash
NGPU=8 ENTRYPOINT=torchtitan_ascend.train \
  MODULE=torchtitan_ascend_recipes.models.qwen4 CONFIG=qwen4_fp8_source_lora_probe \
  ./run_train.sh --output-dir "$QWEN4_PROBE_DIR"
```
