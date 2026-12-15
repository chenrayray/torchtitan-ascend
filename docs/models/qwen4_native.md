# Qwen4-35B-A3B 原生预训练

## 1. 模型概述

Qwen4-35B-A3B 的 35B 指不含 PLE 的参数（约 34.5B），加上 21.0B 的 embed/PLE 表后总参数为 55.5B；模型共 40 层（10 QSA + 30 GDN），256 个路由专家 top-8 + 1 个共享专家，词表 248,320。本仓实现位于 `torchtitan_ascend/models/qwen4_native/`，复用 [Qwen3.8-Flash-Next](qwen3_8_flash_next.md) 的 decoder，仅新增 flavor、host PLE 与 QSA 融合路径。

## 2. 模型规格与配方

| flavor | 参数量 | 上下文 | MODULE | RECIPE |
|---|---|---|---|---|
| `35B-A3B` | 55.5B（含 21B PLE） | 4096 | `torchtitan_ascend_recipes.models.qwen4_native` | `qwen4_35b_a3b` |
| `35B-A3B_mm` | 55.5B（含 21B PLE）+ 视觉编码器 | 4096 | 同上 | 未提供 |

`qwen4_35b_a3b` 使用 C4-test、FSDP8 + EP8、每 rank 8192 token/microbatch、GA=1、bf16 计算 + fp32 master、lr 1e-5。PLE 表及其 Adam 状态驻留 host，单卡节省约 30.7 GB 显存；QSA 走 `npu_fusion_attention` 融合路径，长序列回退分块 reference。

## 3. 环境与数据

依赖与 [Qwen3.8-Flash-Next](qwen3_8_flash_next.md) 相同。默认使用 `./tests/assets/` 下的 C4-test 数据，tokenizer 从 `./assets/hf/Qwen4-35B-A3B` 读取（可通过 `hf_assets_path` 参数覆盖）。

## 4. 启动训练

```bash
NGPU=8 ENTRYPOINT=torchtitan_ascend.train \
  MODULE=torchtitan_ascend_recipes.models.qwen4_native \
  CONFIG=qwen4_35b_a3b ./run_train.sh
```

配方默认 seq 4096、每 rank 8192 token/microbatch、10 步，随机初始化；`seq_len`、`tokens_per_microbatch`、`steps`、`lr` 是配方参数，可在调用处覆盖。

## 5. 约束

- 仅验证 FSDP2 + EP；TP/PP/CP/SP 未验证，TP 下 DistMuon 会直接报错。
- QSA fusion 在 `T > 16384` 时回退分块 reference。
- `35B-A3B_mm` 只有 flavor、没有配方；未做图捕获与真实 HF 权重加载验证。
