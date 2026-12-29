# TorchFT容错训练

以下用例以Qwen3调试模型为例，由Lighthouse协调各副本形成`quorum`，确定参与当前训练步的副本。每个副本通过`torchrun`启动，使用FSDP进行分片。

## 准备环境

按[torchtitan-ascend安装指南](../../../INSTALL.md)完成基础环境和训练资源的准备。在torchtitan-ascend仓库根目录执行以下命令安装torchft和torchft-ascend。

```bash
uv pip install -c constraints.txt --override overrides.txt -e '.[ft]'
```

在每个终端加载CANN环境并激活同一个Python环境。以下命令检查当前环境能否加载NPU后端和TorchFT插件，以及能否找到启动命令。

```bash
python -c "import torch_npu, torchft, torchft_ascend, torchtitan_ascend"
command -v torchft_lighthouse
command -v torchrun
```

以下示例使用多个终端，工作目录均为`torchtitan_ascend/experiments/torchft`。同一用例的各副本共享输出目录（相对于仓库根目录）。重新测试时请更换目录，避免加载旧检查点。

`FT_NPUS_PER_REPLICA`指定每个副本使用的NPU数量，默认为2。以下示例在单机上模拟多个训练副本，通过`ASCEND_RT_VISIBLE_DEVICES`为各副本指定互不重叠的NPU编号，避免设备冲突。每个副本独占一台机器时，无需设置`ASCEND_RT_VISIBLE_DEVICES`。

## 双副本训练（用例1）

两个副本各使用两张NPU，通过TorchFT同步梯度。

```bash
# 终端1，启动Lighthouse
torchft_lighthouse --min_replicas 2 --quorum_tick_ms 100 --join_timeout_ms 10000

# 终端2，使用NPU 0、1启动副本0
FT_NPUS_PER_REPLICA=2 ASCEND_RT_VISIBLE_DEVICES=0,1 \
CONFIG=qwen3_ft_replica_0 bash ./scripts/run_train.sh

# 终端3，使用NPU 2、3启动副本1
FT_NPUS_PER_REPLICA=2 ASCEND_RT_VISIBLE_DEVICES=2,3 \
CONFIG=qwen3_ft_replica_1 bash ./scripts/run_train.sh
```

查看终端2和终端3的日志，确认两个副本均完成训练（默认10步）。本用例的默认输出目录为`outputs/ft_manual`。

## 降级续训与重入（用例2）

副本1退出后，副本0独立续训。副本1重启后，从副本0同步训练状态并重新加入训练。

```bash
# 终端1，启动Lighthouse
torchft_lighthouse --min_replicas 1 --quorum_tick_ms 100 --join_timeout_ms 10000

# 终端2，使用NPU 0、1启动副本0
FT_MIN_REPLICA_SIZE=1 TORCHFT_OUT_DIR=outputs/ft_rejoin \
FT_NPUS_PER_REPLICA=2 ASCEND_RT_VISIBLE_DEVICES=0,1 \
CONFIG=qwen3_ft_replica_0 bash ./scripts/run_train.sh

# 终端3，使用NPU 2、3启动副本1
FT_MIN_REPLICA_SIZE=1 TORCHFT_OUT_DIR=outputs/ft_rejoin \
FT_NPUS_PER_REPLICA=2 ASCEND_RT_VISIBLE_DEVICES=2,3 \
CONFIG=qwen3_ft_replica_1 bash ./scripts/run_train.sh
```

1. 等两个副本开始训练后，在终端3按`Ctrl+C`停止副本1。
2. 查看终端2的日志，确认副本0的训练步数继续递增。
3. 在副本0训练结束前，在终端3重新执行副本1的启动命令。确认日志中出现`Loaded state dict`，并对照两个终端的日志，确认两个副本的训练步数同步递增。

## 中途扩容（用例3）

数据按三个副本划分。副本0和副本1先形成`quorum`并开始训练，副本2中途加入并追上训练进度。

```bash
# 终端1，启动Lighthouse
torchft_lighthouse --min_replicas 2 --quorum_tick_ms 100 --join_timeout_ms 10000

# 终端2，使用NPU 0、1启动副本0
FT_GROUP_SIZE=3 FT_MIN_REPLICA_SIZE=2 TORCHFT_OUT_DIR=outputs/ft_scale_out \
FT_NPUS_PER_REPLICA=2 ASCEND_RT_VISIBLE_DEVICES=0,1 \
CONFIG=qwen3_ft_replica_0 bash ./scripts/run_train.sh

# 终端3，使用NPU 2、3启动副本1
FT_GROUP_SIZE=3 FT_MIN_REPLICA_SIZE=2 TORCHFT_OUT_DIR=outputs/ft_scale_out \
FT_NPUS_PER_REPLICA=2 ASCEND_RT_VISIBLE_DEVICES=2,3 \
CONFIG=qwen3_ft_replica_1 bash ./scripts/run_train.sh

# 终端4，等前两个副本开始训练后，使用NPU 4、5启动副本2
FT_GROUP_SIZE=3 FT_MIN_REPLICA_SIZE=2 TORCHFT_OUT_DIR=outputs/ft_scale_out \
FT_NPUS_PER_REPLICA=2 ASCEND_RT_VISIBLE_DEVICES=4,5 \
CONFIG=qwen3_ft_replica_2 bash ./scripts/run_train.sh
```

查看终端4的日志，确认副本2加载训练状态（`Loaded state dict`）。对照三个副本的日志，确认副本2与前两个副本的训练步数一致，且持续递增。
