# `torchtitan_ascend/experiments/` 局部规范

本目录承载实验性训练子系统（如 `rl/`、`graph_trainer/`、`torchft/`），配套实验配方位于 `torchtitan_ascend_recipes/{rl,graph_trainer,torchft}/`。

## 隔离与归属规则

1. **单向依赖，严禁反向污染公开层。**
   - `experiments/<特性>/` 可以复用 `torchtitan_ascend.{config,device,models,overrides}` 的公开能力；
   - 公开层（`config/`、`device.py`、`extensions/`、`models/`、`overrides/`、`patches/`、`torchtitan_ascend_recipes/models/`）**严禁导入 `experiments/`**（由 `pre-commit/check_architecture.py` 强制阻断）。
2. **实验专属适配留在 `experiments/<特性>/` 内。**
   - 凡是不含 `@override`、强依赖实验运行栈（如 `vllm`、`vllm_ascend`、`monarch`、`torchft`）或绑定特定实验假设（如固定单槽序列长度、特定 TP 归约树对齐、生成端 worker 数值替换）的模块，一律放在对应的 `torchtitan_ascend/experiments/<特性>/` 子目录中，**不得塞入公开 `torchtitan_ascend/overrides/` 或全局 `torchtitan_ascend/patches/`**。
3. **优先使用上游扩展接口。**
   - 在实验栈内同样遵守上游扩展接缝（例如通过 `Controller.Config`、`trainer.loss.loss_fn`、`generator.engine` 注入自定义实现），避免复制整套 `Trainer` 或跨模块拷贝 `_spawn_npu_mesh` 等进程编排代码。
4. **配置单一真源与异常容错。**
   - 数据集路径、`hf_assets_path` 等运行参数通过组件的 `Config` 字段显式传入，不在组件 `__init__` 中隐式读取 `os.environ`。
   - 奖励函数、采样解析与多进程生命周期（如 `vLLM` + `Monarch` 退出阶段）须覆盖空回合/截断回合与异常退出的容错，并在对应模型或特性文档中完整记录自定义依赖版本与构建入口。

## 提交前必跑检查

```bash
pre-commit run architecture-contracts --all-files
```
