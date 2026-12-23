# `torchtitan_ascend/patches/` 局部规范

本目录仅存放无法通过上游配置、`@override` 或正式扩展接口解决、且已获 SIG 准入的局部运行时补丁。新增补丁前必须先核对 [`docs/maintenance.md`](../../docs/maintenance.md#补丁准入与退出) 与 [`README.md`](README.md)。

## 准入与隔离规则

1. **能用扩展点绝不打补丁。** 模型组件、损失函数（如 `trainer.loss.loss_fn`）、图编译 pass（`PASS_PIPELINE_REGISTRY`）、内存策略（`MEMORY_POLICY_REGISTRY`）和优化器钩子均应走正式接口或 `@override`。新增运行时补丁必须同步登记 [`README.md`](README.md)，说明根因、影响范围和上游退出条件。
2. **公开补丁与按需私有补丁严格分离。**
   - **公开补丁**（由 `torchtitan_ascend.setup()` 自动发现）：放在根目录或一级分类目录的公开模块（或二级补丁包 `__init__.py`），目标若是可选编译后端须传 `deferred=True`。模块顶层不得导入可选外部运行时或查询硬件。
   - **按需私有补丁**（文件名以 `_` 开头，如 [`distributed/_hyper_parallel_fsdp.py`](distributed/_hyper_parallel_fsdp.py)）：**严禁在模块顶层使用 `@patch(...)` 装饰器**！因为 `@patch` 在模块被 `import` 的瞬间就会写入全局 `_REGISTRY`，导致后续任意调用 `torchtitan_ascend.setup()` 时无条件触发该补丁并污染其他流程或引发 `ModuleNotFoundError`。
3. **按需私有补丁标准写法（正例模板）。** 必须在显式安装函数内先完成依赖与硬件条件校验，再通过 `@functools.cache` 注册一次闭包并立即调用安装：

```python
from functools import cache

from torchtitan_ascend.patches.registry import patch


@cache
def _build_feature_patches():
    return (
        patch(target="optional_pkg.module:TargetClass.method", kind="replace")(
            _replacement
        ),
    )


def apply_feature_patches() -> None:
    """Install once in the worker process after validating runtime prerequisites."""
    for install in _build_feature_patches():
        install()
```

## 提交前必跑检查

```bash
pre-commit run architecture-contracts --all-files
```
