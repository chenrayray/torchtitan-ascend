# SPDX-License-Identifier: BSD-3-Clause
"""Apply registered runtime patches before entering TorchTitan."""

from __future__ import annotations

_configured: bool | None = None


def setup(*, apply_patches: bool = True) -> None:
    """Initialize once; repeated calls must use the same options."""
    global _configured
    if _configured is not None:
        if _configured != apply_patches:
            raise RuntimeError(
                "setup() was already called with a different apply_patches value"
            )
        return

    if apply_patches:
        from torchtitan_ascend.patches import apply_all

        apply_all()
    _configured = apply_patches


def qwen4_dispatcher_context(dispatcher):
    """Limit the proxy workaround to vLLM engine construction."""
    from torchtitan_ascend.patches.rl._qwen4 import skip_context_proxies

    return skip_context_proxies(dispatcher)


def setup_qwen4_rollout(*, prefill, projection, attention) -> None:
    """Install Qwen4 kernels only in the dedicated generator process."""
    from torchtitan_ascend.patches.rl._qwen4 import rollout_patches

    for install in rollout_patches(
        prefill=prefill, projection=projection, attention=attention
    ):
        install()
