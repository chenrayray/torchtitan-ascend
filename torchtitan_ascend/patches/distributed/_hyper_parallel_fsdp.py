# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Huawei Technologies Co., Ltd
"""Install the Torch storage adapter when HyperParallel FSDP is selected."""

from functools import cache

from torchtitan_ascend.extensions.hyper_parallel.fsdp import param

from ..registry import patch


def _torch_storage_adapter(original):
    """Select the Torch storage adapter for parameters with Ascend metadata."""

    def construct(*args, **kwargs):
        if isinstance(kwargs.get("source_shard_info"), param.TorchSourceShardMetaInfo):
            return param.HSDPParamAdapter(*args, **kwargs)
        return original(*args, **kwargs)

    return construct


@cache
def apply_hyper_fsdp_patch() -> None:
    """Use Torch storage for parameters created by HyperParallel FSDP."""
    install = patch(
        target="hyper_parallel.core.fully_shard.hsdp_state:HSDPParamV2",
        kind="replace",
    )(_torch_storage_adapter)
    install()
