# SPDX-License-Identifier: BSD-3-Clause
"""Monarch placement for the synchronous Qwen4 text policy."""

from dataclasses import dataclass

from monarch.actor import default_bootstrap_cmd

from .bootstrap import setup_qwen4_worker
from .monarch import AscendMonarchActorSystem


class Qwen4ActorSystem(AscendMonarchActorSystem):
    """Enable deterministic execution on both trainer and generator workers."""

    @dataclass(kw_only=True, slots=True)
    class Config(AscendMonarchActorSystem.Config):
        pass

    @staticmethod
    def _spawn_npu_mesh(host, devices):
        env = {
            "ASCEND_RT_VISIBLE_DEVICES": ",".join(map(str, devices)),
            "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        }
        return host.spawn_procs(
            per_host={"npus": len(devices)},
            bootstrap=setup_qwen4_worker,
            bootstrap_command=default_bootstrap_cmd().with_env(env),
        )
