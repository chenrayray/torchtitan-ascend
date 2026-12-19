# SPDX-License-Identifier: BSD-3-Clause
"""Local Ascend placement for the upstream Monarch actor system."""

import asyncio
import logging
from dataclasses import dataclass

from monarch.actor import Actor, default_bootstrap_cmd, endpoint, ProcMesh, this_host
from monarch.spmd import setup_torch_elastic_env_async
from torch.distributed import TCPStore
from torchtitan.rl.actors.monarch.provisioning import (
    compute_generator_world_size,
    compute_trainer_world_size,
    spawn_cpu_procs,
)
from torchtitan.rl.actors.monarch.system import MonarchActorSystem

from .bootstrap import setup_npu

logger = logging.getLogger(__name__)


class AscendMonarchActorSystem(MonarchActorSystem):
    """Provision disjoint local NPU meshes and reuse TitanRL's actor endpoints."""

    @dataclass(kw_only=True, slots=True)
    class Config(MonarchActorSystem.Config):
        trainer_devices: tuple[int, ...]
        generator_devices: tuple[tuple[int, ...], ...]

    config: Config
    _generator_meshes: list[ProcMesh]

    async def provision(
        self, *, trainer_parallelism, generator_parallelism, num_generators
    ) -> None:
        trainer = self.config.trainer_devices
        generators = self.config.generator_devices
        trainer_size = compute_trainer_world_size(trainer_parallelism)
        generator_size = compute_generator_world_size(generator_parallelism)
        if (
            len(trainer) != trainer_size
            or len(generators) != num_generators
            or any(len(devices) != generator_size for devices in generators)
        ):
            raise ValueError(
                "NPU assignments must match the trainer and generator meshes"
            )
        devices = (*trainer, *(device for mesh in generators for device in mesh))
        if min(devices) < 0 or len(devices) != len(set(devices)):
            raise ValueError("NPU assignments must be non-negative and disjoint")

        host = this_host()
        self._trainer_mesh = self._spawn_npu_mesh(host, trainer)
        for assigned in generators:
            self._generator_meshes.append(self._spawn_npu_mesh(host, assigned))
        self._router_mesh = spawn_cpu_procs(1)
        self._batcher_mesh = spawn_cpu_procs(1)
        roles = (
            ("trainer", self._trainer_mesh, trainer),
            *(
                (f"generator_{index}", mesh, assigned)
                for index, (mesh, assigned) in enumerate(
                    zip(self._generator_meshes, generators, strict=True)
                )
            ),
        )
        await asyncio.gather(
            *(_configure_local_rendezvous(mesh) for _, mesh, _ in roles)
        )
        for role, _, assigned in roles:
            logger.info("Provisioned %s on NPUs %s", role, assigned)

    @staticmethod
    def _spawn_npu_mesh(host, devices):
        return host.spawn_procs(
            per_host={"npus": len(devices)},
            bootstrap=setup_npu,
            bootstrap_command=default_bootstrap_cmd().with_env(
                {
                    "ASCEND_RT_VISIBLE_DEVICES": ",".join(map(str, devices)),
                    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
                }
            ),
        )


async def _configure_local_rendezvous(mesh) -> None:
    rank_zero = mesh.flatten("rank").slice(rank=0)
    store = rank_zero.spawn("rendezvous_store", _LocalRendezvous)
    port = await store.start.call_one()
    await setup_torch_elastic_env_async(mesh, "127.0.0.1", port)


class _LocalRendezvous(Actor):
    """Keep rank zero's TCPStore address reserved until the mesh stops."""

    @endpoint
    def start(self) -> int:
        # The host's DNS name can resolve to multiple fabric interfaces.
        self._store = TCPStore(
            host_name="127.0.0.1",
            port=0,
            is_master=True,
            multi_tenant=True,
            wait_for_workers=False,
        )
        return self._store.port
