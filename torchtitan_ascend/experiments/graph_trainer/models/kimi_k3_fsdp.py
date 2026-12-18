# SPDX-License-Identifier: BSD-3-Clause
"""Include Kimi's post-transformer residual parameters in the final FSDP bucket."""

from functools import wraps

from torchtitan.experiments.graph_trainer.common_utils import _MODULE_FQN
from torchtitan.experiments.graph_trainer.fsdp_patterns import (
    fsdp_param_fqns,
    is_all_gather_into_tensor,
    is_all_reduce,
    is_reduce_scatter_tensor,
    is_wait_tensor,
)


def wrap_kimi_k3_bucketing(original):
    @wraps(original)
    def bucket(gm, example_inputs=None, *, module_bucket_plans, **kwargs):
        # A custom plan can deliberately separate or omit the output modules.
        for index, group in enumerate(module_bucket_plans):
            if isinstance(group, list) and "norm" in group and "lm_head" in group:
                break
        else:
            return original(
                gm, example_inputs, module_bucket_plans=module_bucket_plans, **kwargs
            )

        roots = set()
        for node in gm.graph.nodes:
            fqns = fsdp_param_fqns(node)
            if not fqns:
                continue
            root = fqns[0].partition(".")[0]
            if root not in ("output_res_norm", "output_res_proj") or not all(
                fqn.partition(".")[0] == root for fqn in fqns
            ):
                continue
            roots.add(root)
            if not node.meta["custom"].get(_MODULE_FQN) and (
                is_all_gather_into_tensor(node)
                or is_reduce_scatter_tensor(node)
                or is_all_reduce(node)
                or is_wait_tensor(node)
            ):
                node.meta["custom"] = {**node.meta["custom"], _MODULE_FQN: root}

        assigned = {
            fqn
            for item in module_bucket_plans
            for fqn in ([item] if isinstance(item, str) else item)
        }
        additions = sorted(roots - assigned)
        if additions:
            module_bucket_plans = list(module_bucket_plans)
            module_bucket_plans[index] = [*group, *additions]
        return original(
            gm, example_inputs, module_bucket_plans=module_bucket_plans, **kwargs
        )

    return bucket
