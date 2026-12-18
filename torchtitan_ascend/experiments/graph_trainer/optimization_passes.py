# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Ascend pre-Inductor FX graph optimizations for sequence metadata and gradient layouts."""

import logging
from operator import getitem

import torch
from torchtitan.experiments.graph_trainer.mutation_utils import is_mutation_node

logger = logging.getLogger(__name__)


@torch.library.custom_op("torchtitan_ascend::host_sequence_boundaries", mutates_args=())
def host_sequence_boundaries(boundaries: torch.Tensor) -> torch.Tensor:
    return boundaries.to("cpu", copy=True)


@host_sequence_boundaries.register_fake
def _(boundaries):
    return torch.empty_like(
        boundaries, device="cpu", memory_format=torch.contiguous_format
    )


host_sequence_boundaries.register_effect(torch.library.EffectType.ORDERED)


def _boundary_arguments():
    # Optional kernels may be registered after the pipeline has been imported.
    namespace = torch.ops.torchtitan_ascend
    result = {}
    for name, arguments in (
        ("causal_conv1d_fwd", ("cu_seqlens",)),
        ("causal_conv1d_bwd", ("cu_seqlens",)),
        ("kda_fwd", ("cu_seqlens",)),
        ("kda_bwd", ("cu_seqlens",)),
        ("varlen_attention", ("cu_q", "cu_k")),
        ("varlen_attention_backward", ("cu_q", "cu_k")),
    ):
        packet = getattr(namespace, name, None)
        if packet is not None:
            result[packet.default] = arguments
    return result


def share_host_sequence_boundaries_pass(gm, example_inputs=None):
    """Copy each distinct device boundary tensor once before its first consumer."""
    del example_inputs
    arguments_by_op = _boundary_arguments()
    copies = {}
    for node in list(gm.graph.nodes):
        names = arguments_by_op.get(node.target, ())
        if not names:
            continue
        arguments = {arg.name: i for i, arg in enumerate(node.target._schema.arguments)}
        for name in names:
            index = arguments[name]
            source = node.kwargs.get(name) if name in node.kwargs else node.args[index]
            if not isinstance(source, torch.fx.Node):
                continue
            value = source.meta.get("val")
            if not isinstance(value, torch.Tensor) or value.device.type == "cpu":
                continue
            if source not in copies:
                with gm.graph.inserting_before(node):
                    copied = gm.graph.call_function(
                        torch.ops.torchtitan_ascend.host_sequence_boundaries.default,
                        (source,),
                    )
                copied.meta = dict(source.meta)
                copied.meta["val"] = torch.empty_like(value, device="cpu")
                copies[source] = copied
            if name in node.kwargs:
                node.kwargs = {**node.kwargs, name: copies[source]}
            else:
                args = list(node.args)
                args[index] = copies[source]
                node.args = tuple(args)
    gm.graph.lint()
    gm.recompile()
    logger.info("Shared %d host sequence-boundary copies", len(copies))
    return gm


def _has_fp32_cast(node):
    views = {
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten.clone.default,
        torch.ops.aten._unsafe_view.default,
    }
    while len(node.users) == 1:
        node = next(iter(node.users))
        if node.target == torch.ops.aten._to_copy.default:
            return node.kwargs.get("dtype") == torch.float32
        if node.target not in views:
            break
    return False


def gradient_matmul_layout_pass(gm, example_inputs=None):
    """Produce transposed matrix gradients directly before FP32 bucket packing."""
    del example_inputs
    changed = 0
    position = {node: i for i, node in enumerate(gm.graph.nodes)}
    mutations = [position[node] for node in gm.graph.nodes if is_mutation_node(node)]

    def emit(target, args):
        node = gm.graph.call_function(target, args)
        node.meta["val"] = target(*(arg.meta["val"] for arg in args))
        return node

    for transpose in list(gm.graph.nodes):
        if transpose.target != torch.ops.aten.t.default or not _has_fp32_cast(
            transpose
        ):
            continue
        product = transpose.args[0]
        if len(product.users) != 1:
            continue
        backward = None
        index = None
        mask = None
        if product.target == torch.ops.aten.mm.default:
            a, b = product.args
        elif product.target is getitem:
            backward, index = product.args
            if (
                not isinstance(backward, torch.fx.Node)
                or backward.target != torch.ops.aten.matmul_backward.default
            ):
                continue
            grad, x, weight, mask = backward.args
            if index not in (0, 1) or not mask[index]:
                continue
            a, b = (grad, weight) if index == 0 else (x, grad)
        else:
            continue
        producer = backward if backward is not None else product
        if any(
            position[producer] < mutation < position[transpose]
            for mutation in mutations
        ):
            continue
        tensors = [a.meta.get("val"), b.meta.get("val")]
        if not all(
            isinstance(t, torch.Tensor)
            and t.ndim == 2
            and t.dtype in (torch.float16, torch.bfloat16, torch.float32)
            for t in tensors
        ):
            continue
        with gm.graph.inserting_before(transpose):
            if backward is None:
                left = emit(torch.ops.aten.t.default, (b,))
                right = emit(torch.ops.aten.t.default, (a,))
            elif index == 0:
                left, right = b, emit(torch.ops.aten.t.default, (a,))
            else:
                left, right = emit(torch.ops.aten.t.default, (b,)), a
            result = emit(torch.ops.aten.mm.default, (left, right))
        transpose.replace_all_uses_with(result)
        gm.graph.erase_node(transpose)
        gm.graph.erase_node(product)
        if backward is not None:
            # A matmul_backward producer always provides its output index and mask.
            assert index is not None and mask is not None
            new_mask = list(mask)
            new_mask[index] = False
            backward.args = (*backward.args[:3], new_mask)
            values = list(backward.meta["val"])
            values[index] = None
            backward.meta["val"] = tuple(values)
            if not backward.users:
                gm.graph.erase_node(backward)
        changed += 1
    gm.graph.lint()
    gm.recompile()
    logger.info("Rewrote %d transposed gradient matrix products", changed)
    return gm
