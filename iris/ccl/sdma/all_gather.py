# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
All-gather on the SDMA copy engines.

``launch`` backs ``all_gather(config=Config(engine="sdma"))``: a kernel queues each rank's slice
to every peer on the device-initiated copy-engine queues. ``prepare`` backs
``prepare_all_gather``: a triggered plan whose copies the producer kernel releases.
"""

import numpy as np
import triton
import triton.language as tl

from iris.device import sdma_utils
from iris.host.distributed.helpers import distributed_allgather
from iris.host.tracing.kernel_artifacts import iris_launch
from iris.mem.triton.context import __translate

# COPY_LINEAR's count field is 30 bits on SDMA 4.4.x
MAX_COPY_BYTES = 1 << 30


@triton.jit
def _wait_sent(counter, target):
    while tl.atomic_add(counter, 0, sem="acquire", scope="sys") < target:
        pass


@triton.jit
def wait_sent(sent, expected):
    peer = tl.program_id(0)
    _wait_sent(sent + peer, tl.load(expected + peer))


@triton.jit
def sdma_all_gather(
    input_ptr,
    slice_ptr,
    nbytes,
    sent,
    expected,
    heap_bases,
    copy_engine_ctx,
    group_rank: tl.constexpr,
    iris_rank: tl.constexpr,
    rank_start: tl.constexpr,
    rank_stride: tl.constexpr,
    MAX_COPY: tl.constexpr,
    ASYNC_OP: tl.constexpr,
):
    """Each program sends to one peer and optionally waits for its local completion."""
    i = tl.program_id(0)
    peer = rank_start + (i + (i >= group_rank).to(tl.int32)) * rank_stride

    src = input_ptr.to(tl.uint64)
    dst = __translate(slice_ptr, iris_rank, peer, heap_bases).to(tl.uint64)
    # nbytes arrives as i32 when it fits, and an i32 offset would wrap past 2 GiB
    nbytes = tl.cast(nbytes, tl.int64)
    target = tl.load(expected + peer) + 1
    tl.store(expected + peer, target)
    # Only the last copy needs a completion packet. Queue order covers earlier chunks.
    last = ((nbytes - 1) // MAX_COPY) * MAX_COPY
    for start in range(0, last, MAX_COPY):
        sdma_utils.copy_linear(copy_engine_ctx, peer, src + start, dst + start, tl.full((), MAX_COPY, tl.int64))
    sdma_utils.copy_linear(copy_engine_ctx, peer, src + last, dst + last, nbytes - last, sent + peer)
    if not ASYNC_OP:
        _wait_sent(sent + peer, target)


def launch(
    input_tensor,
    output_tensor,
    ctx,
    rank_in_group,
    rank_global,
    world_size,
    rank_start,
    rank_stride,
    config,
    async_op=False,
):
    """Submit outgoing slices and optionally wait for sends on this stream."""
    # The copy engines have no algorithm variants or Gluon kernel
    if config.use_gluon or config.all_gather_variant is not None:
        raise ValueError("engine='sdma' does not take use_gluon or all_gather_variant; leave them unset")

    ctx._require_copy_engine()
    if not input_tensor.is_contiguous() or not output_tensor.is_contiguous():
        raise ValueError("engine='sdma' needs contiguous input and output tensors")
    if input_tensor.dtype != output_tensor.dtype:
        raise ValueError(f"input dtype {input_tensor.dtype} does not match output dtype {output_tensor.dtype}")
    if not ctx.heap.is_symmetric(output_tensor):
        raise ValueError("engine='sdma' needs the output tensor on the symmetric heap")

    n = input_tensor.numel()
    mine = output_tensor.view(-1)[rank_in_group * n : (rank_in_group + 1) * n]
    if mine.data_ptr() != input_tensor.data_ptr():
        mine.copy_(input_tensor.view(-1))
    if world_size == 1 or n == 0:
        return

    # Counters only grow, by one per call between two ranks, so every group can share them
    sent, expected = ctx._sdma_all_gather_counters
    iris_launch(
        sdma_all_gather,
        (world_size - 1,),
        input_tensor,
        mine,
        n * input_tensor.element_size(),
        sent,
        expected,
        ctx.get_heap_bases(),
        ctx.get_copy_engine_ctx(),
        rank_in_group,
        rank_global,
        rank_start,
        rank_stride,
        MAX_COPY_BYTES,
        async_op,
        num_warps=1,
        algorithm="all_gather",
        rank=rank_global,
        dtype=input_tensor.dtype,
    )


def prepare(output_tensor, ctx, schedule=None, timeout=30.0, prepare_ahead=False):
    """Collective: a triggered plan that gathers ``output_tensor`` in place. See ``CCL.prepare_all_gather``."""
    from iris.experimental.plan import TriggeredPlan, whole
    from iris.experimental.plan.schedule import _rows

    rank, world_size = ctx.get_rank(), ctx.get_num_ranks()
    error = None
    try:
        if not output_tensor.is_contiguous() or output_tensor.dim() == 0:
            raise ValueError("output_tensor must be contiguous with at least one dimension")
        if output_tensor.shape[0] % world_size:
            raise ValueError(
                f"output_tensor's first dimension {output_tensor.shape[0]} is not a multiple of {world_size}"
            )
        rows = output_tensor.shape[0] // world_size
        mine = output_tensor[rank * rows : (rank + 1) * rows]
        if schedule is None:
            schedule = whole(mine, base=output_tensor)
        else:
            # A caller's schedule must cover exactly this rank's rows
            slice_bytes = mine.numel() * mine.element_size()
            lo, hi = rank * slice_bytes, (rank + 1) * slice_bytes
            hint = f"build the schedule from output_tensor[{rank * rows}:{(rank + 1) * rows}], with base=output_tensor"
            if not any(chunk.regions for chunk in schedule):
                raise ValueError(f"rank {rank}'s schedule is empty; {hint}")
            for i, chunk in enumerate(schedule):
                if chunk.peers is not None:
                    raise ValueError(f"chunk {i} goes to only some ranks; an all-gather sends every chunk to all")
                for region in chunk.regions:
                    if region.dst_offset_bytes is not None or region.dst_stride_bytes is not None:
                        raise ValueError(f"chunk {i}: region {region} lands elsewhere; an all-gather copies in place")
                    if region.offset_bytes < lo or region.end > hi:
                        raise ValueError(
                            f"chunk {i}: region {region} lies outside rank {rank}'s slice (bytes {lo} to {hi}); {hint}"
                        )
            # Sorted, disjoint byte ranges (touching ones are kept apart): no gap from lo to hi
            starts, ends = _rows(schedule)
            if starts[0] != lo or ends[-1] != hi or (starts[1:] != ends[:-1]).any():
                raise ValueError(f"the schedule leaves part of rank {rank}'s slice (bytes {lo} to {hi}) out; {hint}")
    except Exception as e:
        error = e
    # Agree before the plan's own collectives, so a rank that raised leaves none waiting
    failed = distributed_allgather(np.array([error is not None], dtype=np.int64))[:, 0].nonzero()[0].tolist()
    if error is not None:
        raise error
    if failed:
        raise RuntimeError(f"rank(s) {failed} could not prepare the all-gather")
    return TriggeredPlan(ctx, output_tensor, schedule, timeout=timeout, prepare_ahead=prepare_ahead)
