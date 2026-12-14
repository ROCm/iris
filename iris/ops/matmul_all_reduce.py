# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Advanced Micro Devices, Inc. All rights reserved.

"""
High-level API for fused matrix multiplication and all-reduce.

This module provides a torch-like interface for GEMM+All-Reduce operations,
automatically inferring dimensions, strides, and hardware parameters.
"""

import logging
from typing import Optional
import torch
import triton
import triton.language as tl

from tritonblas.kernels.stages import (
    GemmContext,
    ScheduleContext,
    Tile,
    chiplet_transform_chunked,
    make_input_view,
    make_tensor_view,
)
from tritonblas.matmul import _make_matmul_selector

from .config import FusedConfig, require_cu_engine
from .tritonblas_launch_wave_schedule import build_compact_xcd_schedule, ceil_div, default_chunk_size
from .workspace import FusedWorkspace
import iris
from iris.host.tracing.kernel_artifacts import iris_launch

_TWO_SHOT_VARIANTS = ("two_shot", "two_shot_row_major", "two_shot_compact")
_COMPACT_AUTO_MAX_M = 512
_MAX_GEMM_SHARED_BYTES = 64 * 1024
_REDUCE_NUM_SMS = 64
_REDUCE_BLOCK_SIZE_M = 32
_REDUCE_BLOCK_SIZE_N = 64
_COMPACT_REDUCE_BLOCK_SIZE_M = 16
_COMPACT_REDUCE_BLOCK_SIZE_N = 256


@triton.jit()
def _fused_matmul_all_reduce_kernel(
    A,
    B,
    C,
    aux_buffer,
    locks,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    context_tensor: tl.tensor,
    cur_rank: tl.constexpr,
    world_size: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    VARIANT: tl.constexpr,
):
    """
    Fused GEMM + All-Reduce kernel with configurable all-reduce variant.

    Computes C = A @ B and then performs all-reduce on the result using the specified variant.
    This is useful for data-parallel distributed training where each rank computes
    a partial result over different data, and then reduces across all ranks.

    Supported variants:
    - 'atomic': Fast, lock-free atomic accumulation
    - 'spinlock': Mutex-based serialized read-modify-write
    - 'one_shot': Each rank reduces all tiles (duplicated work, no remote stores)

    The two-shot variants have their own kernels below.

    The kernel for each output tile:
    1. Computes GEMM using tritonblas GemmContext
    2. Uses the specified variant for all-reduce across ranks

    Args:
        A: Pointer to input matrix A of shape (M, K) - local rank's data
        B: Pointer to input matrix B of shape (K, N) - replicated across ranks
        C: Pointer to output matrix C of shape (M, N) - will contain reduced result
        locks: Pointer to locks array (one lock per tile)
        M: Number of rows in A and C
        N: Number of columns in B and C
        K: Number of columns in A and rows in B
        stride_am, stride_ak: Strides for A tensor
        stride_bk, stride_bn: Strides for B tensor
        stride_cm, stride_cn: Strides for C tensor
        context_tensor: Device context tensor for RMA operations
        cur_rank: Current rank
        world_size: Total number of ranks
        BLOCK_SIZE_M: Block size for M dimension
        BLOCK_SIZE_N: Block size for N dimension
        BLOCK_SIZE_K: Block size for K dimension
        EVEN_K: Whether K is evenly divisible by BLOCK_SIZE_K
    """
    # Get program ID and compute which tile this program handles
    pid = tl.program_id(axis=0)
    num_tiles_n = tl.cdiv(N, BLOCK_SIZE_N)
    pid_m = pid // num_tiles_n
    pid_n = pid % num_tiles_n

    # ═══════════════════════════════════════════════════════════════════════
    # GEMM using tritonblas stages
    # ═══════════════════════════════════════════════════════════════════════
    tensorA = make_tensor_view(A, M, K, stride_am, stride_ak)
    tensorB = make_tensor_view(B, K, N, stride_bk, stride_bn)
    gemm_ctx = GemmContext(
        BLOCK_SIZE_M,
        BLOCK_SIZE_N,
        BLOCK_SIZE_K,
        num_sms=1,
        even_k=EVEN_K,
    )
    out_tile = Tile(pid_m, pid_n, BLOCK_SIZE_M, BLOCK_SIZE_N)
    acc = gemm_ctx.reduce_axis(tensorA, tensorB, out_tile)

    # Get row and column indices from tile (needed for the one_shot variant)
    rm, rn = out_tile.indices()

    # Convert to output dtype
    c = acc.to(C.type.element_ty)

    # Create views and context
    ctx = iris.DeviceContext.initialize(context_tensor, cur_rank, world_size)
    dst_view = iris.make_tensor_view(C, M, N, stride_cm, stride_cn)

    # Create tile object once for all variants
    tile_obj = iris.Tile(pid_m, pid_n, BLOCK_SIZE_M, BLOCK_SIZE_N, c)

    # Dispatch to appropriate all-reduce variant
    if VARIANT == "atomic":
        ctx.all_reduce_atomic(tile_obj, dst_view)
    elif VARIANT == "spinlock":
        ctx.all_reduce_spinlock(tile_obj, dst_view, locks)
    elif VARIANT == "one_shot":
        # Store tile to aux_buffer and signal ready with lock
        # Store GEMM result to aux_buffer (avoid race condition with final output)
        temp_ptr = aux_buffer + rm[:, None] * stride_cm + rn[None, :] * stride_cn
        tl.store(temp_ptr, c, mask=(rm[:, None] < M) & (rn[None, :] < N), cache_modifier=".wt")
        tl.debug_barrier()  # Ensures all stores are visible before the atomic_xchg

        # Signal tile is ready by unlocking (set lock to 1)
        # Use atomic_xchg with release semantics to ensure memory ordering
        tile_id = pid_m * num_tiles_n + pid_n
        lock_ptr = locks + tile_id
        tl.atomic_xchg(lock_ptr, 1, sem="release", scope="sys")  # Release ensures prior stores visible to remote GPUs

        # Create source view only when needed (aux_buffer is not None)
        src_view = iris.make_tensor_view(aux_buffer, M, N, stride_cm, stride_cn)
        ctx.all_reduce_one_shot(tile_obj, src_view, dst_view, locks)


@triton.jit()
def _matmul_all_reduce_gemm_publish_kernel(
    A,
    B,
    inbox,
    arrivals,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_inbox_m,
    stride_inbox_n,
    context_tensor: tl.tensor,
    cur_rank: tl.constexpr,
    world_size: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    EVEN_K: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
):
    """
    two_shot_row_major: partitioned-XCD GEMM that publishes partials straight into the owners' inboxes.

    Row shard ``p`` belongs to rank ``p``, and its tiles are computed on XCD ``p % NUM_XCDS``. Each tile goes to
    ``inbox[cur_rank * rows_per_rank + owner_local_row, col]`` on the owner, and every program that worked on
    a shard signals the owner's ``arrivals`` once it is done with it.
    """
    acc_dtype = tl.int32 if inbox.type.element_ty == tl.int8 else tl.float32
    gemm_ctx = GemmContext(
        BLOCK_SIZE_M,
        BLOCK_SIZE_N,
        BLOCK_SIZE_K,
        num_sms=NUM_SMS,
        num_xcds=NUM_XCDS,
        group_size_m=GROUP_SIZE_M,
        chunk_size=CHUNK_SIZE,
        cache_modifier_a=None,
        cache_modifier_b=None,
        acc_dtype=acc_dtype,
        even_k=EVEN_K,
        allow_tf32=ALLOW_TF32,
    )
    tensorA = make_input_view(A, M, K, stride_am, stride_ak)
    tensorB = make_input_view(B, K, N, stride_bk, stride_bn)
    ctx = iris.DeviceContext.initialize(context_tensor, cur_rank, world_size)

    launch_pid = tl.program_id(0)
    xcd_id = launch_pid % NUM_XCDS
    local_pid = launch_pid // NUM_XCDS
    sms_per_xcd = NUM_SMS // NUM_XCDS

    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    rows_per_rank = M // world_size

    for partition_id in range(world_size):
        if partition_id % NUM_XCDS == xcd_id:
            partition_m_start = partition_id * rows_per_rank
            partition_m_end = partition_m_start + rows_per_rank
            first_pid_m = partition_m_start // BLOCK_SIZE_M
            last_pid_m = tl.cdiv(partition_m_end, BLOCK_SIZE_M)
            partition_tiles_m = last_pid_m - first_pid_m
            partition_tiles = partition_tiles_m * num_pid_n

            for local_tile_id in range(local_pid, partition_tiles, sms_per_xcd):
                num_pid_in_group = GROUP_SIZE_M * num_pid_n
                group_id = local_tile_id // num_pid_in_group
                first_group_pid_m = group_id * GROUP_SIZE_M
                group_size_m = tl.minimum(partition_tiles_m - first_group_pid_m, GROUP_SIZE_M)

                local_pid_m = first_group_pid_m + ((local_tile_id % num_pid_in_group) % group_size_m)
                pid_m = first_pid_m + local_pid_m
                pid_n = (local_tile_id % num_pid_in_group) // group_size_m

                tl.assume(pid_m >= 0)
                tl.assume(pid_n >= 0)

                out_tile = Tile(pid_m, pid_n, BLOCK_SIZE_M, BLOCK_SIZE_N)
                acc = gemm_ctx.reduce_axis(tensorA, tensorB, out_tile)
                rm, rn = out_tile.indices()
                owner_row_mask = (rm >= partition_m_start) & (rm < partition_m_end)
                mask = owner_row_mask[:, None] & (rn[None, :] < N)
                inbox_rm = cur_rank * rows_per_rank + tl.where(owner_row_mask, rm - partition_m_start, 0)
                inbox_ptr = inbox + inbox_rm[:, None] * stride_inbox_m + rn[None, :] * stride_inbox_n
                ctx.store(
                    inbox_ptr, acc.to(inbox.type.element_ty), to_rank=partition_id, mask=mask, hint=(1, BLOCK_SIZE_N)
                )

            if local_pid < partition_tiles:
                tl.debug_barrier()
                ctx.atomic_add(arrivals, 1, to_rank=partition_id, sem="release", scope="sys")


@triton.jit()
def _matmul_all_reduce_reduce_scatter_kernel(
    C,
    inbox,
    arrivals,
    exit_arrivals,
    expected_arrivals,
    generation,
    M,
    N,
    stride_inbox_m,
    stride_inbox_n,
    stride_cm,
    stride_cn,
    context_tensor: tl.tensor,
    cur_rank: tl.constexpr,
    world_size: tl.constexpr,
    REDUCE_BLOCK_SIZE_M: tl.constexpr,
    REDUCE_BLOCK_SIZE_N: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
):
    """two_shot_row_major: reduce this rank's row shard, all-gather it to every rank, then wait for every rank."""
    ctx = iris.DeviceContext.initialize(context_tensor, cur_rank, world_size)
    dst_view = iris.make_tensor_view(C, M, N, stride_cm, stride_cn)

    while tl.load(arrivals, cache_modifier=".cv", volatile=True) < expected_arrivals:
        pass

    pid = tl.program_id(0)
    rows_per_rank = M // world_size
    num_pid_m = tl.cdiv(rows_per_rank, REDUCE_BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, REDUCE_BLOCK_SIZE_N)
    total_tiles = num_pid_m * num_pid_n
    acc_dtype = tl.int32 if C.type.element_ty == tl.int8 else tl.float32

    for tile_id in range(pid, total_tiles, NUM_PROGRAMS):
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = tile_id // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((tile_id % num_pid_in_group) % group_size_m)
        pid_n = (tile_id % num_pid_in_group) // group_size_m

        tl.assume(pid_m >= 0)
        tl.assume(pid_n >= 0)

        rm = pid_m * REDUCE_BLOCK_SIZE_M + tl.arange(0, REDUCE_BLOCK_SIZE_M)
        rm = tl.max_contiguous(tl.multiple_of(rm, REDUCE_BLOCK_SIZE_M), REDUCE_BLOCK_SIZE_M)
        rn = pid_n * REDUCE_BLOCK_SIZE_N + tl.arange(0, REDUCE_BLOCK_SIZE_N)
        rn = tl.max_contiguous(tl.multiple_of(rn, REDUCE_BLOCK_SIZE_N), REDUCE_BLOCK_SIZE_N)
        mask = (rm[:, None] < rows_per_rank) & (rn[None, :] < N)

        acc = tl.zeros((REDUCE_BLOCK_SIZE_M, REDUCE_BLOCK_SIZE_N), dtype=acc_dtype)
        for src_rank in tl.static_range(0, world_size):
            src_rm = src_rank * rows_per_rank + rm
            src_ptr = inbox + src_rm[:, None] * stride_inbox_m + rn[None, :] * stride_inbox_n
            acc += tl.load(src_ptr, mask=mask, other=0.0).to(acc_dtype)

        tile_obj = iris.Tile(pid_m, pid_n, REDUCE_BLOCK_SIZE_M, REDUCE_BLOCK_SIZE_N, acc.to(C.type.element_ty))
        ctx.all_gather(tile_obj, dst_view, dim=0, src_mask=mask)

    # No rank may publish the next call's partials into an inbox that is still being reduced.
    ctx.exit_barrier(exit_arrivals, exit_arrivals + 1, NUM_PROGRAMS, generation)


@triton.jit()
def _matmul_all_reduce_compact_gemm_publish_kernel(
    A,
    B,
    inbox,
    arrivals,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    context_tensor: tl.tensor,
    cur_rank: tl.constexpr,
    world_size: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    WAVE_SIZE: tl.constexpr,
    PROGRAMS_PER_XCD: tl.constexpr,
    SLOTS_PER_XCD: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    EVEN_K: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
):
    """
    two_shot_compact: the regular tritonBLAS GEMM, where rank ``x`` owns the tiles that XCD ``x`` computes.

    Each tile goes to its own slot of the owner's inbox, followed by a signal to the owner's ``arrivals``.
    """
    acc_dtype = tl.int32 if inbox.type.element_ty == tl.int8 else tl.float32
    gemm_ctx = GemmContext(
        BLOCK_SIZE_M,
        BLOCK_SIZE_N,
        BLOCK_SIZE_K,
        num_sms=NUM_SMS,
        num_xcds=NUM_XCDS,
        group_size_m=GROUP_SIZE_M,
        chunk_size=CHUNK_SIZE,
        cache_modifier_a=None,
        cache_modifier_b=None,
        acc_dtype=acc_dtype,
        even_k=EVEN_K,
        allow_tf32=ALLOW_TF32,
    )
    sched = ScheduleContext(M, N, K, gemm_ctx)
    tensor_a = make_input_view(A, M, K, stride_am, stride_ak)
    tensor_b = make_input_view(B, K, N, stride_bk, stride_bn)
    ctx = iris.DeviceContext.initialize(context_tensor, cur_rank, world_size)
    raw_pid = tl.program_id(0)
    xcd_id = raw_pid % NUM_XCDS
    local_program = raw_pid // NUM_XCDS
    wave_id = raw_pid // WAVE_SIZE
    compact_slot = wave_id * PROGRAMS_PER_XCD + (local_program % PROGRAMS_PER_XCD)
    start, total, stride = sched.persistent_tile_range()

    for tile_id in range(start, total, stride):
        out_tile = sched.get_tile_from_idx(tile_id)
        acc = gemm_ctx.reduce_axis(tensor_a, tensor_b, out_tile)
        rm, rn = out_tile.indices()
        local_m = tl.arange(0, BLOCK_SIZE_M)
        local_n = tl.arange(0, BLOCK_SIZE_N)
        slot_offset = (cur_rank * SLOTS_PER_XCD + compact_slot) * BLOCK_SIZE_M * BLOCK_SIZE_N
        inbox_ptr = inbox + slot_offset + local_m[:, None] * BLOCK_SIZE_N + local_n[None, :]
        mask = (rm[:, None] < M) & (rn[None, :] < N)
        ctx.store(inbox_ptr, acc.to(inbox.type.element_ty), to_rank=xcd_id, mask=mask, hint=(1, BLOCK_SIZE_N))
        tl.debug_barrier()
        ctx.atomic_add(arrivals, 1, to_rank=xcd_id, sem="release", scope="sys")


@triton.jit()
def _matmul_all_reduce_compact_reduce_kernel(
    C,
    inbox,
    arrivals,
    exit_arrivals,
    expected_arrivals,
    generation,
    M,
    N,
    stride_cm,
    stride_cn,
    context_tensor: tl.tensor,
    cur_rank: tl.constexpr,
    world_size: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
    PROGRAMS_PER_XCD: tl.constexpr,
    SLOTS_PER_XCD: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    REDUCE_NUM_PROGRAMS: tl.constexpr,
    REDUCE_BLOCK_SIZE_M: tl.constexpr,
    REDUCE_BLOCK_SIZE_N: tl.constexpr,
):
    """two_shot_compact: reduce the slots this rank owns, store the sums on every rank, then wait for every rank."""
    ctx = iris.DeviceContext.initialize(context_tensor, cur_rank, world_size)
    while tl.load(arrivals, cache_modifier=".cv", volatile=True) < expected_arrivals:
        pass

    tile_elements = BLOCK_SIZE_M * BLOCK_SIZE_N
    acc_dtype = tl.int32 if C.type.element_ty == tl.int8 else tl.float32
    local_work_id = tl.program_id(0)
    num_subtiles_m = tl.cdiv(BLOCK_SIZE_M, REDUCE_BLOCK_SIZE_M)
    num_subtiles_n = tl.cdiv(BLOCK_SIZE_N, REDUCE_BLOCK_SIZE_N)
    subtiles_per_slot = num_subtiles_m * num_subtiles_n
    local_m_offsets = tl.arange(0, REDUCE_BLOCK_SIZE_M)
    local_n_offsets = tl.arange(0, REDUCE_BLOCK_SIZE_N)

    for work_id in range(local_work_id, SLOTS_PER_XCD * subtiles_per_slot, REDUCE_NUM_PROGRAMS):
        compact_slot = work_id // subtiles_per_slot
        subtile_id = work_id % subtiles_per_slot
        wave_id = compact_slot // PROGRAMS_PER_XCD
        program_in_wave = compact_slot % PROGRAMS_PER_XCD
        raw_pid = (wave_id * PROGRAMS_PER_XCD + program_in_wave) * NUM_XCDS + cur_rank
        tile_id = chiplet_transform_chunked(raw_pid, NUM_SMS, NUM_XCDS, CHUNK_SIZE)
        if tile_id < tl.cdiv(M, BLOCK_SIZE_M) * tl.cdiv(N, BLOCK_SIZE_N):
            num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
            num_pid_in_group = GROUP_SIZE_M * num_pid_n
            group_id = tile_id // num_pid_in_group
            first_pid_m = group_id * GROUP_SIZE_M
            group_size_m = tl.minimum(tl.cdiv(M, BLOCK_SIZE_M) - first_pid_m, GROUP_SIZE_M)
            pid_m = first_pid_m + ((tile_id % num_pid_in_group) % group_size_m)
            pid_n = (tile_id % num_pid_in_group) // group_size_m
            subtile_m = subtile_id // num_subtiles_n
            subtile_n = subtile_id % num_subtiles_n
            local_m = subtile_m * REDUCE_BLOCK_SIZE_M + local_m_offsets
            local_n = subtile_n * REDUCE_BLOCK_SIZE_N + local_n_offsets
            rm = pid_m * BLOCK_SIZE_M + local_m
            rn = pid_n * BLOCK_SIZE_N + local_n
            mask = (
                (local_m[:, None] < BLOCK_SIZE_M)
                & (local_n[None, :] < BLOCK_SIZE_N)
                & (rm[:, None] < M)
                & (rn[None, :] < N)
            )
            acc = tl.zeros((REDUCE_BLOCK_SIZE_M, REDUCE_BLOCK_SIZE_N), dtype=acc_dtype)
            for src_rank in tl.static_range(0, world_size):
                src_offset = (src_rank * SLOTS_PER_XCD + compact_slot) * tile_elements
                src_ptr = inbox + src_offset + local_m[:, None] * BLOCK_SIZE_N + local_n[None, :]
                acc += tl.load(src_ptr, mask=mask, other=0.0).to(acc_dtype)

            out_ptr = C + rm[:, None] * stride_cm + rn[None, :] * stride_cn
            result = acc.to(C.type.element_ty)
            tl.store(out_ptr, result, mask=mask)
            for dst_rank in tl.static_range(0, world_size):
                if dst_rank != cur_rank:
                    ctx.store(out_ptr, result, to_rank=dst_rank, mask=mask, hint=(1, REDUCE_BLOCK_SIZE_N))

    # No rank may publish the next call's partials into an inbox that is still being reduced.
    ctx.exit_barrier(exit_arrivals, exit_arrivals + 1, REDUCE_NUM_PROGRAMS, generation)


def _clamp_block_k_for_shared_memory(block_size_m: int, block_size_n: int, block_size_k: int, dtype) -> int:
    """Largest power-of-two K tile (at least 16) that keeps the A and B tiles within the GEMM's shared memory."""
    element_size = torch.empty((), dtype=dtype).element_size()
    max_block_k = _MAX_GEMM_SHARED_BYTES // ((block_size_m + block_size_n) * element_size)
    if block_size_k <= max_block_k:
        return block_size_k
    if max_block_k < 16:
        return max(1, max_block_k)
    return max(16, min(block_size_k, 1 << (max_block_k.bit_length() - 1)))


def _resolve_two_shot_variant(variant: str, M: int, world_size: int, block_size_m: int, num_xcds: int) -> str:
    """Resolve ``two_shot`` to compact ownership only when it eliminates meaningful duplicate GEMM work."""
    if variant != "two_shot":
        return variant
    if num_xcds != world_size or M > _COMPACT_AUTO_MAX_M:
        return "two_shot_row_major"
    duplicate_factor = ceil_div(block_size_m, ceil_div(M, world_size))
    return "two_shot_compact" if duplicate_factor >= 2 else "two_shot_row_major"


def _two_shot_preamble(shmem, A, B, config, workspace, selector) -> FusedWorkspace:
    """Choose tiles and grids for a two-shot variant, and allocate its inbox and counters."""
    M, K = A.shape
    N = B.shape[1]
    rank = shmem.get_rank()
    world_size = shmem.get_num_ranks()

    if selector is None:
        selector = _make_matmul_selector(M, N, K, A.dtype, B.dtype, A.dtype, A.device, streamk=False)
    block_size_m = selector.block_m
    block_size_n = selector.block_n
    block_size_k = _clamp_block_k_for_shared_memory(block_size_m, block_size_n, selector.block_k, A.dtype)
    group_size_m = selector.group_m
    num_tiles_m = ceil_div(M, block_size_m)
    num_tiles_n = ceil_div(N, block_size_n)
    active_cus = (
        getattr(selector, "_ACTIVE_CU", None) or torch.cuda.get_device_properties(A.device).multi_processor_count
    )
    num_sms = min(active_cus, num_tiles_m * num_tiles_n)

    # Compact ownership assigns XCD x's tiles to rank x, so it needs as many XCDs as ranks.
    num_hw_xcds = iris.hip.get_num_xcc(A.device.index)
    variant = _resolve_two_shot_variant(config.all_reduce_variant, M, world_size, block_size_m, num_hw_xcds)
    launch = {
        "variant": variant,
        "block_size_m": block_size_m,
        "block_size_n": block_size_n,
        "block_size_k": block_size_k,
        "group_size_m": group_size_m,
        "num_stages": selector.num_stages,
    }
    if variant == "two_shot_compact":
        if num_hw_xcds != world_size:
            raise ValueError(
                f"two_shot_compact needs one rank per XCD; got {num_hw_xcds} XCDs and world_size={world_size}"
            )
        schedule = build_compact_xcd_schedule(num_tiles_m, num_tiles_n, group_size_m, num_sms, world_size)
        launch["compact_schedule"] = schedule
        # Every rank signals this rank once per tile that XCD ``rank`` computes.
        launch["arrivals_per_call"] = world_size * sum(map(len, schedule.tiles_by_xcd_wave[rank]))
        inbox_shape = (world_size * schedule.slots_per_xcd, block_size_m * block_size_n)
    else:
        if M % world_size != 0:
            raise ValueError(
                f"{variant} requires M to be divisible by world_size because the final all-gather uses equal "
                f"row shards; got M={M}, world_size={world_size}"
            )
        # Origami's XCD remapping for this shape, not the hardware XCD count
        num_xcds = selector.num_sms
        gemm_num_sms = ceil_div(max(num_sms, min(num_xcds, world_size)), num_xcds) * num_xcds
        rows_per_rank = M // world_size
        shard_tiles_m = ceil_div((rank + 1) * rows_per_rank, block_size_m) - rank * rows_per_rank // block_size_m
        launch["num_xcds"] = num_xcds
        launch["gemm_num_sms"] = gemm_num_sms
        launch["chunk_size"] = default_chunk_size(num_sms, group_size_m, num_xcds)
        # Every rank's programs that worked on this rank's shard signal it once each.
        launch["arrivals_per_call"] = world_size * min(gemm_num_sms // num_xcds, shard_tiles_m * num_tiles_n)
        inbox_shape = (M, N)

    if workspace is None:
        workspace = FusedWorkspace()
    workspace.operation = "matmul_all_reduce"
    workspace.shape = (M, N, K)
    workspace.dtype = A.dtype
    workspace.world_size = world_size
    workspace.variant = config.all_reduce_variant
    workspace.launch_params = launch
    workspace.inbox = shmem.zeros(inbox_shape, dtype=A.dtype)
    workspace.arrivals = shmem.zeros((1,), dtype=torch.int32)
    workspace.exit_arrivals = shmem.zeros((2,), dtype=torch.int32)
    workspace.generation = 0
    # Every rank's counters are zero before any rank signals them.
    shmem.barrier()
    workspace.prepared = True
    return workspace


def _launch_two_shot(shmem, C, A, B, config, workspace):
    launch = workspace.launch_params
    M, K = A.shape
    N = B.shape[1]
    rank = shmem.get_rank()
    world_size = shmem.get_num_ranks()
    block_size_m = launch["block_size_m"]
    block_size_n = launch["block_size_n"]
    block_size_k = launch["block_size_k"]

    # The counters only grow; each call waits for its own generation of signals.
    workspace.generation += 1
    expected_arrivals = workspace.generation * launch["arrivals_per_call"]
    stride_am, stride_ak = A.stride()
    stride_bk, stride_bn = B.stride()
    stride_cm, stride_cn = C.stride()
    even_k = K % block_size_k == 0
    gemm_kwargs = {"num_warps": 8, "num_stages": launch["num_stages"], "matrix_instr_nonkdim": 16}

    if launch["variant"] == "two_shot_compact":
        schedule = launch["compact_schedule"]
        iris_launch(
            _matmul_all_reduce_compact_gemm_publish_kernel,
            (schedule.launch_grid,),
            A,
            B,
            workspace.inbox,
            workspace.arrivals,
            M,
            N,
            K,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            shmem.get_device_context(),
            rank,
            world_size,
            block_size_m,
            block_size_n,
            block_size_k,
            launch["group_size_m"],
            schedule.launch_grid,
            world_size,
            schedule.wave_size,
            schedule.programs_per_xcd,
            schedule.slots_per_xcd,
            schedule.chunk_size,
            even_k,
            config.allow_tf32,
            algorithm="matmul_all_reduce_compact_gemm_publish",
            rank=rank,
            dtype=A.dtype,
            **gemm_kwargs,
        )
        reduce_block_size_m = min(_COMPACT_REDUCE_BLOCK_SIZE_M, block_size_m)
        reduce_block_size_n = min(_COMPACT_REDUCE_BLOCK_SIZE_N, block_size_n)
        subtiles_per_slot = ceil_div(block_size_m, reduce_block_size_m) * ceil_div(block_size_n, reduce_block_size_n)
        reduce_grid = (min(_REDUCE_NUM_SMS, schedule.slots_per_xcd * subtiles_per_slot),)
        iris_launch(
            _matmul_all_reduce_compact_reduce_kernel,
            reduce_grid,
            C,
            workspace.inbox,
            workspace.arrivals,
            workspace.exit_arrivals,
            expected_arrivals,
            workspace.generation,
            M,
            N,
            stride_cm,
            stride_cn,
            shmem.get_device_context(),
            cur_rank=rank,
            world_size=world_size,
            BLOCK_SIZE_M=block_size_m,
            BLOCK_SIZE_N=block_size_n,
            GROUP_SIZE_M=launch["group_size_m"],
            NUM_SMS=schedule.launch_grid,
            PROGRAMS_PER_XCD=schedule.programs_per_xcd,
            SLOTS_PER_XCD=schedule.slots_per_xcd,
            NUM_XCDS=world_size,
            CHUNK_SIZE=schedule.chunk_size,
            REDUCE_NUM_PROGRAMS=reduce_grid[0],
            REDUCE_BLOCK_SIZE_M=reduce_block_size_m,
            REDUCE_BLOCK_SIZE_N=reduce_block_size_n,
            algorithm="matmul_all_reduce_compact_reduce",
            rank=rank,
            dtype=A.dtype,
            num_warps=4,
        )
        return

    stride_inbox_m, stride_inbox_n = workspace.inbox.stride()
    iris_launch(
        _matmul_all_reduce_gemm_publish_kernel,
        (launch["gemm_num_sms"],),
        A,
        B,
        workspace.inbox,
        workspace.arrivals,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_inbox_m,
        stride_inbox_n,
        shmem.get_device_context(),
        rank,
        world_size,
        block_size_m,
        block_size_n,
        block_size_k,
        launch["group_size_m"],
        launch["gemm_num_sms"],
        launch["num_xcds"],
        launch["chunk_size"],
        even_k,
        config.allow_tf32,
        algorithm="matmul_all_reduce_gemm_publish",
        rank=rank,
        dtype=A.dtype,
        **gemm_kwargs,
    )
    reduce_tiles = ceil_div(M // world_size, _REDUCE_BLOCK_SIZE_M) * ceil_div(N, _REDUCE_BLOCK_SIZE_N)
    reduce_grid = (min(_REDUCE_NUM_SMS, reduce_tiles),)
    iris_launch(
        _matmul_all_reduce_reduce_scatter_kernel,
        reduce_grid,
        C,
        workspace.inbox,
        workspace.arrivals,
        workspace.exit_arrivals,
        expected_arrivals,
        workspace.generation,
        M,
        N,
        stride_inbox_m,
        stride_inbox_n,
        stride_cm,
        stride_cn,
        shmem.get_device_context(),
        cur_rank=rank,
        world_size=world_size,
        REDUCE_BLOCK_SIZE_M=_REDUCE_BLOCK_SIZE_M,
        REDUCE_BLOCK_SIZE_N=_REDUCE_BLOCK_SIZE_N,
        GROUP_SIZE_M=launch["group_size_m"],
        NUM_PROGRAMS=reduce_grid[0],
        algorithm="matmul_all_reduce_reduce_scatter",
        rank=rank,
        dtype=A.dtype,
        num_warps=4,
    )


def matmul_all_reduce_preamble(
    shmem,
    C: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    config: Optional[FusedConfig] = None,
    workspace: Optional[FusedWorkspace] = None,
    selector=None,
) -> FusedWorkspace:
    """
    Allocate and reset temporary buffers for matmul_all_reduce.

    Args:
        shmem: Iris shmem context
        C: Output tensor (M, N)
        A: Input matrix A (M, K)
        B: Input matrix B (K, N)
        config: Optional FusedConfig. If None, uses defaults.
        workspace: Optional existing workspace to reuse. If None, creates new one.
        selector: Optional tritonBLAS selector that picks the tiles of the two-shot variants.
            If None, uses the one tritonBLAS picks for the shape.

    Returns:
        FusedWorkspace instance ready for kernel launch.
    """
    if config is None:
        config = FusedConfig()

    M, K = A.shape[:2]
    N = B.shape[1]
    dtype = A.dtype
    world_size = shmem.get_num_ranks()

    # Validate config
    config.validate(world_size=world_size)

    if config.all_reduce_variant in _TWO_SHOT_VARIANTS:
        return _two_shot_preamble(shmem, A, B, config, workspace, selector)

    if workspace is None:
        workspace = FusedWorkspace()

    workspace.operation = "matmul_all_reduce"
    workspace.shape = (M, N, K)
    workspace.dtype = dtype
    workspace.world_size = world_size
    workspace.variant = config.all_reduce_variant
    workspace.prepared = False

    # Allocate locks for spinlock-based all-reduce
    num_pid_m = (M + config.block_size_m - 1) // config.block_size_m
    num_pid_n = (N + config.block_size_n - 1) // config.block_size_n
    total_tiles = num_pid_m * num_pid_n

    # Allocate locks for spinlock and one_shot variants
    if config.all_reduce_variant in ["spinlock", "one_shot"]:
        if workspace.locks is None or workspace.locks.numel() != total_tiles:
            workspace.locks = shmem.zeros((total_tiles,), dtype=torch.int32)
        else:
            workspace.locks.zero_()
    else:
        workspace.locks = None

    # Allocate auxiliary buffer for one_shot to avoid race conditions
    # (GEMM results stored here, then reduced to final output)
    if config.all_reduce_variant == "one_shot":
        if workspace.aux_buffer is None or workspace.aux_buffer.shape != (M, N):
            workspace.aux_buffer = shmem.zeros((M, N), dtype=dtype)
        else:
            workspace.aux_buffer.zero_()
    else:
        workspace.aux_buffer = None

    # Zero output tensor
    C.zero_()
    shmem.barrier()

    workspace.prepared = True
    return workspace


def matmul_all_reduce(
    shmem,
    C: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    async_op: bool = False,
    config: Optional[FusedConfig] = None,
    workspace: Optional[FusedWorkspace] = None,
) -> FusedWorkspace:
    """
    Fused matrix multiplication and all-reduce.

    Computes: C = all_reduce(A @ B) across all ranks, with ``config.all_reduce_variant``:

    - ``atomic``, ``spinlock``, ``one_shot``: one program per ``config.block_size_m`` x ``config.block_size_n``
      tile, which reduces it across ranks.
    - ``two_shot_row_major``: the GEMM sends each row shard's partials straight to the rank that owns the
      shard, which sums them and stores the sum on every rank. ``M`` must be a multiple of the number of ranks.
    - ``two_shot_compact``: rank ``x`` owns the tiles that XCD ``x`` computes; for one rank per XCD and small ``M``.
    - ``two_shot``: picks ``two_shot_compact`` when it avoids duplicate GEMM work, otherwise ``two_shot_row_major``.

    The two-shot variants take their tiles from the tritonBLAS selector (see ``matmul_all_reduce_preamble``)
    rather than from ``config.block_size_*``, and end with a device-side barrier across ranks. Their counters
    only grow, so pass the returned workspace back in.

    Args:
        shmem: Iris shmem context
        C: Output tensor (M, N) - will contain reduced result on all ranks
        A: Input matrix A (M, K) - each rank has different data (data-parallel)
        B: Input matrix B (K, N) - replicated across ranks
        async_op: If False, waits for all ranks to finish before returning. Default: False.
        config: Optional FusedConfig for tuning. If None, uses defaults.
        workspace: Optional pre-allocated workspace. If None, creates new one.

    Returns:
        workspace: Updated workspace object (can be reused for subsequent calls)

    Example:
        >>> A = shmem.randn((1024, 512), dtype=torch.float16)
        >>> B = shmem.randn((512, 2048), dtype=torch.float16)
        >>> C = shmem.zeros((1024, 2048), dtype=torch.float16)
        >>> shmem.ops.matmul_all_reduce(C, A, B)
    """
    if config is None:
        config = FusedConfig()
    require_cu_engine(config, "matmul_all_reduce")

    # Extract dimensions
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError(f"A and B must be 2D tensors, got shapes {A.shape} and {B.shape}")

    M, K = A.shape
    K_B, N = B.shape

    if K != K_B:
        raise ValueError(
            f"Incompatible matrix dimensions: A is ({M}, {K}), B is ({K_B}, {N}). "
            f"Inner dimensions must match (K={K} != K_B={K_B})"
        )

    if C.shape != (M, N):
        raise ValueError(f"Output tensor shape {C.shape} doesn't match expected ({M}, {N})")

    if A.dtype != B.dtype or A.dtype != C.dtype:
        raise ValueError(f"All tensors must have same dtype, got A:{A.dtype}, B:{B.dtype}, C:{C.dtype}")

    two_shot = config.all_reduce_variant in _TWO_SHOT_VARIANTS

    # Validate block sizes match problem dimensions
    if not two_shot:
        assert M >= config.block_size_m, f"M={M} too small for block_size_m={config.block_size_m}"
        assert K >= config.block_size_k, f"K={K} too small for block_size_k={config.block_size_k}"
        assert N >= config.block_size_n, f"N={N} too small for block_size_n={config.block_size_n}"

    # Extract strides
    stride_am, stride_ak = A.stride()
    stride_bk, stride_bn = B.stride()
    stride_cm, stride_cn = C.stride()

    # Get rank info
    rank = shmem.get_rank()
    world_size = shmem.get_num_ranks()

    from iris.host.logging.logging import _log_rank

    _log_rank(
        logging.DEBUG,
        "matmul_all_reduce: shape=(%d,%d,%d) dtype=%s variant=%s rank=%d/%d",
        M,
        N,
        K,
        A.dtype,
        config.all_reduce_variant,
        rank,
        world_size,
        rank=rank,
        num_ranks=world_size,
    )

    # Prepare workspace if needed
    needs_prepare = workspace is None or not workspace.matches(
        "matmul_all_reduce", (M, N, K), A.dtype, world_size, config.all_reduce_variant
    )

    if needs_prepare:
        workspace = matmul_all_reduce_preamble(shmem, C, A, B, config=config, workspace=workspace)

    if two_shot:
        _launch_two_shot(shmem, C, A, B, config, workspace)
        # The kernels already end with a device-side barrier across ranks.
        if not async_op:
            torch.cuda.synchronize()
        return workspace

    # Get device context for RMA
    device_context = shmem.get_device_context()

    # Launch kernel
    num_pid_m = (M + config.block_size_m - 1) // config.block_size_m
    num_pid_n = (N + config.block_size_n - 1) // config.block_size_n
    total_tiles = num_pid_m * num_pid_n
    grid = (total_tiles,)

    # Validate that the pre-allocated lock array is large enough for the current tile count.
    # This can occur when the workspace was prepared with larger block sizes (fewer tiles)
    # and is then reused with smaller block sizes (more tiles).
    if workspace.locks is not None and workspace.locks.numel() < total_tiles:
        raise ValueError(
            f"Lock array too small: have {workspace.locks.numel()} but need {total_tiles}. "
            f"Pre-allocate workspace with the smallest block sizes you intend to use."
        )

    even_k = K % config.block_size_k == 0

    iris_launch(
        _fused_matmul_all_reduce_kernel,
        grid,
        A,
        B,
        C,
        workspace.aux_buffer,
        workspace.locks,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        device_context,
        rank,
        world_size,
        config.block_size_m,
        config.block_size_n,
        config.block_size_k,
        even_k,
        config.all_reduce_variant,
        algorithm="matmul_all_reduce",
        rank=rank,
        dtype=A.dtype,
    )

    # Mark workspace as used
    if workspace is not None:
        workspace.prepared = False

    # Barrier unless async
    if not async_op:
        shmem.barrier()

    return workspace
