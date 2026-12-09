# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Advanced Micro Devices, Inc. All rights reserved.

"""
High-level API for fused matrix multiplication and all-reduce.

This module provides a torch-like interface for GEMM+All-Reduce operations,
automatically inferring dimensions, strides, and hardware parameters.
"""

from dataclasses import replace
from typing import Optional
import torch
import triton
import triton.language as tl

from tritonblas.kernels.stages import GemmContext, ScheduleContext, Tile, chiplet_transform_chunked, make_input_view
from tritonblas.matmul import _make_matmul_selector

from .config import FusedConfig
from .copy_engine_gin import RCCL_GIN, gin_copy_engine, resolve_copy_engine_backend
from .workspace import FusedWorkspace
import iris
from iris.rdma import device as rdma
from iris.host.tracing.kernel_artifacts import iris_launch
from .tritonblas_launch_wave_schedule import build_compact_xcd_schedule, build_launch_wave_plan


_MAX_ONE_SHOT_INBOX_ELEMENTS = 2**31
_COMPACT_REDUCE_NUM_SMS = 64
_COMPACT_REDUCE_BLOCK_SIZE_M = 16
_COMPACT_REDUCE_BLOCK_SIZE_N = 256


class _HostTile:
    """One host-posted tile: ``block_m`` rows of ``block_n`` elements of ``elem_size`` bytes, starting at
    address ``data``, rows ``src_stride`` bytes apart (the fields of rocm-xio's sdma_ep.Tile used here)."""

    __slots__ = ("pid_m", "pid_n", "block_m", "block_n", "elem_size", "src_stride", "data")


def _put_tiles(
    shmem,
    tiles,
    dst_rank,
    dst_ptrs,
    dst_strides,
    wait_flag=None,
    wait_value=None,
    signal_flag=None,
    signal_value=1,
    async_op=False,
    channel=0,
    signal_bits=64,
):
    """Post ``tiles`` to ``dst_rank`` through Iris's host put_tiles (strides in elements there, in bytes
    here). The completion flags this op signals are int64, hence ``signal_bits``."""
    elem_size = tiles[0].elem_size
    shmem.put_tiles(
        [t.data for t in tiles],
        to_rank=dst_rank,
        dst_addrs=list(dst_ptrs),
        data_size=elem_size,
        tile_heights=[t.block_m for t in tiles],
        tile_widths=[t.block_n for t in tiles],
        src_strides=[t.src_stride // elem_size for t in tiles],
        dst_strides=[d // elem_size for d in dst_strides],
        wait_flag=wait_flag,
        wait_value=wait_value,
        signal_flag=signal_flag,
        signal_value=signal_value,
        async_op=async_op,
        channel=channel,
        signal_bits=signal_bits,
    )


def _select_copy_engine_variant(M: int, K: int) -> str:
    """Choose the compact copy-engine path from the measured M/K crossover."""
    if 2048 <= M <= 8192:
        return "two_shot"
    if K <= 1024:
        return "two_shot_gpu_init"
    return "two_shot"


def _copy_engine_auto_config(M: int, K: int, config: Optional[FusedConfig]) -> FusedConfig:
    config = FusedConfig() if config is None else config
    return replace(config, all_reduce_variant=_select_copy_engine_variant(M, K))


@triton.jit()
def _partitioned_xcd_matmul_kernel(
    A,
    B,
    local_aux_buffer,
    reduce_buffer,
    locks,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_local_aux_m,
    stride_local_aux_n,
    stride_reduce_m,
    stride_reduce_n,
    cur_rank: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    OUTPUT_PARTITIONS: tl.constexpr,
    MAX_BATCHES_PER_PARTITION: tl.constexpr,
    STORE_LOCAL_REDUCE_SHARD: tl.constexpr,
    SIGNAL_LOCKS: tl.constexpr,
    EVEN_K: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
):
    """
    Persistent GEMM that pins output row partitions to XCD-local work.

    Program ids are interpreted as interleaved XCD lanes: pid % NUM_XCDS is the
    XCD lane, and each output row partition is assigned to partition % NUM_XCDS.
    On MI300 this keeps each rank/partition shard local to one XCD while the
    GEMM epilogue publishes batch flags for SDMA.
    """
    acc_dtype = tl.int32 if local_aux_buffer.type.element_ty == tl.int8 else tl.float32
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

    launch_pid = tl.program_id(0)
    xcd_id = launch_pid % NUM_XCDS
    local_pid = launch_pid // NUM_XCDS
    sms_per_xcd = NUM_SMS // NUM_XCDS

    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    partition_rows = tl.cdiv(M, OUTPUT_PARTITIONS)

    for partition_id in range(OUTPUT_PARTITIONS):
        if partition_id % NUM_XCDS == xcd_id:
            partition_m_start = partition_id * partition_rows
            partition_m_end = tl.minimum(partition_m_start + partition_rows, M)
            first_pid_m = partition_m_start // BLOCK_SIZE_M
            last_pid_m = tl.cdiv(partition_m_end, BLOCK_SIZE_M)
            partition_tiles_m = last_pid_m - first_pid_m
            partition_tiles = partition_tiles_m * num_pid_n

            for local_tile_id in range(local_pid, partition_tiles, sms_per_xcd):
                batch_iter = local_tile_id // sms_per_xcd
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
                mask = (
                    (rm[:, None] >= partition_m_start)
                    & (rm[:, None] < partition_m_end)
                    & (rm[:, None] < M)
                    & (rn[None, :] < N)
                )
                c = acc.to(local_aux_buffer.type.element_ty)

                if STORE_LOCAL_REDUCE_SHARD and partition_id == cur_rank:
                    rows_per_rank = M // OUTPUT_PARTITIONS
                    local_rm = rm - partition_m_start
                    owner_row_mask = (rm >= partition_m_start) & (rm < partition_m_end)
                    staged_rm = cur_rank * rows_per_rank + tl.where(owner_row_mask, local_rm, 0)
                    reduce_ptr = reduce_buffer + staged_rm[:, None] * stride_reduce_m + rn[None, :] * stride_reduce_n
                    tl.store(reduce_ptr, c, mask=mask & owner_row_mask[:, None], cache_modifier=".wt")
                else:
                    aux_ptr = local_aux_buffer + rm[:, None] * stride_local_aux_m + rn[None, :] * stride_local_aux_n
                    tl.store(aux_ptr, c, mask=mask, cache_modifier=".wt")

                if SIGNAL_LOCKS:
                    tl.debug_barrier()
                    batch_id = partition_id * MAX_BATCHES_PER_PARTITION + batch_iter
                    tl.atomic_add(locks + batch_id, 1, sem="release", scope="sys")


@triton.jit()
def _compact_xcd_matmul_kernel(
    A,
    B,
    aux_buffer,
    counters,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    PROGRAMS_PER_XCD: tl.constexpr,
    SLOTS_PER_XCD: tl.constexpr,
    NUM_WAVES: tl.constexpr,
    SDMA_WAVE_SIZE: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    EVEN_K: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
):
    """Normal TritonBLAS persistent GEMM with a compact XCD-local epilogue."""
    acc_dtype = tl.int32 if aux_buffer.type.element_ty == tl.int8 else tl.float32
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
    raw_pid = tl.program_id(0)
    xcd_id = raw_pid % NUM_XCDS
    local_program = raw_pid // NUM_XCDS
    start, total, stride = sched.persistent_tile_range()

    for tile_id in range(start, total, stride):
        wave_id = raw_pid // SDMA_WAVE_SIZE
        compact_slot = wave_id * PROGRAMS_PER_XCD + (local_program % PROGRAMS_PER_XCD)
        out_tile = sched.get_tile_from_idx(tile_id)
        acc = gemm_ctx.reduce_axis(tensor_a, tensor_b, out_tile)
        rm, rn = out_tile.indices()
        local_m = tl.arange(0, BLOCK_SIZE_M)
        local_n = tl.arange(0, BLOCK_SIZE_N)
        slot_offset = (xcd_id * SLOTS_PER_XCD + compact_slot) * BLOCK_SIZE_M * BLOCK_SIZE_N
        aux_ptr = aux_buffer + slot_offset + local_m[:, None] * BLOCK_SIZE_N + local_n[None, :]
        mask = (rm[:, None] < M) & (rn[None, :] < N)
        tl.store(aux_ptr, acc.to(aux_buffer.type.element_ty), mask=mask, cache_modifier=".wt")
        tl.debug_barrier()
        tl.atomic_add(counters + xcd_id * NUM_WAVES + wave_id, 1, sem="release", scope="sys")


@triton.jit()
def _gin_put_rects(
    from_base_ptr,
    to_base_ptr,
    from_rank,
    to_rank,
    heap_bases,
    rdma_ctx,
    signal_ptr,
    signal,
    transfer_row_offsets,
    transfer_col_offsets,
    transfer_width_bytes,
    transfer_heights,
    transfer_start,
    transfer_count,
    stride_n_bytes,
    src_pitch,
    dst_pitch,
    BACKEND: tl.constexpr,
):
    """RCCL GIN (anvil SDMA) counterpart of iris.put_rects / put_signal_rects: one put_tile per
    rectangle, the last one a put_tile_signal on ``signal_ptr`` (an int64 heap flag on ``to_rank``)
    when ``signal`` is set. The peer's SDMA queue is in order, so the flag follows every rectangle.
    Program-wide, like every iris.rdma.device call: all arguments must be program-uniform."""
    elem_size: tl.constexpr = from_base_ptr.dtype.element_ty.itemsize
    src_bytes = from_base_ptr.to(tl.pointer_type(tl.int8))
    dst_bytes = to_base_ptr.to(tl.pointer_type(tl.int8))
    for i in range(transfer_count):
        transfer_idx = transfer_start + i
        row_offset = tl.load(transfer_row_offsets + transfer_idx).to(tl.int64)
        col_offset = tl.load(transfer_col_offsets + transfer_idx).to(tl.int64)
        width_bytes = tl.load(transfer_width_bytes + transfer_idx)
        height = tl.load(transfer_heights + transfer_idx)
        byte_offset = row_offset * src_pitch + col_offset * stride_n_bytes
        if signal and (i == transfer_count - 1):
            rdma.put_tile_signal(
                src_bytes + byte_offset,
                dst_bytes + byte_offset,
                width_bytes,
                height,
                src_pitch,
                dst_pitch,
                elem_size,
                from_rank,
                to_rank,
                heap_bases,
                rdma_ctx,
                0,
                signal_ptr,
                -1,
                BACKEND,
            )
        else:
            rdma.put_tile(
                src_bytes + byte_offset,
                dst_bytes + byte_offset,
                width_bytes,
                height,
                src_pitch,
                dst_pitch,
                elem_size,
                from_rank,
                to_rank,
                heap_bases,
                rdma_ctx,
                0,
                -1,
                BACKEND,
            )


@triton.jit()
def _compact_xcd_matmul_gpu_init_kernel(
    A,
    B,
    aux_buffer,
    remote_inbox,
    counters,
    completion_signals,
    wave_tile_counts,
    owner_last_wave,
    transfer_row_offsets,
    transfer_col_offsets,
    transfer_width_bytes,
    transfer_heights,
    M,
    N,
    K,
    generation,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    heap_bases: tl.tensor,
    copy_engine_ctx: tl.tensor,
    rdma_ctx: tl.tensor,
    cur_rank: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    PROGRAMS_PER_XCD: tl.constexpr,
    SLOTS_PER_XCD: tl.constexpr,
    NUM_WAVES: tl.constexpr,
    SDMA_WAVE_SIZE: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    TILE_BYTES: tl.constexpr,
    EVEN_K: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    USE_GIN: tl.constexpr,
    BACKEND: tl.constexpr,
):
    """Normal GEMM schedule with GPU-posted dense compact-wave SDMA copies (rocm-xio queues, or RCCL GIN
    put_tile when USE_GIN)."""
    acc_dtype = tl.int32 if aux_buffer.type.element_ty == tl.int8 else tl.float32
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
    raw_pid = tl.program_id(0)
    xcd_id = raw_pid % NUM_XCDS
    local_program = raw_pid // NUM_XCDS
    wave_id = raw_pid // SDMA_WAVE_SIZE
    compact_slot = wave_id * PROGRAMS_PER_XCD + (local_program % PROGRAMS_PER_XCD)
    start, total, stride = sched.persistent_tile_range()

    for tile_id in range(start, total, stride):
        out_tile = sched.get_tile_from_idx(tile_id)
        acc = gemm_ctx.reduce_axis(tensor_a, tensor_b, out_tile)
        rm, rn = out_tile.indices()
        local_m = tl.arange(0, BLOCK_SIZE_M)
        local_n = tl.arange(0, BLOCK_SIZE_N)
        slot_offset = (xcd_id * SLOTS_PER_XCD + compact_slot) * BLOCK_SIZE_M * BLOCK_SIZE_N
        aux_ptr = aux_buffer + slot_offset + local_m[:, None] * BLOCK_SIZE_N + local_n[None, :]
        mask = (rm[:, None] < M) & (rn[None, :] < N)
        tl.store(aux_ptr, acc.to(aux_buffer.type.element_ty), mask=mask, cache_modifier=".wt")
        tl.debug_barrier()
        counter_id = xcd_id * NUM_WAVES + wave_id
        expected_count = generation * tl.load(wave_tile_counts + counter_id)
        old = tl.atomic_add(counters + counter_id, 1, sem="release", scope="sys")

        if old + 1 == expected_count and xcd_id != cur_rank:
            source_base = aux_buffer + xcd_id * SLOTS_PER_XCD * BLOCK_SIZE_M * BLOCK_SIZE_N
            destination_base = remote_inbox + cur_rank * SLOTS_PER_XCD * BLOCK_SIZE_M * BLOCK_SIZE_N
            signal_value = tl.where(tl.load(owner_last_wave + xcd_id) == wave_id, 1, 0)
            if USE_GIN:
                _gin_put_rects(
                    source_base,
                    destination_base,
                    cur_rank,
                    xcd_id,
                    heap_bases,
                    rdma_ctx,
                    completion_signals + cur_rank,
                    signal_value != 0,
                    transfer_row_offsets,
                    transfer_col_offsets,
                    transfer_width_bytes,
                    transfer_heights,
                    counter_id,
                    1,
                    TILE_BYTES,
                    TILE_BYTES,
                    TILE_BYTES,
                    BACKEND,
                )
            else:
                iris.put_signal_rects(
                    source_base,
                    destination_base,
                    cur_rank,
                    xcd_id,
                    heap_bases,
                    copy_engine_ctx,
                    completion_signals + cur_rank,
                    signal_value,
                    transfer_row_offsets,
                    transfer_col_offsets,
                    transfer_width_bytes,
                    transfer_heights,
                    counter_id,
                    1,
                    TILE_BYTES,
                    TILE_BYTES,
                    TILE_BYTES,
                    1,
                )


@triton.jit()
def _compact_xcd_reduce_kernel(
    C,
    local_aux_buffer,
    remote_inbox,
    completion_signals,
    all_gather_pid_arrivals,
    all_gather_rank_arrivals,
    expected_completion_value,
    barrier_generation,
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
    NUM_WAVES: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    REDUCE_NUM_PROGRAMS: tl.constexpr,
    REDUCE_BLOCK_SIZE_M: tl.constexpr,
    REDUCE_BLOCK_SIZE_N: tl.constexpr,
    WAIT_FOR_COMPLETION: tl.constexpr,
    OWNER_HAS_TILES: tl.constexpr,
):
    """Reduce compact slots in subtiles so remote stores have enough concurrency."""
    ctx = iris.DeviceContext.initialize(context_tensor, cur_rank, world_size)
    if WAIT_FOR_COMPLETION and OWNER_HAS_TILES:
        for source_rank in tl.static_range(0, world_size):
            if source_rank != cur_rank:
                while (
                    tl.load(completion_signals + source_rank, cache_modifier=".cv", volatile=True)
                    < expected_completion_value
                ):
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
        first_tile = chiplet_transform_chunked(raw_pid, NUM_SMS, NUM_XCDS, CHUNK_SIZE)
        tile_id = first_tile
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
            slot_offset = compact_slot * tile_elements
            local_ptr = (
                local_aux_buffer
                + (cur_rank * SLOTS_PER_XCD * tile_elements)
                + slot_offset
                + local_m[:, None] * BLOCK_SIZE_N
                + local_n[None, :]
            )
            acc = tl.load(local_ptr, mask=mask, other=0.0).to(acc_dtype)
            for source_rank in tl.static_range(0, world_size):
                if source_rank != cur_rank:
                    source_offset = (source_rank * SLOTS_PER_XCD + compact_slot) * tile_elements
                    acc += tl.load(
                        remote_inbox + source_offset + local_m[:, None] * BLOCK_SIZE_N + local_n[None, :],
                        mask=mask,
                        other=0.0,
                    ).to(acc_dtype)

            out_ptr = C + rm[:, None] * stride_cm + rn[None, :] * stride_cn
            result = acc.to(C.type.element_ty)
            tl.store(out_ptr, result, mask=mask)
            for destination_rank in tl.static_range(0, world_size):
                if destination_rank != cur_rank:
                    ctx.store(
                        out_ptr,
                        result,
                        to_rank=destination_rank,
                        mask=mask,
                        hint=(1, REDUCE_BLOCK_SIZE_N),
                    )

    ctx.exit_barrier(
        all_gather_pid_arrivals,
        all_gather_rank_arrivals,
        REDUCE_NUM_PROGRAMS,
        barrier_generation,
    )


@triton.jit()
def _partitioned_xcd_matmul_gpu_init_kernel(
    A,
    B,
    local_aux_buffer,
    reduce_buffer,
    locks,
    completion_signals,
    wave_transfer_offsets,
    wave_transfer_counts,
    transfer_row_offsets,
    transfer_col_offsets,
    transfer_width_bytes,
    transfer_heights,
    M,
    N,
    K,
    generation,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_local_aux_m,
    stride_local_aux_n,
    stride_reduce_m,
    stride_reduce_n,
    heap_bases: tl.tensor,
    copy_engine_ctx: tl.tensor,
    rdma_ctx: tl.tensor,
    cur_rank: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    OUTPUT_PARTITIONS: tl.constexpr,
    MAX_BATCHES_PER_PARTITION: tl.constexpr,
    MAX_RECTS_PER_OWNER_WAVE: tl.constexpr,
    STRIDE_N_BYTES: tl.constexpr,
    SRC_PITCH_BYTES: tl.constexpr,
    DST_PITCH_BYTES: tl.constexpr,
    EVEN_K: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    USE_GIN: tl.constexpr,
    BACKEND: tl.constexpr,
):
    """
    Two-shot GEMM with GPU-initiated SDMA posting.

    The memory layout intentionally matches host-posted two_shot:
      aux[global_row, col] for local GEMM output.
      inbox[src_rank * rows_per_rank + owner_local_row, col] on the owner.

    That keeps reduce-scatter row-major and lets us reuse the fast existing
    reduction kernel. Only the SDMA packet posting moves from host to GPU.
    """
    acc_dtype = tl.int32 if local_aux_buffer.type.element_ty == tl.int8 else tl.float32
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

    launch_pid = tl.program_id(0)
    xcd_id = launch_pid % NUM_XCDS
    local_pid = launch_pid // NUM_XCDS
    sms_per_xcd = NUM_SMS // NUM_XCDS

    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    partition_rows = tl.cdiv(M, OUTPUT_PARTITIONS)

    for partition_id in range(OUTPUT_PARTITIONS):
        if partition_id % NUM_XCDS == xcd_id:
            partition_m_start = partition_id * partition_rows
            partition_m_end = tl.minimum(partition_m_start + partition_rows, M)
            first_pid_m = partition_m_start // BLOCK_SIZE_M
            last_pid_m = tl.cdiv(partition_m_end, BLOCK_SIZE_M)
            partition_tiles_m = last_pid_m - first_pid_m
            partition_tiles = partition_tiles_m * num_pid_n

            for local_tile_id in range(local_pid, partition_tiles, sms_per_xcd):
                batch_iter = local_tile_id // sms_per_xcd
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
                mask = (
                    (rm[:, None] >= partition_m_start)
                    & (rm[:, None] < partition_m_end)
                    & (rm[:, None] < M)
                    & (rn[None, :] < N)
                )
                c = acc.to(local_aux_buffer.type.element_ty)

                if partition_id == cur_rank:
                    local_rm = rm - partition_m_start
                    owner_row_mask = (rm >= partition_m_start) & (rm < partition_m_end)
                    staged_rm = cur_rank * partition_rows + tl.where(owner_row_mask, local_rm, 0)
                    reduce_ptr = reduce_buffer + staged_rm[:, None] * stride_reduce_m + rn[None, :] * stride_reduce_n
                    tl.store(reduce_ptr, c, mask=mask & owner_row_mask[:, None], cache_modifier=".wt")
                else:
                    aux_ptr = local_aux_buffer + rm[:, None] * stride_local_aux_m + rn[None, :] * stride_local_aux_n
                    tl.store(aux_ptr, c, mask=mask, cache_modifier=".wt")

                    tl.debug_barrier()
                    flag_id = partition_id * MAX_BATCHES_PER_PARTITION + batch_iter
                    wave_start = batch_iter * sms_per_xcd
                    wave_tile_count = tl.minimum(partition_tiles - wave_start, sms_per_xcd)
                    expected_wave_count = generation * wave_tile_count
                    old = tl.atomic_add(locks + flag_id, 1, sem="release", scope="sys")

                    if old + 1 == expected_wave_count:
                        transfer_start = tl.load(wave_transfer_offsets + flag_id)
                        transfer_count = tl.load(wave_transfer_counts + flag_id)

                        if transfer_count != 0:
                            src_base = local_aux_buffer + partition_id * partition_rows * stride_local_aux_m
                            dst_base = reduce_buffer + cur_rank * partition_rows * stride_reduce_m
                            if USE_GIN:
                                _gin_put_rects(
                                    src_base,
                                    dst_base,
                                    cur_rank,
                                    partition_id,
                                    heap_bases,
                                    rdma_ctx,
                                    completion_signals + cur_rank,
                                    wave_start + sms_per_xcd >= partition_tiles,
                                    transfer_row_offsets,
                                    transfer_col_offsets,
                                    transfer_width_bytes,
                                    transfer_heights,
                                    transfer_start,
                                    transfer_count,
                                    STRIDE_N_BYTES,
                                    SRC_PITCH_BYTES,
                                    DST_PITCH_BYTES,
                                    BACKEND,
                                )
                            elif wave_start + sms_per_xcd >= partition_tiles:
                                iris.put_signal_rects(
                                    src_base,
                                    dst_base,
                                    cur_rank,
                                    partition_id,
                                    heap_bases,
                                    copy_engine_ctx,
                                    completion_signals + cur_rank,
                                    1,
                                    transfer_row_offsets,
                                    transfer_col_offsets,
                                    transfer_width_bytes,
                                    transfer_heights,
                                    transfer_start,
                                    transfer_count,
                                    STRIDE_N_BYTES,
                                    SRC_PITCH_BYTES,
                                    DST_PITCH_BYTES,
                                    MAX_RECTS_PER_OWNER_WAVE,
                                )
                            else:
                                iris.put_rects(
                                    src_base,
                                    dst_base,
                                    cur_rank,
                                    partition_id,
                                    heap_bases,
                                    copy_engine_ctx,
                                    transfer_row_offsets,
                                    transfer_col_offsets,
                                    transfer_width_bytes,
                                    transfer_heights,
                                    transfer_start,
                                    transfer_count,
                                    STRIDE_N_BYTES,
                                    SRC_PITCH_BYTES,
                                    DST_PITCH_BYTES,
                                    MAX_RECTS_PER_OWNER_WAVE,
                                )


@triton.jit()
def _matmul_all_reduce_copy_engine_wait_completion_kernel(
    completion_signals,
    expected_value,
    cur_rank: tl.constexpr,
    world_size: tl.constexpr,
):
    src_rank = tl.program_id(0)
    if src_rank >= world_size or src_rank == cur_rank:
        return
    while tl.load(completion_signals + src_rank, cache_modifier=".cv", volatile=True) < expected_value:
        pass


@triton.jit()
def _matmul_all_reduce_copy_engine_reduce_scatter_kernel(
    C,
    reduce_buffer,
    completion_signals,
    all_gather_pid_arrivals,
    all_gather_rank_arrivals,
    expected_completion_value,
    barrier_generation,
    M,
    N,
    stride_reduce_m,
    stride_reduce_n,
    stride_cm,
    stride_cn,
    context_tensor: tl.tensor,
    cur_rank: tl.constexpr,
    world_size: tl.constexpr,
    REDUCE_BLOCK_SIZE_M: tl.constexpr,
    REDUCE_BLOCK_SIZE_N: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
    REDUCE_NUM_PROGRAMS: tl.constexpr,
    WAIT_FOR_COMPLETION: tl.constexpr,
):
    """
    Persistent reduce-scatter kernel with CCL-style tile distribution.

    Each workgroup processes multiple tiles to reduce scheduling overhead.
    Reduces this rank's row band, then all-gathers it to every rank.
    """
    ctx = iris.DeviceContext.initialize(context_tensor, cur_rank, world_size)
    dst_view = iris.make_tensor_view(C, M, N, stride_cm, stride_cn)
    pid = tl.program_id(0)
    zero = pid * 0

    if WAIT_FOR_COMPLETION:
        for wait_src_rank in tl.static_range(0, world_size):
            if wait_src_rank != cur_rank:
                while (
                    tl.load(
                        completion_signals + wait_src_rank,
                        cache_modifier=".cv",
                        volatile=True,
                    )
                    < expected_completion_value
                ):
                    pass

    rows_per_rank = M // world_size
    num_pid_m = tl.cdiv(rows_per_rank, REDUCE_BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, REDUCE_BLOCK_SIZE_N)
    total_tiles = num_pid_m * num_pid_n
    acc_dtype = tl.int32 if C.type.element_ty == tl.int8 else tl.float32

    # Persistent loop with CCL-style tile distribution
    for tile_id in range(pid, total_tiles, NUM_SMS):
        # CCL-style swizzled tile coordinates
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = tile_id // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((tile_id % num_pid_in_group) % group_size_m)
        pid_n = (tile_id % num_pid_in_group) // group_size_m

        tl.assume(pid_m >= 0)
        tl.assume(pid_n >= 0)

        local_pid_m = pid_m

        rm_base = local_pid_m * REDUCE_BLOCK_SIZE_M
        rm = rm_base + tl.arange(0, REDUCE_BLOCK_SIZE_M)
        rm = tl.max_contiguous(tl.multiple_of(rm, REDUCE_BLOCK_SIZE_M), REDUCE_BLOCK_SIZE_M)

        rn_base = pid_n * REDUCE_BLOCK_SIZE_N
        rn = rn_base + tl.arange(0, REDUCE_BLOCK_SIZE_N)
        rn = tl.max_contiguous(tl.multiple_of(rn, REDUCE_BLOCK_SIZE_N), REDUCE_BLOCK_SIZE_N)

        mask = (rm[:, None] < rows_per_rank) & (rn[None, :] < N)

        acc = tl.zeros((REDUCE_BLOCK_SIZE_M, REDUCE_BLOCK_SIZE_N), dtype=acc_dtype)
        for reduce_src_rank in range(world_size):
            src_rm = reduce_src_rank * rows_per_rank + rm
            src_ptr = reduce_buffer + src_rm[:, None] * stride_reduce_m + rn[None, :] * stride_reduce_n
            data = tl.load(src_ptr, mask=mask, other=0.0)
            acc += data.to(acc_dtype)

        tile_obj = iris.Tile(
            local_pid_m,
            pid_n,
            REDUCE_BLOCK_SIZE_M,
            REDUCE_BLOCK_SIZE_N,
            acc.to(C.type.element_ty),
        )
        ctx.all_gather(tile_obj, dst_view, dim=0, src_mask=mask)

    ctx.exit_barrier(
        all_gather_pid_arrivals,
        all_gather_rank_arrivals,
        REDUCE_NUM_PROGRAMS,
        barrier_generation,
    )


@triton.jit()
def _matmul_all_reduce_copy_engine_local_reduce_kernel(
    C,
    local_aux_buffer,
    remote_inbox,
    completion_signals,
    expected_completion_value,
    M,
    N,
    stride_local_aux_m,
    stride_local_aux_n,
    stride_remote_m,
    stride_remote_n,
    stride_cm,
    stride_cn,
    cur_rank: tl.constexpr,
    world_size: tl.constexpr,
    REDUCE_BLOCK_SIZE_M: tl.constexpr,
    REDUCE_BLOCK_SIZE_N: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
    WAIT_FOR_COMPLETION: tl.constexpr,
):
    """Local one-shot reduction after SDMA has gathered every peer's full partial output."""
    if WAIT_FOR_COMPLETION:
        for wait_src_rank in tl.static_range(0, world_size):
            if wait_src_rank != cur_rank:
                while (
                    tl.load(
                        completion_signals + wait_src_rank,
                        cache_modifier=".cv",
                        volatile=True,
                    )
                    < expected_completion_value
                ):
                    pass

    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, REDUCE_BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, REDUCE_BLOCK_SIZE_N)
    total_tiles = num_pid_m * num_pid_n

    acc_dtype = tl.int32 if C.type.element_ty == tl.int8 else tl.float32

    for tile_id in range(pid, total_tiles, NUM_SMS):
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = tile_id // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((tile_id % num_pid_in_group) % group_size_m)
        pid_n = (tile_id % num_pid_in_group) // group_size_m

        tl.assume(pid_m >= 0)
        tl.assume(pid_n >= 0)

        rm_base = pid_m * REDUCE_BLOCK_SIZE_M
        rn_base = pid_n * REDUCE_BLOCK_SIZE_N
        is_full = (rm_base + REDUCE_BLOCK_SIZE_M <= M) & (rn_base + REDUCE_BLOCK_SIZE_N <= N)

        rm = rm_base + tl.arange(0, REDUCE_BLOCK_SIZE_M)
        rm = tl.max_contiguous(tl.multiple_of(rm, REDUCE_BLOCK_SIZE_M), REDUCE_BLOCK_SIZE_M)

        rn = rn_base + tl.arange(0, REDUCE_BLOCK_SIZE_N)
        rn = tl.max_contiguous(tl.multiple_of(rn, REDUCE_BLOCK_SIZE_N), REDUCE_BLOCK_SIZE_N)

        local_ptr = local_aux_buffer + rm[:, None] * stride_local_aux_m + rn[None, :] * stride_local_aux_n
        out_ptr = C + rm[:, None] * stride_cm + rn[None, :] * stride_cn

        if is_full:
            fast_local_ptr = tl.max_contiguous(
                tl.multiple_of(local_ptr, (1, REDUCE_BLOCK_SIZE_N)),
                (1, REDUCE_BLOCK_SIZE_N),
            )
            acc = tl.load(fast_local_ptr).to(acc_dtype)
            for reduce_src_rank in tl.static_range(0, world_size):
                if reduce_src_rank != cur_rank:
                    src_rm = reduce_src_rank * M + rm
                    src_ptr = remote_inbox + src_rm[:, None] * stride_remote_m + rn[None, :] * stride_remote_n
                    fast_src_ptr = tl.max_contiguous(
                        tl.multiple_of(src_ptr, (1, REDUCE_BLOCK_SIZE_N)),
                        (1, REDUCE_BLOCK_SIZE_N),
                    )
                    data = tl.load(fast_src_ptr)
                    acc += data.to(acc_dtype)

            fast_out_ptr = tl.max_contiguous(
                tl.multiple_of(out_ptr, (1, REDUCE_BLOCK_SIZE_N)),
                (1, REDUCE_BLOCK_SIZE_N),
            )
            tl.store(fast_out_ptr, acc.to(C.type.element_ty))
        else:
            mask = (rm[:, None] < M) & (rn[None, :] < N)
            acc = tl.load(local_ptr, mask=mask, other=0.0).to(acc_dtype)

            for reduce_src_rank in tl.static_range(0, world_size):
                if reduce_src_rank != cur_rank:
                    src_rm = reduce_src_rank * M + rm
                    src_ptr = remote_inbox + src_rm[:, None] * stride_remote_m + rn[None, :] * stride_remote_n
                    data = tl.load(src_ptr, mask=mask, other=0.0)
                    acc += data.to(acc_dtype)

            tl.store(out_ptr, acc.to(C.type.element_ty), mask=mask)


@triton.jit()
def _matmul_all_reduce_copy_engine_local_reduce_flat_kernel(
    C,
    local_aux_buffer,
    remote_inbox,
    completion_signals,
    expected_completion_value,
    total_elements,
    cur_rank: tl.constexpr,
    world_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUM_SMS: tl.constexpr,
    WAIT_FOR_COMPLETION: tl.constexpr,
):
    """Fast one-shot local reduction for contiguous rank-major buffers."""
    if WAIT_FOR_COMPLETION:
        for wait_src_rank in tl.static_range(0, world_size):
            if wait_src_rank != cur_rank:
                while (
                    tl.load(
                        completion_signals + wait_src_rank,
                        cache_modifier=".cv",
                        volatile=True,
                    )
                    < expected_completion_value
                ):
                    pass

    pid = tl.program_id(0)
    total_blocks = total_elements // BLOCK_SIZE
    block_offsets = tl.arange(0, BLOCK_SIZE)
    block_offsets = tl.max_contiguous(tl.multiple_of(block_offsets, BLOCK_SIZE), BLOCK_SIZE)

    acc_dtype = tl.int32 if C.type.element_ty == tl.int8 else tl.float32

    for block_id in range(pid, total_blocks, NUM_SMS):
        linear_base = block_id * BLOCK_SIZE
        linear_offsets = linear_base + block_offsets
        acc = tl.zeros((BLOCK_SIZE,), dtype=acc_dtype)

        for reduce_src_rank in tl.static_range(0, world_size):
            if reduce_src_rank == cur_rank:
                src_ptr = local_aux_buffer + linear_offsets
            else:
                src_offsets = reduce_src_rank * total_elements + linear_offsets
                src_ptr = remote_inbox + src_offsets
            src_ptr = tl.max_contiguous(tl.multiple_of(src_ptr, BLOCK_SIZE), BLOCK_SIZE)
            acc += tl.load(src_ptr).to(acc_dtype)

        out_ptr = C + linear_offsets
        out_ptr = tl.max_contiguous(tl.multiple_of(out_ptr, BLOCK_SIZE), BLOCK_SIZE)
        tl.store(out_ptr, acc.to(C.type.element_ty))


def _default_chunk_size(total_tiles: int, group_size_m: int, num_xcds: int) -> int:
    chunk_size = group_size_m * group_size_m
    if num_xcds > 0:
        chunk_size = min(chunk_size, max(1, total_tiles // num_xcds))
    return max(1, chunk_size)


def _round_up_to_multiple(value: int, multiple: int) -> int:
    if multiple <= 1:
        return max(1, value)
    return ((max(1, value) + multiple - 1) // multiple) * multiple


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _validate_one_shot_inbox_size(M: int, N: int, world_size: int):
    inbox_elements = world_size * M * N
    if inbox_elements > _MAX_ONE_SHOT_INBOX_ELEMENTS:
        raise ValueError(
            "matmul_all_reduce_copy_engine one_shot requires world_size * M * N <= 2**31 elements "
            "because the current local-reduce kernels use 32-bit element offsets; "
            f"got world_size={world_size}, M={M}, N={N}, elements={inbox_elements}."
        )


def _partitioned_xcd_gemm_num_sms(launch: dict, world_size: int) -> int:
    cached = launch.get("gemm_num_sms")
    if cached is not None:
        return int(cached)
    num_xcds = max(1, launch["num_xcds"])
    return _round_up_to_multiple(max(launch["num_sms"], min(num_xcds, world_size)), num_xcds)


def _default_reduce_num_sms() -> int:
    return 64  # CCL default comm_sms


def _reduce_block_size_n(N: int) -> int:
    # Match CCL default tile size for better performance
    return 64  # CCL default block_size_n


def _make_origami_selector(M: int, N: int, K: int, A: torch.Tensor, B: torch.Tensor, C):

    c_dtype = C.dtype if hasattr(C, "dtype") else C
    return _make_matmul_selector(
        M,
        N,
        K,
        A.dtype,
        B.dtype,
        c_dtype,
        A.device,
        streamk=False,
    )


def _build_partitioned_xcd_transfer_plan(M: int, N: int, world_size: int, launch: dict, element_size: int) -> dict:
    block_size_m = launch["block_size_m"]
    block_size_n = launch["block_size_n"]
    group_size_m = launch["group_size_m"]
    num_xcds = max(1, launch["num_xcds"])
    gemm_num_sms = _partitioned_xcd_gemm_num_sms(launch, world_size)
    sms_per_xcd = max(1, gemm_num_sms // num_xcds)
    num_pid_n = _ceil_div(N, block_size_n)
    partition_rows = _ceil_div(M, world_size)

    transfers_by_owner_wave = []
    batch_tile_counts_by_owner = []
    owner_last_wave = []
    max_batches_per_partition = 0

    for owner_rank in range(world_size):
        partition_m_start = owner_rank * partition_rows
        partition_m_end = min(partition_m_start + partition_rows, M)
        first_pid_m = partition_m_start // block_size_m
        last_pid_m = _ceil_div(partition_m_end, block_size_m)
        partition_tiles_m = max(0, last_pid_m - first_pid_m)
        owner_batches = []
        last_wave = -1

        partition_tiles = partition_tiles_m * num_pid_n
        if partition_tiles > 0:
            plan = build_launch_wave_plan(
                num_tiles_m=partition_tiles_m,
                num_tiles_n=num_pid_n,
                group_size_m=group_size_m,
                launch_grid=partition_tiles,
                wave_size=sms_per_xcd,
                num_xcds=1,
                chunk_size=1,
            )
            max_batches_per_partition = max(max_batches_per_partition, plan.num_waves)
            owner_batches = [[] for _ in range(plan.num_waves)]
            owner_counts = list(plan.wave_tile_counts)
            last_wave = max((wave_id for wave_id, count in enumerate(owner_counts) if count), default=-1)

            for transfer in plan.transfers:
                tile_m_start = (first_pid_m + transfer.m_tile_start) * block_size_m
                tile_m_end = min(tile_m_start + transfer.m_tile_count * block_size_m, M)
                seg_start = max(tile_m_start, partition_m_start)
                seg_end = min(tile_m_end, partition_m_end)
                if seg_start >= seg_end:
                    continue

                col = transfer.n_tile_start * block_size_n
                width = min(transfer.n_tile_count * block_size_n, N - col)
                local_m = seg_start - partition_m_start
                owner_batches[transfer.wave_id].append((local_m, col, width * element_size, seg_end - seg_start))
        else:
            owner_counts = []

        transfers_by_owner_wave.append(owner_batches)
        batch_tile_counts_by_owner.append(owner_counts)
        owner_last_wave.append(last_wave)

    max_batches_per_partition = max(1, max_batches_per_partition)

    wave_transfer_offsets = []
    wave_transfer_counts = []
    transfer_row_offsets = []
    transfer_col_offsets = []
    transfer_width_bytes = []
    transfer_heights = []
    flat_batch_tile_counts = []
    max_rects_per_owner_wave = 0
    running_offset = 0

    for owner_rank in range(world_size):
        owner_batches = transfers_by_owner_wave[owner_rank]
        owner_counts = batch_tile_counts_by_owner[owner_rank]
        while len(owner_batches) < max_batches_per_partition:
            owner_batches.append([])
            owner_counts.append(0)

        for batch_transfers, tile_count in zip(owner_batches, owner_counts):
            wave_transfer_offsets.append(running_offset)
            wave_transfer_counts.append(len(batch_transfers))
            flat_batch_tile_counts.append(tile_count)
            max_rects_per_owner_wave = max(max_rects_per_owner_wave, len(batch_transfers))
            for row, col, width_bytes, height in batch_transfers:
                transfer_row_offsets.append(row)
                transfer_col_offsets.append(col)
                transfer_width_bytes.append(width_bytes)
                transfer_heights.append(height)
            running_offset += len(batch_transfers)

    return {
        "gemm_num_sms": gemm_num_sms,
        "sms_per_xcd": sms_per_xcd,
        "max_batches_per_partition": max_batches_per_partition,
        "num_transfer_flags": world_size * max_batches_per_partition,
        "transfers_by_owner_wave": transfers_by_owner_wave,
        "wave_tile_counts": batch_tile_counts_by_owner,
        "flat_wave_tile_counts": flat_batch_tile_counts,
        "wave_transfer_offsets": wave_transfer_offsets,
        "wave_transfer_counts": wave_transfer_counts,
        "owner_last_wave": owner_last_wave,
        "transfer_row_offsets": transfer_row_offsets,
        "transfer_col_offsets": transfer_col_offsets,
        "transfer_width_bytes": transfer_width_bytes,
        "transfer_heights": transfer_heights,
        "max_rects_per_owner_wave": max(1, max_rects_per_owner_wave),
        "num_transfers": running_offset,
    }


def _init_transfer_workspace(
    shmem,
    workspace: FusedWorkspace,
    M: int,
    N: int,
    world_size: int,
    launch: dict,
    element_size: int,
    device: torch.device,
):
    gemm_num_sms = _partitioned_xcd_gemm_num_sms(launch, world_size)
    plan_key = (
        "partitioned_xcd",
        M,
        N,
        launch["block_size_m"],
        launch["block_size_n"],
        launch["group_size_m"],
        gemm_num_sms,
        launch["num_xcds"],
        launch["chunk_size"],
        world_size,
        element_size,
    )
    plan = _build_partitioned_xcd_transfer_plan(M, N, world_size, launch, element_size)
    workspace.transfer_plan_key = plan_key
    workspace.launch_wave_plan = None
    workspace.num_transfer_waves = plan["max_batches_per_partition"]
    workspace.num_transfer_flags = plan["num_transfer_flags"]
    workspace.batch_tiles_per_xcd = plan["sms_per_xcd"]
    workspace.max_rects_per_owner_wave = plan["max_rects_per_owner_wave"]
    workspace.num_transfers = plan["num_transfers"]
    workspace.transfers_by_owner_wave = plan["transfers_by_owner_wave"]
    workspace.wave_tile_counts_host = plan["wave_tile_counts"]
    workspace.owner_last_wave_host = plan["owner_last_wave"]
    workspace.wave_tile_counts = torch.tensor(plan["flat_wave_tile_counts"], device=device, dtype=torch.int32)
    workspace.wave_transfer_offsets = torch.tensor(plan["wave_transfer_offsets"], device=device, dtype=torch.int32)
    workspace.wave_transfer_counts = torch.tensor(plan["wave_transfer_counts"], device=device, dtype=torch.int32)
    workspace.owner_last_wave = torch.tensor(plan["owner_last_wave"], device=device, dtype=torch.int32)
    workspace.transfer_row_offsets = torch.tensor(plan["transfer_row_offsets"], device=device, dtype=torch.int32)
    workspace.transfer_col_offsets = torch.tensor(plan["transfer_col_offsets"], device=device, dtype=torch.int32)
    workspace.transfer_width_bytes = torch.tensor(plan["transfer_width_bytes"], device=device, dtype=torch.int32)
    workspace.transfer_heights = torch.tensor(plan["transfer_heights"], device=device, dtype=torch.int32)
    workspace.locks = shmem.zeros((plan["num_transfer_flags"],), dtype=torch.int32)
    # int64: the copy engine raises them with a 64-bit atomic (xio ATOMIC, RCCL GIN VA signal)
    workspace.completion_signals = shmem.zeros((world_size,), dtype=torch.int64)
    workspace.barrier_signals = shmem.zeros((2,), dtype=torch.int32)


def _init_compact_xcd_transfer_workspace(
    shmem,
    workspace: FusedWorkspace,
    schedule,
    tile_elements: int,
    element_size: int,
    device: torch.device,
):
    """Initialize tile-count counters for dense compact XCD wave transfers."""
    workspace.compact_xcd_schedule = schedule
    workspace.num_transfer_waves = schedule.num_waves
    workspace.num_transfer_flags = schedule.num_xcds * schedule.num_waves
    workspace.batch_tiles_per_xcd = schedule.programs_per_xcd
    workspace.num_transfers = sum(bool(wave) for xcd in schedule.tiles_by_xcd_wave for wave in xcd)
    wave_counts = [len(wave) for xcd in schedule.tiles_by_xcd_wave for wave in xcd]
    last_waves = [max((i for i, wave in enumerate(xcd) if wave), default=-1) for xcd in schedule.tiles_by_xcd_wave]
    workspace.locks = shmem.zeros((workspace.num_transfer_flags,), dtype=torch.int32)
    # int64: the copy engine raises them with a 64-bit atomic (xio ATOMIC, RCCL GIN VA signal)
    workspace.completion_signals = shmem.zeros((schedule.num_xcds,), dtype=torch.int64)
    workspace.barrier_signals = shmem.zeros((2,), dtype=torch.int32)
    workspace.wave_tile_counts = torch.tensor(wave_counts, device=device, dtype=torch.int32)
    workspace.owner_last_wave = torch.tensor(last_waves, device=device, dtype=torch.int32)
    workspace.transfer_row_offsets = torch.tensor(
        [
            wave_id * schedule.programs_per_xcd
            for _ in range(schedule.num_xcds)
            for wave_id in range(schedule.num_waves)
        ],
        device=device,
        dtype=torch.int32,
    )
    workspace.transfer_col_offsets = torch.zeros((workspace.num_transfer_flags,), device=device, dtype=torch.int32)
    workspace.transfer_width_bytes = torch.full(
        (workspace.num_transfer_flags,), tile_elements * element_size, device=device, dtype=torch.int32
    )
    workspace.transfer_heights = torch.tensor(wave_counts, device=device, dtype=torch.int32)


def _post_host_copy_engine_transfers(
    shmem,
    workspace: FusedWorkspace,
    local_aux_buffer: torch.Tensor,
    reduce_buffer: torch.Tensor,
    rank: int,
    world_size: int,
    rows_per_rank: int,
    prepost_generation: int,
) -> float:
    """Queue host-side SDMA wait+copy packets for the two-shot reduce-scatter."""
    element_size = local_aux_buffer.element_size()
    stride_local_aux_m, stride_local_aux_n = local_aux_buffer.stride()
    stride_reduce_m, stride_reduce_n = reduce_buffer.stride()

    transfers_by_owner_wave = workspace.transfers_by_owner_wave
    wave_tile_counts = workspace.wave_tile_counts_host
    owner_last_wave = workspace.owner_last_wave_host
    max_batches_per_partition = workspace.num_transfer_waves

    local_aux_base = local_aux_buffer.data_ptr()
    reduce_base = reduce_buffer.data_ptr()
    signal_ptr_local = workspace.completion_signals.data_ptr() + rank * workspace.completion_signals.element_size()

    for dst_rank in range(world_size):
        if dst_rank == rank:
            continue

        dst_waves = transfers_by_owner_wave[dst_rank]
        for wave_id, wave_transfers in enumerate(dst_waves):
            if not wave_transfers:
                continue

            wait_value = prepost_generation * wave_tile_counts[dst_rank][wave_id]
            flag_id = dst_rank * max_batches_per_partition + wave_id
            wait_flag = workspace.locks.data_ptr() + flag_id * workspace.locks.element_size()
            signal_flag = None
            if wave_id == owner_last_wave[dst_rank]:
                signal_flag = shmem.heap.translate(signal_ptr_local, rank, dst_rank)

            tiles = []
            dst_ptrs = []
            dst_strides = []
            for row_offset, col_offset, width_bytes, height in wave_transfers:
                width_elems = width_bytes // element_size

                tile = _HostTile()
                tile.pid_m = 0
                tile.pid_n = 0
                tile.block_m = height
                tile.block_n = width_elems
                tile.elem_size = element_size
                tile.src_stride = stride_local_aux_m * element_size

                src_offset = (
                    dst_rank * rows_per_rank + row_offset
                ) * stride_local_aux_m + col_offset * stride_local_aux_n
                tile.data = local_aux_base + src_offset * element_size

                dst_offset = (rank * rows_per_rank + row_offset) * stride_reduce_m + col_offset * stride_reduce_n
                dst_ptr_local = reduce_base + dst_offset * element_size

                tiles.append(tile)
                dst_ptrs.append(shmem.heap.translate(dst_ptr_local, rank, dst_rank))
                dst_strides.append(stride_reduce_m * element_size)

            _put_tiles(
                shmem,
                tiles,
                dst_rank=dst_rank,
                dst_ptrs=dst_ptrs,
                dst_strides=dst_strides,
                wait_flag=wait_flag,
                wait_value=wait_value,
                signal_flag=signal_flag,
                signal_value=1,
                async_op=True,
                channel=0,
            )


def _post_compact_xcd_transfers(
    shmem,
    workspace: FusedWorkspace,
    rank: int,
    prepost_generation: int,
) -> float:
    """Prepost one dense SDMA transfer for every non-empty destination XCD wave."""
    schedule = workspace.compact_xcd_schedule
    if schedule is None:
        raise ValueError("compact XCD schedule is not initialized")

    aux_buffer = workspace.aux_buffer
    remote_inbox = workspace.a_inbox
    element_size = aux_buffer.element_size()
    tile_elements = aux_buffer.shape[1]
    signal_ptr_local = workspace.completion_signals.data_ptr() + rank * workspace.completion_signals.element_size()

    for destination_rank in range(schedule.num_xcds):
        if destination_rank == rank:
            continue
        waves = schedule.tiles_by_xcd_wave[destination_rank]
        last_wave = max((wave_id for wave_id, tiles in enumerate(waves) if tiles), default=-1)
        for wave_id, tiles_in_wave in enumerate(waves):
            if not tiles_in_wave:
                continue
            tile = _HostTile()
            tile.pid_m = 0
            tile.pid_n = 0
            tile.block_m = len(tiles_in_wave)
            tile.block_n = tile_elements
            tile.elem_size = element_size
            tile.src_stride = tile_elements * element_size
            source_row = destination_rank * schedule.slots_per_xcd + wave_id * schedule.programs_per_xcd
            destination_row = rank * schedule.slots_per_xcd + wave_id * schedule.programs_per_xcd
            tile.data = aux_buffer.data_ptr() + source_row * tile_elements * element_size
            destination_ptr = remote_inbox.data_ptr() + destination_row * tile_elements * element_size
            signal_flag = None
            if wave_id == last_wave:
                signal_flag = shmem.heap.translate(signal_ptr_local, rank, destination_rank)
            _put_tiles(
                shmem,
                [tile],
                dst_rank=destination_rank,
                dst_ptrs=[shmem.heap.translate(destination_ptr, rank, destination_rank)],
                dst_strides=[tile_elements * element_size],
                wait_flag=workspace.locks.data_ptr()
                + (destination_rank * schedule.num_waves + wave_id) * workspace.locks.element_size(),
                wait_value=prepost_generation * len(tiles_in_wave),
                signal_flag=signal_flag,
                signal_value=1,
                async_op=True,
                channel=0,
            )


def _post_host_copy_engine_broadcast_transfers(
    shmem,
    workspace: FusedWorkspace,
    local_aux_buffer: torch.Tensor,
    remote_inbox: torch.Tensor,
    rank: int,
    world_size: int,
    M: int,
    prepost_generation: int,
) -> float:
    """Queue host-side SDMA wait+copy packets for the one-shot all-gather of GEMM partials."""
    element_size = local_aux_buffer.element_size()
    stride_local_aux_m, stride_local_aux_n = local_aux_buffer.stride()
    stride_remote_m, stride_remote_n = remote_inbox.stride()

    transfers_by_partition_wave = workspace.transfers_by_owner_wave
    wave_tile_counts = workspace.wave_tile_counts_host
    max_batches_per_partition = workspace.num_transfer_waves
    partition_rows = _ceil_div(M, world_size)

    local_aux_base = local_aux_buffer.data_ptr()
    remote_base = remote_inbox.data_ptr()
    signal_ptr_local = workspace.completion_signals.data_ptr() + rank * workspace.completion_signals.element_size()

    transfer_work = []
    for partition_id, partition_waves in enumerate(transfers_by_partition_wave):
        partition_m_start = partition_id * partition_rows
        for wave_id, wave_transfers in enumerate(partition_waves):
            if wave_transfers:
                transfer_work.append((partition_id, partition_m_start, wave_id, wave_transfers))

    for dst_rank in range(world_size):
        if dst_rank == rank:
            continue

        for work_idx, (partition_id, partition_m_start, wave_id, wave_transfers) in enumerate(transfer_work):
            wait_value = prepost_generation * wave_tile_counts[partition_id][wave_id]
            flag_id = partition_id * max_batches_per_partition + wave_id
            wait_flag = workspace.locks.data_ptr() + flag_id * workspace.locks.element_size()
            signal_flag = None
            if work_idx == len(transfer_work) - 1:
                signal_flag = shmem.heap.translate(signal_ptr_local, rank, dst_rank)

            tiles = []
            dst_ptrs = []
            dst_strides = []
            for row_offset, col_offset, width_bytes, height in wave_transfers:
                width_elems = width_bytes // element_size
                global_row = partition_m_start + row_offset

                tile = _HostTile()
                tile.pid_m = 0
                tile.pid_n = 0
                tile.block_m = height
                tile.block_n = width_elems
                tile.elem_size = element_size
                tile.src_stride = stride_local_aux_m * element_size

                src_offset = global_row * stride_local_aux_m + col_offset * stride_local_aux_n
                tile.data = local_aux_base + src_offset * element_size

                dst_offset = (rank * M + global_row) * stride_remote_m + col_offset * stride_remote_n
                dst_ptr_local = remote_base + dst_offset * element_size

                tiles.append(tile)
                dst_ptrs.append(shmem.heap.translate(dst_ptr_local, rank, dst_rank))
                dst_strides.append(stride_remote_m * element_size)

            _put_tiles(
                shmem,
                tiles,
                dst_rank=dst_rank,
                dst_ptrs=dst_ptrs,
                dst_strides=dst_strides,
                wait_flag=wait_flag,
                wait_value=wait_value,
                signal_flag=signal_flag,
                signal_value=1,
                async_op=True,
                channel=0,
            )


def matmul_all_reduce_copy_engine_prepost_transfers(
    shmem,
    A: torch.Tensor,
    B: torch.Tensor,
    workspace: FusedWorkspace,
) -> float:
    """Queue SDMA wait+copy packets before the timed GEMM launch."""
    if workspace is None:
        raise ValueError("workspace is required when preposting copy-engine transfers")

    # Prepost manages its own generation counter.
    # Increment first, then use the new value for wait/signal.
    prepost_generation = workspace.prepost_generation + 1
    workspace.prepost_generation = prepost_generation

    if workspace.variant not in ("one_shot", "two_shot", "two_shot_row_major"):
        return 0.0
    if workspace.a_inbox is None:
        raise ValueError("copy-engine workspace must have a_inbox before preposting")
    if workspace.variant == "two_shot" and workspace.aux_buffer is None:
        raise ValueError("two_shot copy-engine workspace must have aux_buffer before preposting")

    M, _ = A.shape
    N = B.shape[1]
    world_size = shmem.get_num_ranks()
    launch = workspace.launch_params
    if launch is None:
        raise ValueError("workspace.launch_params must be initialized before preposting")
    if workspace.variant == "two_shot" and workspace.compact_xcd_schedule is not None:
        return _post_compact_xcd_transfers(shmem, workspace, shmem.get_rank(), prepost_generation)
    if workspace.transfers_by_owner_wave is None or workspace.wave_tile_counts_host is None:
        raise ValueError("copy-engine transfer workspace is not initialized; call preamble first")

    if workspace.variant == "one_shot":
        rank = shmem.get_rank()
        local_inbox_slice = workspace.a_inbox[rank * M : (rank + 1) * M, :]
        return _post_host_copy_engine_broadcast_transfers(
            shmem,
            workspace,
            local_inbox_slice,
            workspace.a_inbox,
            rank,
            world_size,
            M,
            prepost_generation,
        )

    return _post_host_copy_engine_transfers(
        shmem,
        workspace,
        workspace.aux_buffer,
        workspace.a_inbox,
        shmem.get_rank(),
        world_size,
        M // world_size,
        prepost_generation,
    )


def _selector_active_cus(selector, device: torch.device) -> int:
    active_cus = getattr(selector, "_ACTIVE_CU", None)
    if active_cus is None or active_cus <= 0:
        props = torch.cuda.get_device_properties(device)
        active_cus = props.multi_processor_count
    return int(active_cus)


def _matmul_all_reduce_copy_engine_launch_params(
    M: int,
    N: int,
    selector,
    device: torch.device,
) -> dict:
    block_size_m = selector.block_m
    block_size_n = selector.block_n
    block_size_k = selector.block_k
    group_size_m = selector.group_m
    num_stages = getattr(selector, "num_stages", 2)

    # Origami calls this num_sms, but it is the XCD/chiplet workgroup mapping
    # count used by chiplet_transform_chunked, not the persistent launch grid.
    num_xcds = selector.num_sms
    if num_xcds <= 0:
        num_xcds = 1

    num_tiles_m = (M + block_size_m - 1) // block_size_m
    num_tiles_n = (N + block_size_n - 1) // block_size_n
    total_tiles = num_tiles_m * num_tiles_n
    num_sms = min(_selector_active_cus(selector, device), total_tiles)
    chunk_size = _default_chunk_size(num_sms, group_size_m, num_xcds)

    return {
        "block_size_m": block_size_m,
        "block_size_n": block_size_n,
        "block_size_k": block_size_k,
        "group_size_m": group_size_m,
        "num_xcds": num_xcds,
        "num_tiles_m": num_tiles_m,
        "num_tiles_n": num_tiles_n,
        "total_tiles": total_tiles,
        "num_sms": num_sms,
        "chunk_size": chunk_size,
        "num_warps": 8,
        "num_stages": num_stages,
        "matrix_instr_nonkdim": 16,
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "reduce_block_size_m": 32,  # Match CCL default block_size_m
        "reduce_block_size_n": _reduce_block_size_n(N),
        "reduce_num_sms": _default_reduce_num_sms(),
    }


def matmul_all_reduce_copy_engine_preamble(
    shmem,
    C: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    config: Optional[FusedConfig] = None,
    selector=None,
    out_dtype: Optional[torch.dtype] = None,
) -> FusedWorkspace:
    """
    Allocate temporary buffers for matmul_all_reduce_copy_engine.

    Args:
        shmem: Iris shmem context
        C: Output tensor (M, N)
        A: Input matrix A (M, K)
        B: Input matrix B (K, N)
        config: Optional FusedConfig. If None, uses defaults.
        selector: Optional pre-built tritonBLAS Origami selector.
        out_dtype: Optional output dtype for selector construction.
            preamble always creates a fresh workspace and initializes counters.

    Returns:
        FusedWorkspace instance ready for kernel launch.
    """
    if config is None:
        config = FusedConfig()

    M, K = A.shape[:2]
    N = B.shape[1]
    dtype = A.dtype
    world_size = shmem.get_num_ranks()

    config.validate(world_size=world_size)

    if config.all_reduce_variant == "one_shot":
        _validate_one_shot_inbox_size(M, N, world_size)

    if config.all_reduce_variant in ("two_shot_row_major", "two_shot_gpu_init_row_major") and M % world_size != 0:
        raise ValueError(
            "matmul_all_reduce_copy_engine two_shot_gpu_init_row_major requires M to be divisible by world_size "
            "because the final all-gather uses equal row shards."
        )

    if selector is None:
        c_dtype = dtype if out_dtype is None else out_dtype
        selector = _make_origami_selector(M, N, K, A, B, c_dtype)
    launch = _matmul_all_reduce_copy_engine_launch_params(M, N, selector, A.device)
    if config.all_reduce_variant in ("two_shot", "two_shot_gpu_init"):
        if launch["num_xcds"] != world_size:
            raise ValueError(
                "compact two_shot requires selector.num_sms (the XCD count) to equal world_size; "
                f"got num_xcds={launch['num_xcds']}, world_size={world_size}"
            )
        compact_schedule = build_compact_xcd_schedule(
            launch["num_tiles_m"],
            launch["num_tiles_n"],
            launch["group_size_m"],
            # The builder preserves TritonBLAS's full tile grid internally and
            # uses this active-CU count only as the SDMA readiness-wave size.
            launch["num_sms"],
            world_size,
        )
        launch["gemm_num_sms"] = compact_schedule.launch_grid
        launch["chunk_size"] = compact_schedule.chunk_size
    else:
        compact_schedule = None
        launch["gemm_num_sms"] = _partitioned_xcd_gemm_num_sms(launch, world_size)
    if config.all_reduce_variant in (
        "two_shot",
        "two_shot_gpu_init",
        "two_shot_gpu_init_row_major",
    ):
        launch["reduce_num_sms"] = _default_reduce_num_sms()
    else:
        launch["reduce_num_sms"] = launch["num_sms"]

    workspace = FusedWorkspace()

    workspace.operation = "matmul_all_reduce_copy_engine"
    workspace.shape = (M, N, K)
    workspace.dtype = dtype
    workspace.world_size = world_size
    workspace.variant = config.all_reduce_variant
    workspace.selector = selector
    workspace.config = config
    workspace.launch_params = launch

    if config.all_reduce_variant in ("two_shot", "two_shot_gpu_init"):
        tile_elements = launch["block_size_m"] * launch["block_size_n"]
        workspace.aux_buffer = shmem.empty((world_size * compact_schedule.slots_per_xcd, tile_elements), dtype=dtype)
        workspace.a_inbox = shmem.empty((world_size * compact_schedule.slots_per_xcd, tile_elements), dtype=dtype)
        _init_compact_xcd_transfer_workspace(
            shmem,
            workspace,
            compact_schedule,
            tile_elements,
            A.element_size(),
            A.device,
        )
    elif config.all_reduce_variant in ("two_shot_row_major", "two_shot_gpu_init_row_major"):
        workspace.aux_buffer = shmem.empty((M, N), dtype=dtype)
        workspace.a_inbox = shmem.empty((M, N), dtype=dtype)
    else:
        workspace.aux_buffer = None
        workspace.a_inbox = shmem.empty((M * world_size, N), dtype=dtype)

    if config.all_reduce_variant not in (
        "two_shot",
        "two_shot_gpu_init",
    ):
        _init_transfer_workspace(shmem, workspace, M, N, world_size, launch, A.element_size(), A.device)
    workspace.locks.zero_()
    workspace.completion_signals.zero_()
    workspace.barrier_signals.zero_()
    workspace.generation = 0
    workspace.prepost_generation = 0

    return workspace


def matmul_all_reduce_copy_engine_auto_preamble(
    shmem,
    C: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    config: Optional[FusedConfig] = None,
    selector=None,
    out_dtype: Optional[torch.dtype] = None,
) -> FusedWorkspace:
    """Allocate a copy-engine workspace selected from the measured M/K heuristic."""
    M, K = A.shape[:2]
    selected_config = _copy_engine_auto_config(M, K, config)
    return matmul_all_reduce_copy_engine_preamble(
        shmem,
        C,
        A,
        B,
        config=selected_config,
        selector=selector,
        out_dtype=out_dtype,
    )


def matmul_all_reduce_copy_engine_auto(
    shmem,
    C: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    async_op: bool = False,
    config: Optional[FusedConfig] = None,
    workspace: Optional[FusedWorkspace] = None,
    copy_engine_transfers_preposted: bool = False,
    split_completion_wait: bool = False,
) -> FusedWorkspace:
    """Run the compact copy-engine variant selected from M and K."""
    if workspace is None:
        M, K = A.shape[:2]
        selected_config = _copy_engine_auto_config(M, K, config)
    else:
        selected_config = workspace.config
        if selected_config is None:
            M, K = A.shape[:2]
            selected_config = _copy_engine_auto_config(M, K, config)
    return matmul_all_reduce_copy_engine(
        shmem,
        C,
        A,
        B,
        async_op=async_op,
        config=selected_config,
        workspace=workspace,
        copy_engine_transfers_preposted=copy_engine_transfers_preposted,
        split_completion_wait=split_completion_wait,
    )


def matmul_all_reduce_copy_engine(
    shmem,
    C: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    async_op: bool = False,
    config: Optional[FusedConfig] = None,
    workspace: Optional[FusedWorkspace] = None,
    copy_engine_transfers_preposted: bool = False,
    split_completion_wait: bool = False,
    copy_engine_backend: Optional[str] = None,
) -> FusedWorkspace:
    """
    Fused matrix multiplication and all-reduce using SDMA copy-engine transfers.

    Computes: C = all_reduce(A @ B) across all ranks. The one_shot variant
    broadcasts every rank's GEMM output to all peers and reduces locally; the
    compact two_shot variant transfers XCD-local tile slots to their owner rank,
    reduces them, then publishes the reduced output tiles to every rank.

    Args:
        shmem: Iris shmem context
        C: Output tensor (M, N) - will contain reduced result on all ranks
        A: Input matrix A (M, K) - each rank has different data (data-parallel)
        B: Input matrix B (K, N) - replicated across ranks
        async_op: If False, performs barrier at end. Default: False.
        config: Optional FusedConfig for tuning. If None, uses defaults.
        workspace: Optional pre-allocated workspace. If None, creates new one.
        copy_engine_transfers_preposted: If True, the SDMA wait+copy
            packets for this generation were already queued by the caller,
            usually from a benchmark preamble_fn outside the timed region.
        split_completion_wait: If True, launch a separate completion-wait
            kernel and run the reduce kernel with its inline completion wait
            disabled. This is intended for profiling wait time, not the hot
            benchmark path.
        copy_engine_backend: "xio" (rocm-xio queues, ``engines=("sdma",)``) or "rccl_gin" (RCCL's
            anvil SDMA GIN backend, ``engines=("rdma",)`` with ``NCCL_GIN_TYPE=7``; the GPU-posted
            two_shot_gpu_init[_row_major] variants only). None (default) picks the one ``shmem`` was
            set up for.

    Returns:
        workspace: Updated workspace object (can be reused for subsequent calls)

    Example:
        >>> A = shmem.randn((1024, 512), dtype=torch.float16)
        >>> B = shmem.randn((512, 2048), dtype=torch.float16)
        >>> C = shmem.zeros((1024, 2048), dtype=torch.float16)
        >>> shmem.ops.matmul_all_reduce_copy_engine(C, A, B)
    """
    if config is None and workspace is not None and workspace.config is not None:
        config = workspace.config
    if config is None:
        config = FusedConfig()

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

    # Extract strides
    stride_am, stride_ak = A.stride()
    stride_bk, stride_bn = B.stride()
    stride_cm, stride_cn = C.stride()

    # Get rank info
    rank = shmem.get_rank()
    world_size = shmem.get_num_ranks()

    config.validate(world_size=world_size)

    # Copy-engine backend: rocm-xio queues, or RCCL GIN (anvil SDMA) for the GPU-posted variants, whose
    # GEMM kernel then links the GIN shim and issues put_tile / put_tile_signal itself.
    backend = resolve_copy_engine_backend(shmem, copy_engine_backend)
    use_gin = backend == RCCL_GIN
    if use_gin and config.all_reduce_variant not in ("two_shot_gpu_init", "two_shot_gpu_init_row_major"):
        raise NotImplementedError(
            f"copy_engine_backend='rccl_gin' supports the GPU-posted two_shot_gpu_init[_row_major] variants, "
            f"not {config.all_reduce_variant!r}"
        )
    if use_gin:
        gin = gin_copy_engine(shmem)
        copy_engine_ctx = shmem.get_heap_bases()  # unused on the GIN path; any tensor will do
        rdma_ctx, gin_backend_id = gin.rdma_ctx, gin.backend_id
        gin_launch_kwargs = {"extern_libs": gin.extern_libs}
    else:
        copy_engine_ctx = shmem.get_copy_engine_ctx()
        rdma_ctx, gin_backend_id = shmem.get_heap_bases(), 1  # unused on the xio path
        gin_launch_kwargs = {}

    if config.all_reduce_variant == "one_shot":
        _validate_one_shot_inbox_size(M, N, world_size)
    if config.all_reduce_variant in ("two_shot_row_major", "two_shot_gpu_init_row_major") and M % world_size != 0:
        raise ValueError(
            "matmul_all_reduce_copy_engine two_shot_gpu_init_row_major requires M to be divisible by world_size "
            "because the final all-gather uses equal row shards."
        )

    # Prepare workspace if needed
    if workspace is None:
        workspace = matmul_all_reduce_copy_engine_preamble(
            shmem,
            C,
            A,
            B,
            config=config,
            out_dtype=C.dtype,
        )

    expected_shape = (M, N, K)
    if (
        workspace.operation != "matmul_all_reduce_copy_engine"
        or workspace.shape != expected_shape
        or workspace.dtype != A.dtype
        or workspace.world_size != world_size
        or workspace.variant != config.all_reduce_variant
        or workspace.launch_params is None
        or workspace.a_inbox is None
        or workspace.locks is None
        or workspace.completion_signals is None
        or workspace.barrier_signals is None
    ):
        raise ValueError("workspace must be created by matmul_all_reduce_copy_engine_preamble for this call")

    generation = workspace.generation + 1
    workspace.generation = generation

    launch = workspace.launch_params

    block_size_m = launch["block_size_m"]
    block_size_n = launch["block_size_n"]
    block_size_k = launch["block_size_k"]

    even_k = K % block_size_k == 0
    launch_kwargs = {
        "num_warps": launch["num_warps"],
        "matrix_instr_nonkdim": launch["matrix_instr_nonkdim"],
    }
    if launch["num_stages"] is not None:
        launch_kwargs["num_stages"] = launch["num_stages"]

    if config.all_reduce_variant == "one_shot":
        # Rank-major all-inbox layout:
        # a_inbox[src_rank * M + row, col] holds src_rank's GEMM partial.
        gemm_output_buffer = workspace.a_inbox[rank * M : (rank + 1) * M, :]
    else:
        gemm_output_buffer = workspace.aux_buffer
    stride_local_aux_m, stride_local_aux_n = gemm_output_buffer.stride()
    reduce_buffer = workspace.a_inbox
    stride_reduce_m, stride_reduce_n = reduce_buffer.stride()

    gemm_num_sms = launch.get("gemm_num_sms")
    if gemm_num_sms is None:
        gemm_num_sms = _partitioned_xcd_gemm_num_sms(launch, world_size)
        launch["gemm_num_sms"] = gemm_num_sms
    if config.all_reduce_variant == "two_shot":
        compact_schedule = workspace.compact_xcd_schedule
        if compact_schedule is None:
            raise ValueError("two_shot workspace is missing its compact XCD schedule")
        iris_launch(
            _compact_xcd_matmul_kernel,
            (compact_schedule.launch_grid,),
            A,
            B,
            gemm_output_buffer,
            workspace.locks,
            M,
            N,
            K,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            block_size_m,
            block_size_n,
            block_size_k,
            launch["group_size_m"],
            compact_schedule.launch_grid,
            world_size,
            compact_schedule.programs_per_xcd,
            compact_schedule.slots_per_xcd,
            compact_schedule.num_waves,
            compact_schedule.sdma_wave_size,
            compact_schedule.chunk_size,
            even_k,
            launch["allow_tf32"],
            algorithm="matmul_all_reduce_copy_engine_compact_xcd_gemm",
            rank=rank,
            dtype=A.dtype,
            **launch_kwargs,
        )
    elif config.all_reduce_variant == "two_shot_gpu_init":
        compact_schedule = workspace.compact_xcd_schedule
        tile_bytes = block_size_m * block_size_n * A.element_size()
        iris_launch(
            _compact_xcd_matmul_gpu_init_kernel,
            (compact_schedule.launch_grid,),
            A,
            B,
            gemm_output_buffer,
            workspace.a_inbox,
            workspace.locks,
            workspace.completion_signals,
            workspace.wave_tile_counts,
            workspace.owner_last_wave,
            workspace.transfer_row_offsets,
            workspace.transfer_col_offsets,
            workspace.transfer_width_bytes,
            workspace.transfer_heights,
            M,
            N,
            K,
            generation,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            shmem.get_heap_bases(),
            copy_engine_ctx,
            rdma_ctx,
            rank,
            block_size_m,
            block_size_n,
            block_size_k,
            launch["group_size_m"],
            compact_schedule.launch_grid,
            world_size,
            compact_schedule.programs_per_xcd,
            compact_schedule.slots_per_xcd,
            compact_schedule.num_waves,
            compact_schedule.sdma_wave_size,
            compact_schedule.chunk_size,
            tile_bytes,
            even_k,
            launch["allow_tf32"],
            use_gin,
            gin_backend_id,
            algorithm="matmul_all_reduce_copy_engine_compact_xcd_gpu_init_gemm",
            rank=rank,
            dtype=A.dtype,
            **launch_kwargs,
            **gin_launch_kwargs,
        )
    elif config.all_reduce_variant == "two_shot_gpu_init_row_major":
        element_size = A.element_size()
        iris_launch(
            _partitioned_xcd_matmul_gpu_init_kernel,
            (gemm_num_sms,),
            A,
            B,
            gemm_output_buffer,
            reduce_buffer,
            workspace.locks,
            workspace.completion_signals,
            workspace.wave_transfer_offsets,
            workspace.wave_transfer_counts,
            workspace.transfer_row_offsets,
            workspace.transfer_col_offsets,
            workspace.transfer_width_bytes,
            workspace.transfer_heights,
            M,
            N,
            K,
            generation,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            stride_local_aux_m,
            stride_local_aux_n,
            stride_reduce_m,
            stride_reduce_n,
            shmem.get_heap_bases(),
            copy_engine_ctx,
            rdma_ctx,
            rank,
            block_size_m,
            block_size_n,
            block_size_k,
            launch["group_size_m"],
            gemm_num_sms,
            launch["num_xcds"],
            launch["chunk_size"],
            world_size,
            workspace.num_transfer_waves,
            workspace.max_rects_per_owner_wave,
            stride_local_aux_n * element_size,
            stride_local_aux_m * element_size,
            stride_reduce_m * element_size,
            even_k,
            launch["allow_tf32"],
            use_gin,
            gin_backend_id,
            algorithm="matmul_all_reduce_copy_engine_gpu_init_gemm",
            rank=rank,
            dtype=A.dtype,
            **launch_kwargs,
            **gin_launch_kwargs,
        )
    else:
        iris_launch(
            _partitioned_xcd_matmul_kernel,
            (gemm_num_sms,),
            A,
            B,
            gemm_output_buffer,
            reduce_buffer,
            workspace.locks,
            M,
            N,
            K,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            stride_local_aux_m,
            stride_local_aux_n,
            stride_reduce_m,
            stride_reduce_n,
            rank,
            block_size_m,
            block_size_n,
            block_size_k,
            launch["group_size_m"],
            gemm_num_sms,
            launch["num_xcds"],
            launch["chunk_size"],
            world_size,
            workspace.num_transfer_waves,
            config.all_reduce_variant == "two_shot_row_major",
            True,
            even_k,
            launch["allow_tf32"],
            algorithm="matmul_all_reduce_copy_engine_partitioned_xcd_gemm",
            rank=rank,
            dtype=A.dtype,
            **launch_kwargs,
        )

    if not copy_engine_transfers_preposted and config.all_reduce_variant in (
        "one_shot",
        "two_shot",
        "two_shot_row_major",
    ):
        matmul_all_reduce_copy_engine_prepost_transfers(
            shmem,
            A,
            B,
            workspace,
        )

    if config.all_reduce_variant == "one_shot":
        reduce_block_size_m = 1
        reduce_block_size_n = 512
        num_sms = max(launch["reduce_num_sms"], launch["num_sms"] * 3)
        wait_for_completion = True
        if split_completion_wait:
            iris_launch(
                _matmul_all_reduce_copy_engine_wait_completion_kernel,
                (world_size,),
                workspace.completion_signals,
                generation,
                cur_rank=rank,
                world_size=world_size,
                algorithm="matmul_all_reduce_copy_engine_wait_completion",
                rank=rank,
                dtype=A.dtype,
                num_warps=1,
            )
            wait_for_completion = False

        total_reduce_elements = M * N
        use_flat_local_reduce = (
            C.is_contiguous()
            and gemm_output_buffer.is_contiguous()
            and workspace.a_inbox.is_contiguous()
            and total_reduce_elements % reduce_block_size_n == 0
        )

        if use_flat_local_reduce:
            total_reduce_blocks = total_reduce_elements // reduce_block_size_n
            reduce_grid = (min(num_sms, total_reduce_blocks),)
            iris_launch(
                _matmul_all_reduce_copy_engine_local_reduce_flat_kernel,
                reduce_grid,
                C,
                gemm_output_buffer,
                workspace.a_inbox,
                workspace.completion_signals,
                generation,
                total_reduce_elements,
                cur_rank=rank,
                world_size=world_size,
                BLOCK_SIZE=reduce_block_size_n,
                NUM_SMS=num_sms,
                WAIT_FOR_COMPLETION=wait_for_completion,
                algorithm="matmul_all_reduce_copy_engine_local_reduce_flat",
                rank=rank,
                dtype=A.dtype,
                num_warps=4,
                num_stages=2,
            )
        else:
            reduce_tiles_m = (M + reduce_block_size_m - 1) // reduce_block_size_m
            reduce_tiles_n = (N + reduce_block_size_n - 1) // reduce_block_size_n
            total_reduce_tiles = reduce_tiles_m * reduce_tiles_n
            reduce_grid = (min(num_sms, total_reduce_tiles),)
            iris_launch(
                _matmul_all_reduce_copy_engine_local_reduce_kernel,
                reduce_grid,
                C,
                gemm_output_buffer,
                workspace.a_inbox,
                workspace.completion_signals,
                generation,
                M,
                N,
                gemm_output_buffer.stride(0),
                gemm_output_buffer.stride(1),
                workspace.a_inbox.stride(0),
                workspace.a_inbox.stride(1),
                C.stride(0),
                C.stride(1),
                cur_rank=rank,
                world_size=world_size,
                REDUCE_BLOCK_SIZE_M=reduce_block_size_m,
                REDUCE_BLOCK_SIZE_N=reduce_block_size_n,
                GROUP_SIZE_M=launch["group_size_m"],
                NUM_SMS=num_sms,
                WAIT_FOR_COMPLETION=wait_for_completion,
                algorithm="matmul_all_reduce_copy_engine_local_reduce",
                rank=rank,
                dtype=A.dtype,
                num_warps=4,
                num_stages=1,
            )

    if config.all_reduce_variant in ("two_shot", "two_shot_gpu_init"):
        compact_schedule = workspace.compact_xcd_schedule
        reduce_block_size_m = min(_COMPACT_REDUCE_BLOCK_SIZE_M, block_size_m)
        reduce_block_size_n = min(_COMPACT_REDUCE_BLOCK_SIZE_N, block_size_n)
        subtiles_per_slot = _ceil_div(block_size_m, reduce_block_size_m) * _ceil_div(block_size_n, reduce_block_size_n)
        reduce_grid = (min(_COMPACT_REDUCE_NUM_SMS, compact_schedule.slots_per_xcd * subtiles_per_slot),)
        owner_has_tiles = any(compact_schedule.tiles_by_xcd_wave[rank])
        wait_for_completion = not split_completion_wait and owner_has_tiles
        if split_completion_wait and owner_has_tiles:
            iris_launch(
                _matmul_all_reduce_copy_engine_wait_completion_kernel,
                (world_size,),
                workspace.completion_signals,
                generation,
                cur_rank=rank,
                world_size=world_size,
                algorithm="matmul_all_reduce_copy_engine_wait_completion",
                rank=rank,
                dtype=A.dtype,
                num_warps=1,
            )
        iris_launch(
            _compact_xcd_reduce_kernel,
            reduce_grid,
            C,
            workspace.aux_buffer,
            workspace.a_inbox,
            workspace.completion_signals,
            workspace.barrier_signals,
            workspace.barrier_signals[1:],
            generation,
            generation,
            M,
            N,
            C.stride(0),
            C.stride(1),
            shmem.get_device_context(),
            cur_rank=rank,
            world_size=world_size,
            BLOCK_SIZE_M=block_size_m,
            BLOCK_SIZE_N=block_size_n,
            GROUP_SIZE_M=launch["group_size_m"],
            NUM_SMS=compact_schedule.launch_grid,
            PROGRAMS_PER_XCD=compact_schedule.programs_per_xcd,
            SLOTS_PER_XCD=compact_schedule.slots_per_xcd,
            NUM_WAVES=compact_schedule.num_waves,
            NUM_XCDS=world_size,
            CHUNK_SIZE=compact_schedule.chunk_size,
            REDUCE_NUM_PROGRAMS=reduce_grid[0],
            REDUCE_BLOCK_SIZE_M=reduce_block_size_m,
            REDUCE_BLOCK_SIZE_N=reduce_block_size_n,
            WAIT_FOR_COMPLETION=wait_for_completion,
            OWNER_HAS_TILES=owner_has_tiles,
            algorithm="matmul_all_reduce_copy_engine_compact_xcd_reduce",
            rank=rank,
            dtype=A.dtype,
            num_warps=4,
        )

    if config.all_reduce_variant in ("two_shot_row_major", "two_shot_gpu_init_row_major"):
        reduce_block_size_m = launch["reduce_block_size_m"]
        reduce_block_size_n = launch["reduce_block_size_n"]
        rows_per_rank = M // world_size
        reduce_tiles_m = (rows_per_rank + reduce_block_size_m - 1) // reduce_block_size_m
        reduce_tiles_n = (N + reduce_block_size_n - 1) // reduce_block_size_n
        total_reduce_tiles = reduce_tiles_m * reduce_tiles_n

        # Use persistent kernel with limited number of workgroups
        num_sms = launch["reduce_num_sms"]
        reduce_grid = (min(num_sms, total_reduce_tiles),)
        all_gather_pid_arrivals = workspace.barrier_signals
        all_gather_rank_arrivals = workspace.barrier_signals[1:]

        expected_completion_value = generation

        # Optionally split completion waiting into a tiny wait kernel for profiling.
        use_split_completion_wait = split_completion_wait
        wait_for_completion = True
        if use_split_completion_wait:
            iris_launch(
                _matmul_all_reduce_copy_engine_wait_completion_kernel,
                (world_size,),
                workspace.completion_signals,
                expected_completion_value,
                cur_rank=rank,
                world_size=world_size,
                algorithm="matmul_all_reduce_copy_engine_wait_completion",
                rank=rank,
                dtype=A.dtype,
                num_warps=1,
            )
            wait_for_completion = False

        device_context = shmem.get_device_context()
        iris_launch(
            _matmul_all_reduce_copy_engine_reduce_scatter_kernel,
            reduce_grid,
            C,
            workspace.a_inbox,
            workspace.completion_signals,
            all_gather_pid_arrivals,
            all_gather_rank_arrivals,
            expected_completion_value,
            generation,
            M,
            N,
            workspace.a_inbox.stride(0),
            workspace.a_inbox.stride(1),
            C.stride(0),
            C.stride(1),
            device_context,
            cur_rank=rank,
            world_size=world_size,
            REDUCE_BLOCK_SIZE_M=launch["reduce_block_size_m"],
            REDUCE_BLOCK_SIZE_N=launch["reduce_block_size_n"],
            GROUP_SIZE_M=launch["group_size_m"],
            NUM_SMS=num_sms,
            REDUCE_NUM_PROGRAMS=reduce_grid[0],
            WAIT_FOR_COMPLETION=wait_for_completion,
            algorithm="matmul_all_reduce_copy_engine_reduce_scatter",
            rank=rank,
            dtype=A.dtype,
            num_warps=4,
        )

    # Barrier unless async
    if not async_op:
        torch.cuda.synchronize()

    return workspace
