# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""
Dispatch (plan §6.1 step 2): every source writes its rows into the destinations' receive buffers.

Grid ``(world, P)``: programs ``(d, 0..P-1)`` copy the entries for destination ``d`` (a contiguous range
of the expert-sorted entries, ``plan.dst_start``), ``R`` rows per iteration, with ``iris.store``:
the row (int32 view of bf16/fp8), its scale (fp8 / w4: one fp32; a8w4: ``S_ROW`` int32 words = H/32 E8M0 bytes),
``recv_src`` and ``recv_weight``. P4 measured ~16
programs per destination to saturate a link. Each program then runs the CTA release fence and adds 1
to ``dispatch_cnt[rank]`` on ``d`` (release, system scope).

:func:`wait_dispatch` (destination, before GEMM1) waits until ``dispatch_cnt[src] == epoch * P`` for every
source: counters are never reset, so the value after call ``n`` is ``n * P``.
"""

import torch
import triton
import triton.language as tl

import iris

from .flags import cta_release_fence

SITE_DISPATCH = 2


@triton.jit
def copy_scales(xs_ptr, recv_scale, tok, row, m, rank, d, heap_bases, SCALE_MODE: tl.constexpr, S_ROW: tl.constexpr,
                S_BLOCK: tl.constexpr, LD_CM: tl.constexpr = "", ST_CM: tl.constexpr = ""):  # fmt: skip
    """Scales of rows ``tok`` -> ``recv_scale[row]`` on rank ``d``: none (0), one fp32 (1), ``S_ROW`` int32 words (2;
    ``S_BLOCK`` = next power of 2)."""
    if SCALE_MODE == 1:
        v = tl.load(xs_ptr + tok, mask=m, cache_modifier=LD_CM)
        iris.store(recv_scale + row, v, rank, d, heap_bases, mask=m, cache_modifier=ST_CM)
    elif SCALE_MODE == 2:
        sc = tl.arange(0, S_BLOCK)
        sm = m[:, None] & (sc < S_ROW)[None, :]
        v = tl.load(xs_ptr + tok[:, None] * S_ROW + sc[None, :], mask=sm, cache_modifier=LD_CM)
        dst = recv_scale + row[:, None] * S_ROW + sc[None, :]
        if (S_ROW % 4 == 0) and (S_BLOCK >= 4):  # 16-byte scale rows: dwordx4 remote stores
            iris.store(dst, v, rank, d, heap_bases, mask=sm, hint=(1, 4), cache_modifier=ST_CM)
        else:
            iris.store(dst, v, rank, d, heap_bases, mask=sm, cache_modifier=ST_CM)


def scale_mode(xs) -> tuple[int, int]:
    """(SCALE_MODE, S_ROW) of the source scales ``xs``: None, fp32 [T], or an int32 view [T, S_ROW] of E8M0 bytes."""
    if xs is None:
        return 0, 1
    if xs.dtype == torch.float32 and xs.dim() == 1:
        return 1, 1
    assert xs.dtype == torch.int32 and xs.dim() == 2, (xs.dtype, xs.shape)
    return 2, xs.shape[1]


@triton.jit
def _dispatch_kernel(
    xw_ptr,  # [T, W_ROW] int32 view of the (quantized) rows
    xs_ptr,  # [T] fp32 row scales (SCALE_MODE 1) or [T, S_ROW] int32 view of E8M0 bytes (SCALE_MODE 2)
    w_ptr,  # [T * K] fp32 routing weights
    perm_ptr,  # [T * K] int32, sorted entry -> token * K + k
    dst_row_ptr,  # [T * K] int32, sorted entry -> row on its destination
    dst_start_ptr,  # [WORLD + 1] int32
    recv_x,
    recv_scale,
    recv_src,
    recv_weight,
    dispatch_cnt,
    heap_bases,
    rank,
    W_ROW: tl.constexpr,
    K: tl.constexpr,
    P: tl.constexpr,
    R: tl.constexpr,
    BLOCK_W: tl.constexpr,
    SCALE_MODE: tl.constexpr,
    S_ROW: tl.constexpr,
    S_BLOCK: tl.constexpr,
):
    d = tl.program_id(0)
    p = tl.program_id(1)
    start = tl.load(dst_start_ptr + d)
    n = tl.load(dst_start_ptr + d + 1) - start
    for base in range(p * R, n, P * R):
        ri = base + tl.arange(0, R)
        m = ri < n
        e = start + ri
        pos = tl.load(perm_ptr + e, mask=m, other=0)
        row = tl.load(dst_row_ptr + e, mask=m, other=0).to(tl.int64)
        tok = (pos // K).to(tl.int64)
        for c0 in range(0, W_ROW, BLOCK_W):
            cols = c0 + tl.arange(0, BLOCK_W)
            mm = m[:, None] & (cols < W_ROW)[None, :]
            v = tl.load(xw_ptr + tok[:, None] * W_ROW + cols[None, :], mask=mm)
            iris.store(recv_x + row[:, None] * W_ROW + cols[None, :], v, rank, d, heap_bases, mask=mm)
        iris.store(recv_src + row, rank * 16777216 + pos, rank, d, heap_bases, mask=m)
        iris.store(recv_weight + row, tl.load(w_ptr + pos, mask=m), rank, d, heap_bases, mask=m)
        copy_scales(xs_ptr, recv_scale, tok, row, m, rank, d, heap_bases, SCALE_MODE, S_ROW, S_BLOCK)
    cta_release_fence()
    iris.atomic_add(dispatch_cnt + rank, 1, rank, d, heap_bases, sem="release", scope="sys")


def dispatch(sync, plan, xw, xs, weights, recv, programs: int = 16, rows: int = 4, block_w: int = 512):
    """Launch the dispatch copy. ``xw``: [T, W_ROW] int32 view of the rows; ``xs``: None, fp32 [T], or int32 view
    [T, S_ROW] of the E8M0 scales (a8w4; ``recv.scale`` then has the same row width); ``recv``: receive buffers."""
    W_ROW = xw.shape[1]
    K = weights.shape[1]
    mode, s_row = scale_mode(xs)
    _dispatch_kernel[(sync.world, programs)](
        xw,
        xs if xs is not None else weights,
        weights,
        plan.perm,
        plan.dst_row,
        plan.dst_start,
        recv.x,
        recv.scale,
        recv.src,
        recv.weight,
        sync.dispatch_cnt,
        sync.heap_bases,
        sync.rank,
        W_ROW=W_ROW,
        K=K,
        P=programs,
        R=rows,
        BLOCK_W=min(block_w, triton.next_power_of_2(W_ROW)),
        SCALE_MODE=mode,
        S_ROW=s_row,
        S_BLOCK=triton.next_power_of_2(s_row),
        num_warps=4,
    )


def wait_dispatch(sync, programs: int = 16):
    """Destination side: every source finished writing its rows for this call."""
    sync.wait_all(sync.dispatch_cnt, SITE_DISPATCH, mult=programs)
