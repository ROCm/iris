# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""
Prepare (plan §5.1): quant, local histogram, on-device count exchange, plan.

Per call, on every rank (no host sync, graph-capturable):

1. ``quant``: fp8 F1 rows (per-token scale, bit-identical to ``common.reference.quant_fp8_rowwise``; also the
   activations of ``w4``), or fp8 rows with one E8M0 scale per 32 columns (``a8w4``, :func:`quant_mxfp8`,
   bit-identical to ``common.reference.quant_mxfp8_act``); bf16 rows pass through.
2. Sort the ``(token, k)`` entries stably by global expert id (``-1`` last): entries of one destination
   and one expert become contiguous, in (token, k) order. Histogram ``cnt[E]`` = this rank's count row.
3. ``_count_exchange_kernel``: bump the epoch, write the count row into ``count_mat[rank]`` on every
   rank, CTA release fence, raise ``count_flag[rank]`` everywhere, wait for every source's flag.
4. Plan from the full ``count_mat [src, dst * E_loc + e]``, computed identically on every rank (so a
   source knows its row offsets in each destination without a plan-ready message):
   segment of expert ``e`` on ``d`` starts at ``seg_base[d, e]`` (multiple of ``BM``), source ``s``'s rows
   of that expert follow the rows of sources ``< s``. The destination side gets ``tile_expert`` and
   ``num_tiles`` (CONTRACT.md).

Why no PLAN_READY flag: a source writes payload rows for call ``n + 1`` only after its combine of call
``n``, which waited for every destination's GEMM2 scatter of call ``n``, which ran after that
destination's GEMM1 (the last reader of ``recv_x``) and its plan. The count matrix is reused the same way.
"""

import torch
import triton
import triton.language as tl

import iris

from .flags import cta_acquire_fence, cta_release_fence, spin_eq

SITE_COUNT = tl.constexpr(1)


@triton.jit
def round_e4m3_rne(q):
    """Round fp32 ``q`` (already clamped to the e4m3 range) to the nearest e4m3 value, ties to even.

    Triton's fp32 -> fp8 cast rounds through fp16 first, and that double rounding breaks ties differently
    from torch (183.99998 -> 184 -> 192 instead of 176). After this the cast is exact.
    Normal range: round the fp32 mantissa to 3 bits in integer arithmetic. Subnormals (|q| < 2^-6, step
    2^-9): add and subtract 1.5 * 2^14, which rounds to a multiple of 2^-9 with the FPU's RNE.
    """
    bits = q.to(tl.int32, bitcast=True)
    lsb = (bits >> 20) & 1
    normal = ((bits + 0x7FFFF + lsb) & -1048576).to(tl.float32, bitcast=True)
    sub = (tl.abs(q) + 24576.0) - 24576.0
    sub = (sub.to(tl.int32, bitcast=True) | (bits & -2147483648)).to(tl.float32, bitcast=True)  # keep -0
    return tl.where(tl.abs(q) < 0.015625, sub, normal)


@triton.jit
def _quant_fp8_kernel(x_ptr, q_ptr, s_ptr, H, FMAX: tl.constexpr, INV_FMAX: tl.constexpr, BLOCK_H: tl.constexpr):
    """Per-row fp8, bit-identical to ``common.reference.quant_fp8_rowwise`` on gfx950.

    torch divides a tensor by a Python scalar as a multiply by its fp32 reciprocal, so
    ``scale = max(amax, 1e-12) * fp32(1 / FMAX)``; ``x / scale`` is a true (correctly rounded) division.
    """
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    m = offs < H
    x = tl.load(x_ptr + row * H + offs, mask=m, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    scale = tl.maximum(amax, 1e-12) * INV_FMAX
    q = tl.math.div_rn(x, scale)
    q = round_e4m3_rne(tl.minimum(tl.maximum(q, -FMAX), FMAX))
    tl.store(q_ptr + row * H + offs, q.to(q_ptr.dtype.element_ty), mask=m)
    tl.store(s_ptr + row, scale)


def quant_fp8(x: torch.Tensor, q: torch.Tensor, scale: torch.Tensor):
    """Quantize ``x [T, H]`` bf16 into ``q`` (fp8 e4m3fn, same shape) and ``scale [T]`` fp32."""
    T, H = x.shape
    if q.dtype != torch.float8_e4m3fn:
        raise NotImplementedError("round_e4m3_rne assumes OCP e4m3fn (gfx950)")
    if T:
        fmax = float(torch.finfo(q.dtype).max)
        inv = float(torch.tensor(1.0 / fmax, dtype=torch.float32))
        _quant_fp8_kernel[(T,)](x, q, scale, H, FMAX=fmax, INV_FMAX=inv, BLOCK_H=triton.next_power_of_2(H), num_warps=8)


@triton.jit
def _quant_mxfp8_kernel(x_ptr, q_ptr, s_ptr, H: tl.constexpr, NG_P2: tl.constexpr, FMAX: tl.constexpr,
                        INV_FMAX: tl.constexpr):  # fmt: skip
    """One row: fp8 + E8M0 per 32 columns, FlyDSL's prepare quant (``common.reference.quant_mxfp8_act``):
    ``e = ceil_pow2(max(amax, 1e-10) * fp32(1/448))``, ``q = fp8_rne(x * 2**(127 - e))``."""
    NG: tl.constexpr = H // 32
    row = tl.program_id(0).to(tl.int64)
    g = tl.arange(0, NG_P2)
    gm = g < NG
    offs = g[:, None] * 32 + tl.arange(0, 32)[None, :]
    x = tl.load(x_ptr + row * H + offs, mask=gm[:, None], other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-10)
    bits = (amax * INV_FMAX).to(tl.int32, bitcast=True)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    e = tl.minimum(e, 254)
    qs = ((254 - e) << 23).to(tl.float32, bitcast=True)
    q = round_e4m3_rne(tl.minimum(tl.maximum(x * qs[:, None], -FMAX), FMAX))
    tl.store(q_ptr + row * H + offs, q.to(q_ptr.dtype.element_ty), mask=gm[:, None])
    tl.store(s_ptr + row * NG + g, e.to(tl.uint8), mask=gm)


def quant_mxfp8(x: torch.Tensor, q: torch.Tensor, scale: torch.Tensor):
    """``x [T, H]`` bf16 -> ``q`` fp8 e4m3fn ``[T, H]`` and ``scale`` uint8 E8M0 ``[T, H // 32]`` (a8w4)."""
    T, H = x.shape
    if q.dtype != torch.float8_e4m3fn:
        raise NotImplementedError("round_e4m3_rne assumes OCP e4m3fn (gfx950)")
    assert H % 32 == 0 and scale.dtype == torch.uint8 and scale.shape == (T, H // 32) and scale.is_contiguous()
    if T:
        fmax = float(torch.finfo(q.dtype).max)
        inv = float(torch.tensor(1.0 / fmax, dtype=torch.float32))
        ng = triton.next_power_of_2(H // 32)
        _quant_mxfp8_kernel[(T,)](x, q, scale, H=H, NG_P2=ng, FMAX=fmax, INV_FMAX=inv, num_warps=8)


@triton.jit
def _count_exchange_kernel(
    cnt_ptr,  # [E] int32, this rank's count row
    count_mat,  # [WORLD, E] int32, symmetric
    count_flag,  # [WORLD] int32, symmetric
    epoch_ptr,
    diag_ptr,
    heap_bases,
    rank,
    WORLD: tl.constexpr,
    E: tl.constexpr,
    BLOCK_E: tl.constexpr,
    TIMEOUT: tl.constexpr,
):
    ep = tl.load(epoch_ptr) + 1
    tl.store(epoch_ptr, ep)
    offs = tl.arange(0, BLOCK_E)
    m = offs < E
    c = tl.load(cnt_ptr + offs, mask=m)
    for r in tl.static_range(WORLD):
        iris.store(count_mat + rank * E + offs, c, rank, r, heap_bases, mask=m)
    cta_release_fence()
    for r in tl.static_range(WORLD):
        iris.atomic_xchg(count_flag + rank, ep, rank, r, heap_bases, sem="release", scope="sys")
    for src in tl.static_range(WORLD):
        spin_eq(count_flag + src, ep, diag_ptr, SITE_COUNT, src, ep, TIMEOUT)
    cta_acquire_fence()


class Plan:
    """Per-call routing tables. Source side: ``perm``, ``dst_row``, ``dst_start``. Destination side: CONTRACT.md."""

    def __init__(self, world, shape, max_tokens, max_tiles, bm, device, ctx):
        E, K = shape.experts, shape.topk
        self.cnt = torch.zeros(E, dtype=torch.int32, device=device)
        self.count_mat = ctx.zeros((world, E), dtype=torch.int32)  # symmetric
        self.perm = torch.zeros(max_tokens * K, dtype=torch.int32, device=device)
        self.dst_row = torch.zeros(max_tokens * K, dtype=torch.int32, device=device)
        self.dst_start = torch.zeros(world + 1, dtype=torch.int32, device=device)
        self.tile_expert = torch.full((max_tiles,), -1, dtype=torch.int32, device=device)
        self.num_tiles = torch.zeros(1, dtype=torch.int32, device=device)
        # valid (non-pad) rows of each m-tile on this rank; filled by prepare(..., tile_rows=True) (fused stage1)
        self.tile_rows = torch.zeros(max_tiles, dtype=torch.int32, device=device)


def prepare(sync, plan: Plan, shape, ids: torch.Tensor, bm: int, interleave: bool = True, tile_rows: bool = False):
    """Steps 2-4 above (quant is separate: :func:`quant_fp8`). ``ids``: [T, K] int32 global expert ids.

    ``tile_rows``: also fill ``plan.tile_rows`` (valid rows per m-tile on this rank, 0 past the last tile): the
    value every m-tile's ``TILE_READY`` counter reaches in the fused stage1 (pad rows are never sent).

    ``interleave``: inside an expert segment, rows go round-robin over sources (round i holds the i-th row of every
    source that has one, in source order) instead of source-major. Then every GEMM2 tile sends rows to all sources
    at once instead of one source (one link) at a time.
    """
    world, rank = sync.world, sync.rank
    E, L = shape.experts, shape.local_experts(world)
    device = ids.device
    n = ids.numel()

    # 2. stable sort by expert and histogram (no host sync: scatter_add, not bincount)
    flat = ids.reshape(-1).long()
    key = torch.where(flat >= 0, flat, E)
    skey, perm = torch.sort(key, stable=True)
    cnt = torch.zeros(E + 1, dtype=torch.int64, device=device).scatter_add_(0, key, torch.ones_like(key))
    plan.cnt.copy_(cnt[:E])

    # 3. count exchange (bumps the epoch)
    _count_exchange_kernel[(1,)](
        plan.cnt,
        plan.count_mat,
        sync.count_flag,
        sync.epoch,
        sync.diag,
        sync.heap_bases,
        rank,
        WORLD=world,
        E=E,
        BLOCK_E=triton.next_power_of_2(E),
        TIMEOUT=sync.timeout,
        num_warps=4,
    )

    # 4. plan from the full count matrix
    C = plan.count_mat.view(world, world, L).long()  # [src, dst, e]
    rows = C.sum(0)  # [dst, e]
    padded = (rows + bm - 1) // bm * bm
    seg_base = padded.cumsum(1) - padded
    my_base = (seg_base + (C.cumsum(0) - C)[rank]).reshape(-1)  # [E]: my first row in (dst, e)
    bstart = cnt.cumsum(0) - cnt  # first sorted entry of each expert
    i = torch.arange(n, device=device)
    g = skey.clamp(max=E - 1)
    plan.perm[:n].copy_(perm)
    i_local = i - bstart[skey]  # index of the entry within (this rank, expert)
    if interleave:
        Cg = C.permute(1, 2, 0).reshape(E, world)[g]  # [n, world]: every source's count for the entry's (dst, e)
        before = torch.arange(world, device=device) < rank
        il = i_local[:, None]
        pos = torch.minimum(Cg, il).sum(1) + ((Cg > il) & before).sum(1)
        plan.dst_row[:n].copy_(seg_base.reshape(-1)[g] + pos)
    else:
        plan.dst_row[:n].copy_(my_base[g] + i_local)
    dst_cnt = cnt[:E].view(world, L).sum(1)
    plan.dst_start[1:].copy_(dst_cnt.cumsum(0))

    tiles_end = (padded[rank] // bm).cumsum(0)
    t = torch.arange(plan.tile_expert.numel(), device=device)
    te = torch.searchsorted(tiles_end, t, right=True)
    plan.tile_expert.copy_(torch.where(te < L, te, -1))
    plan.num_tiles.copy_(tiles_end[-1:])
    if tile_rows:
        tec = te.clamp(max=L - 1)
        first_tile = (tiles_end - padded[rank] // bm)[tec]
        left = rows[rank][tec] - (t - first_tile) * bm
        plan.tile_rows.copy_(torch.where(te < L, left.clamp(0, bm), 0))
