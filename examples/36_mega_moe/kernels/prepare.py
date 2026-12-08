# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""
Prepare (plan §5.1): quant, local histogram, on-device count exchange, plan.

Per call, on every rank (no host sync, graph-capturable):

1. ``quant``: fp8 F1 rows (per-token scale, bit-identical to ``common.reference.quant_fp8_rowwise``; also the
   activations of ``w4``), or fp8 rows with one E8M0 scale per 32 columns (``a8w4``, :func:`quant_mxfp8`,
   bit-identical to ``common.reference.quant_mxfp8_act``); bf16 rows pass through.
2. The ``(token, k)`` entries in stable order of global expert id (``-1`` last), ``perm``: entries of one
   destination and one expert become contiguous, in (token, k) order. Histogram ``cnt[E]`` = this rank's count
   row. ``_hist_kernel``: a histogram per block of ``Plan.BLK`` entries (and per program).
3. ``_exchange_scan_kernel``: bump the epoch, write the count row into ``count_mat[rank]`` on every rank, CTA
   release fence, raise ``count_flag[rank]`` everywhere, wait for every source's flag. Its other programs scan
   the block histograms (``blockoff``) meanwhile.
4. ``_plan_kernel``: plan from the full ``count_mat [src, dst * E_loc + e]``, computed identically on every rank
   (so a source knows its row offsets in each destination without a plan-ready message): segment of expert ``e``
   on ``d`` starts at ``seg_base[d, e]`` (multiple of ``BM``), source ``s``'s rows of that expert follow the rows
   of sources ``< s`` (or interleave with them, :func:`prepare`). The destination side gets ``tile_expert``,
   ``num_tiles`` and ``tile_rows`` (CONTRACT.md). A stable counting sort: an entry's sorted position is
   ``bstart[e] + blockoff[block, e] + (earlier entries of e in its block)``.

:func:`prepare_torch` is the torch reference of steps 2-4 (bit-identical outputs, ~30 launches).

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

    Written because a Triton fp32 -> fp8 cast was seen to round through fp16 (183.99998 -> 192 instead of 176).
    Re-checked 2026-12-08 on gfx950 with this Triton: a plain ``x.to(tl.float8e4nv)`` matches torch bit for bit
    on 33.5M values incl. every e4m3 midpoint +-3 ulp (183.99998 -> 176), so this is now belt and braces; the
    a8w4 GEMM1 epilogue relies on the plain cast. After this the cast is exact either way.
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
def _exchange_send(c, m, offs, count_mat, count_flag, epoch_ptr, heap_bases, rank, WORLD: tl.constexpr,
                   E: tl.constexpr):  # fmt: skip
    """Step 3, first half: bump the epoch, write this rank's count row ``c`` (lanes ``offs``, mask ``m``) into
    ``count_mat[rank]`` on every rank, CTA release fence, raise ``count_flag[rank]`` everywhere. Returns the epoch."""
    ep = tl.load(epoch_ptr) + 1
    tl.store(epoch_ptr, ep)
    for r in tl.static_range(WORLD):
        iris.store(count_mat + rank * E + offs, c, rank, r, heap_bases, mask=m)
    cta_release_fence()
    for r in tl.static_range(WORLD):
        iris.atomic_xchg(count_flag + rank, ep, rank, r, heap_bases, sem="release", scope="sys")
    return ep


@triton.jit
def _exchange_wait(ep, count_flag, diag_ptr, WORLD: tl.constexpr, TIMEOUT: tl.constexpr):
    """Step 3, second half: wait for every source's flag, then acquire."""
    for src in tl.static_range(WORLD):
        spin_eq(count_flag + src, ep, diag_ptr, SITE_COUNT, src, ep, TIMEOUT)
    cta_acquire_fence()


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
    offs = tl.arange(0, BLOCK_E)
    m = offs < E
    c = tl.load(cnt_ptr + offs, mask=m)
    ep = _exchange_send(c, m, offs, count_mat, count_flag, epoch_ptr, heap_bases, rank, WORLD, E)
    _exchange_wait(ep, count_flag, diag_ptr, WORLD, TIMEOUT)


@triton.jit
def _hist_kernel(ids_ptr, n, hist_ptr, ptot_ptr, E: tl.constexpr, E1: tl.constexpr, BLK: tl.constexpr,
                 SUB: tl.constexpr):  # fmt: skip
    """Blocks ``SUB * pid ..`` of ``BLK`` entries: ``hist[b] = histogram`` (bin ``E``: id ``-1``), and their sum
    ``ptot[pid]``. Plain stores, no atomics: a device-scope atomic total read with a plain load by the next kernel
    was occasionally stale under back-to-back graph replays (EP8)."""
    bins = tl.arange(0, E1)
    tot = tl.zeros((E1,), dtype=tl.int32)
    for k in tl.static_range(SUB):
        b = tl.program_id(0) * SUB + k
        offs = b * BLK + tl.arange(0, BLK)
        m = offs < n
        v = tl.load(ids_ptr + offs, mask=m, other=-1)
        h = tl.histogram(tl.where(v >= 0, v, E), E1, mask=m)
        tl.store(hist_ptr + b * E1 + bins, h, mask=b * BLK < n)
        tot += h
    tl.store(ptot_ptr + tl.program_id(0) * E1 + bins, tot)


@triton.jit
def _exchange_scan_kernel(
    ptot_ptr,  # [np, E1] int32: histograms of the hist kernel's programs
    cnt_ptr,  # [E] int32 out: this rank's count row
    hist_ptr,  # [nb, E1] per-block histograms
    blockoff_ptr,  # [nb, E1] out: entries of each expert in the blocks before b
    nb,
    n_prog,
    count_mat,
    count_flag,
    epoch_ptr,
    diag_ptr,
    heap_bases,
    rank,
    WORLD: tl.constexpr,
    E: tl.constexpr,
    E1: tl.constexpr,
    HB: tl.constexpr,
    CB: tl.constexpr,
    TIMEOUT: tl.constexpr,
):
    """Program 0: count exchange. Programs ``1 + c``: exclusive scan over blocks of the histogram columns
    ``c * CB ..`` (independent of the exchange; done by the time the plan kernel starts)."""
    pid = tl.program_id(0)
    if pid == 0:
        bins = tl.arange(0, E1)
        me = bins < E
        c = tl.zeros((E1,), dtype=tl.int32)
        for p0 in range(0, n_prog, HB):
            rows = p0 + tl.arange(0, HB)
            c += tl.sum(
                tl.load(ptot_ptr + rows[:, None] * E1 + bins[None, :], mask=(rows < n_prog)[:, None], other=0), 0
            )
        tl.store(cnt_ptr + bins, c, mask=me)
        ep = _exchange_send(c, me, bins, count_mat, count_flag, epoch_ptr, heap_bases, rank, WORLD, E)
        _exchange_wait(ep, count_flag, diag_ptr, WORLD, TIMEOUT)
    else:
        cols = (pid - 1) * CB + tl.arange(0, CB)
        carry = tl.zeros((CB,), dtype=tl.int32)
        for b0 in range(0, nb, HB):
            rows = b0 + tl.arange(0, HB)
            m = (rows < nb)[:, None]
            off = rows[:, None] * E1 + cols[None, :]
            h = tl.load(hist_ptr + off, mask=m, other=0)
            tl.store(blockoff_ptr + off, tl.cumsum(h, 0) - h + carry[None, :], mask=m)
            carry += tl.sum(h, 0)


@triton.jit
def _excl_cumsum(x):
    return tl.cumsum(x, 0) - x


@triton.jit
def _plan_block(ids_ptr, n, pid, blockoff_ptr, count_mat, perm_ptr, dst_row_ptr, rank, WORLD: tl.constexpr,
                W_P2: tl.constexpr, E: tl.constexpr, E1: tl.constexpr, L: tl.constexpr, BLK: tl.constexpr,
                BM: tl.constexpr, INTERLEAVE: tl.constexpr):  # fmt: skip
    """``perm`` and ``dst_row`` of the entries of block ``pid``.

    Entry ``i`` of the block with expert ``e`` (bin ``E`` for id ``-1``) is the ``r``-th of its expert in the block
    (``r`` = earlier entries of the block with the same expert), so its index within (this rank, ``e``) is
    ``i_local = blockoff[pid, e] + r`` and its position in ``torch.sort(stable=True)`` is ``bstart[e] + i_local``.
    """
    # per-expert vectors over the flat expert id. count_mat is written by peers over the fabric: read it from memory
    # (.cv: sc0 sc1), never from an L2 line another program's XCD may hold from an earlier call
    e1 = tl.arange(0, E1)
    s = tl.arange(0, W_P2)
    cm = (s[:, None] < WORLD) & (e1[None, :] < E)
    C = tl.load(count_mat + s[:, None] * E + e1[None, :], mask=cm, other=0, cache_modifier=".cv")
    padded = (tl.sum(C, 0) + BM - 1) // BM * BM  # [dst * L + l]
    excl = _excl_cumsum(padded)
    seg_base = excl - tl.gather(excl, (e1 // L) * L, 0)  # start of the segment of (dst, l) on dst
    cnt = tl.sum(tl.where(s[:, None] == rank, C, 0), 0)
    bstart = _excl_cumsum(tl.where(e1 == E, n - tl.sum(cnt, 0), cnt))
    blockoff = tl.load(blockoff_ptr + pid * E1 + e1)

    i = tl.arange(0, BLK)
    offs = pid * BLK + i
    valid = offs < n
    v = tl.load(ids_ptr + offs, mask=valid, other=-1)
    key = tl.where(v >= 0, v, E)
    r = tl.sum(((key[:, None] == key[None, :]) & (i[None, :] < i[:, None])).to(tl.int32), 1)
    il = tl.gather(blockoff, key, 0) + r
    pos = tl.gather(bstart, key, 0) + il
    tl.store(perm_ptr + pos, offs, mask=valid)
    g = tl.minimum(key, E - 1)
    if INTERLEAVE:
        cm_g = (s < WORLD)[None, :] & valid[:, None]  # [entry, src]: count of (src, g)
        cg = tl.load(count_mat + s[None, :] * E + g[:, None], mask=cm_g, other=0, cache_modifier=".cv")
        before = (s < rank)[None, :]
        dst = tl.sum(tl.minimum(cg, il[:, None]), 1) + tl.sum(((cg > il[:, None]) & before).to(tl.int32), 1)
        dst += tl.gather(seg_base, g, 0)
    else:
        my_base = seg_base + tl.sum(tl.where((s < rank)[:, None], C, 0), 0)
        dst = tl.gather(my_base, g, 0) + il
    tl.store(dst_row_ptr + pos, dst, mask=valid)


@triton.jit
def _plan_dst(count_mat, dst_start_ptr, tile_expert_ptr, num_tiles_ptr, tile_rows_ptr, rank, max_tiles, q,
              WORLD: tl.constexpr, W_P2: tl.constexpr, E: tl.constexpr, L: tl.constexpr, L_P2: tl.constexpr,
              TB: tl.constexpr, BM: tl.constexpr, TILE_ROWS: tl.constexpr):  # fmt: skip
    """m-tiles ``q * TB ..`` of this rank's ``tile_expert`` (and ``tile_rows``); program ``q == 0`` also writes
    ``num_tiles`` and ``dst_start`` (source side)."""
    l = tl.arange(0, L_P2)
    s = tl.arange(0, W_P2)
    m = (s < WORLD)[:, None] & (l < L)[None, :]
    rows = tl.sum(tl.load(count_mat + s[:, None] * E + rank * L + l[None, :], mask=m, other=0, cache_modifier=".cv"), 0)
    tiles = (rows + BM - 1) // BM
    tiles_end = tl.cumsum(tiles, 0)
    if q == 0:
        tl.store(num_tiles_ptr, tl.sum(tiles, 0))
        mine = tl.load(count_mat + rank * E + s[:, None] * L + l[None, :], mask=m, other=0, cache_modifier=".cv")
        tl.store(dst_start_ptr + s + 1, tl.cumsum(tl.sum(mine, 1), 0), mask=s < WORLD)
        tl.store(dst_start_ptr, 0)
    t = q * TB + tl.arange(0, TB)
    tm = t < max_tiles
    te = tl.sum(((tiles_end[None, :] <= t[:, None]) & (l < L)[None, :]).to(tl.int32), 1)  # searchsorted(right=True)
    tl.store(tile_expert_ptr + t, tl.where(te < L, te, -1), mask=tm)
    if TILE_ROWS:
        sel = l[None, :] == tl.minimum(te, L - 1)[:, None]
        ft = tl.sum(tl.where(sel, (tiles_end - tiles)[None, :], 0), 1)
        rr = tl.sum(tl.where(sel, rows[None, :], 0), 1)
        left = tl.minimum(tl.maximum(rr - (t - ft) * BM, 0), BM)
        tl.store(tile_rows_ptr + t, tl.where(te < L, left, 0), mask=tm)


@triton.jit
def _plan_kernel(
    ids_ptr,
    n,
    blockoff_ptr,
    count_mat,  # [WORLD, E] int32, filled by the exchange
    perm_ptr,
    dst_row_ptr,
    dst_start_ptr,
    tile_expert_ptr,
    num_tiles_ptr,
    tile_rows_ptr,
    rank,
    max_tiles,
    WORLD: tl.constexpr,
    W_P2: tl.constexpr,
    E: tl.constexpr,
    E1: tl.constexpr,
    L: tl.constexpr,
    L_P2: tl.constexpr,
    BLK: tl.constexpr,
    TB: tl.constexpr,
    BM: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    TILE_ROWS: tl.constexpr,
):
    """Step 4. Programs ``b < nb = cdiv(n, BLK)``: block ``b`` of the entries; programs ``nb + q``: m-tiles
    ``q * TB ..`` of the destination tables."""
    pid = tl.program_id(0)
    nb = tl.cdiv(n, BLK)
    if pid < nb:
        _plan_block(ids_ptr, n, pid, blockoff_ptr, count_mat, perm_ptr, dst_row_ptr, rank, WORLD, W_P2, E, E1, L,
                    BLK, BM, INTERLEAVE)  # fmt: skip
    else:
        _plan_dst(count_mat, dst_start_ptr, tile_expert_ptr, num_tiles_ptr, tile_rows_ptr, rank, max_tiles, pid - nb,
                  WORLD, W_P2, E, L, L_P2, TB, BM, TILE_ROWS)  # fmt: skip


class Plan:
    """Per-call routing tables. Source side: ``perm``, ``dst_row``, ``dst_start``. Destination side: CONTRACT.md."""

    BLK = 128  # entries per block (one program of the plan kernel)
    SUB = 4  # blocks per program of the histogram kernel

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
        # scratch of prepare(): per-block histograms (bin E: id -1), their exclusive scan over blocks, and the
        # histograms of the histogram kernel's programs (``SUB`` blocks each)
        self.e1 = max(64, triton.next_power_of_2(E + 1))  # tl.histogram: bins % 64 == 0 on AMD
        nb = max(1, triton.cdiv(max_tokens * K, self.BLK))
        self.hist = torch.zeros((nb, self.e1), dtype=torch.int32, device=device)
        self.blockoff = torch.zeros((nb, self.e1), dtype=torch.int32, device=device)
        self.ptot = torch.zeros((triton.cdiv(nb, self.SUB), self.e1), dtype=torch.int32, device=device)


def prepare(sync, plan: Plan, shape, ids: torch.Tensor, bm: int, interleave: bool = True, tile_rows: bool = False):
    """Steps 2-4 above in three launches (quant is separate: :func:`quant_fp8`). ``ids``: [T, K] int32 global ids.

    ``_hist_kernel`` (one program per ``Plan.SUB`` blocks of ``Plan.BLK`` entries): block histograms.
    ``_exchange_scan_kernel``: count exchange (one CTA), and the scan of the block histograms (column slices).
    ``_plan_kernel`` (one program per block, plus one per ``TB`` m-tiles): ``perm`` and ``dst_row`` of the block's
    entries, and the destination tables. Bit-identical to :func:`prepare_torch`; no host sync. As before, a rank
    must not start the next call's exchange before every peer has seen this call's count flag (flags compare by
    equality); in the layer the combine orders this.

    ``tile_rows``: also fill ``plan.tile_rows`` (valid rows per m-tile on this rank, 0 past the last tile): the
    value every m-tile's ``TILE_READY`` counter reaches in the fused stage1 (pad rows are never sent).

    ``interleave``: inside an expert segment, rows go round-robin over sources (round i holds the i-th row of every
    source that has one, in source order) instead of source-major. Then every GEMM2 tile sends rows to all sources
    at once instead of one source (one link) at a time.
    """
    world, rank = sync.world, sync.rank
    E, L = shape.experts, shape.local_experts(world)
    n = ids.numel()
    assert ids.dtype == torch.int32 and ids.is_contiguous() and n <= plan.perm.numel()
    BLK, nb = Plan.BLK, triton.cdiv(n, Plan.BLK)
    n_prog = triton.cdiv(nb, Plan.SUB)
    if nb:
        _hist_kernel[(n_prog,)](ids, n, plan.hist, plan.ptot, E=E, E1=plan.e1, BLK=BLK, SUB=Plan.SUB, num_warps=4)
    CB = 64
    _exchange_scan_kernel[(1 + plan.e1 // CB,)](
        plan.ptot,
        plan.cnt,
        plan.hist,
        plan.blockoff,
        nb,
        n_prog,
        plan.count_mat,
        sync.count_flag,
        sync.epoch,
        sync.diag,
        sync.heap_bases,
        rank,
        WORLD=world,
        E=E,
        E1=plan.e1,
        HB=64,
        CB=CB,
        TIMEOUT=sync.timeout,
        num_warps=4,
    )
    TB = 128
    _plan_kernel[(nb + triton.cdiv(plan.tile_expert.numel(), TB),)](
        ids,
        n,
        plan.blockoff,
        plan.count_mat,
        plan.perm,
        plan.dst_row,
        plan.dst_start,
        plan.tile_expert,
        plan.num_tiles,
        plan.tile_rows,
        rank,
        plan.tile_expert.numel(),
        WORLD=world,
        W_P2=triton.next_power_of_2(world),
        E=E,
        E1=plan.e1,
        L=L,
        L_P2=triton.next_power_of_2(L),
        BLK=BLK,
        TB=TB,
        BM=bm,
        INTERLEAVE=interleave,
        TILE_ROWS=tile_rows,
        num_warps=4,
    )


def prepare_torch(
    sync, plan: Plan, shape, ids: torch.Tensor, bm: int, interleave: bool = True, tile_rows: bool = False
):
    """Reference for :func:`prepare` (torch ops + :func:`_count_exchange_kernel`; same outputs, ~30 launches)."""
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
