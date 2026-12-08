# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""
Fused stage1 (plan §6.2, Variant A2): dispatch ‖ grouped GEMM1 in one persistent kernel.

Roles by arrival ticket (``tl.atomic_add`` on a local counter), not ``program_id``: the first ``P`` tickets
are producers, the rest consumers. Producers join the GEMM1 queue when their copies are done. (``ROLE`` 1 / 2 pick
producers by pid, spread over or packed onto XCDs; slower, see README "Stage1 tuning": the copies slow the GEMM
programs of their own XCD, and the ticket order happens to cluster the producers on ~4 XCDs.)

Producers (this rank as a source). The entries of destination ``d`` (``plan.dst_start[d] ..``, expert-sorted,
so their ``dst_row`` increases) are cut into chunks of ``CHUNK`` entries. Unit ``u`` is chunk ``u // WORLD`` of
destination ``(u + u // P + rank) % WORLD``; producer ``p`` takes units ``p, p + P, ...`` (static: a claim atomic
in this loop deadlocks, see :func:`_uniform`). With ``HEAD > 0`` the first round (``u < P``) copies ``HEAD``
entries per unit instead (the m-tiles all consumers claim first are published sooner) and the later units start
after those ``P / WORLD * HEAD`` entries. Copies load with ``LD_CM`` / store with ``ST_CM`` (default ``.cg`` /
``.cs``: non-temporal) and store 16-byte vectors. Chunk-major order sends every destination's first rows (its first
m-tiles) first, and each producer rotates over destinations. Per chunk: copy rows, scale, ``recv_src``,
``recv_weight`` (same data as ``kernels/dispatch.py``), then one release fence (``flags.cta_release_fence_1w``),
then one release
``iris.atomic_add`` per m-tile the chunk touched: ``TILE_READY[par][t] += rows of the chunk in t`` on ``d`` (vector
atomic, one lane per distinct tile). One fence per chunk amortises its ~2 us (probes/RESULTS.md, P2).

Consumers (this rank as a destination). Work id ``w`` -> (m-tile, n-tile) as in ``gemm1._work_to_tile``
(``GROUP_M`` m-tiles at a time, so the claim order is m-tile-major). Claimed from one counter per XCD (ids
``it * grid + xcd * grid / NUM_XCDS + j``, like ``gemm1._xcd_remap``: the ids in flight on one XCD are contiguous
and share A/B tiles in its L2) or from one global counter (``CLAIM_XCD=False``). Before the first unit of an
m-tile, a bounded spin until ``TILE_READY[par][t] == plan.tile_rows[t]`` (valid rows, pads excluded, so pad
rows/tiles never wait for anything), then ``flags.cta_acquire_fence_1w``, then ``gemm1.gemm1_tile``. The global
counter is the default: per-XCD counters have no stealing between XCDs and left a 1.5 ms tail at EP8.

Per-call reset, no host sync. ``par = epoch & 1`` (the epoch is bumped once per call by the count exchange).
``TILE_READY [2, MAX_TILES]`` (symmetric) is double-buffered by parity; the work counters are local and zeroed
by a (graph-captured) memset before the launch. During call ``ep`` this rank zeroes ``TILE_READY[(ep + 1) & 1]``
at kernel start. Safe because:

* every add into that buffer from call ``ep - 1`` has landed: this rank's consumers of call ``ep - 1`` saw every
  valid tile reach its full count (every valid tile is waited on; nothing adds to invalid tiles), and this
  kernel starts after that kernel ended (stream order);
* no peer adds into it before call ``ep + 1``'s stage1, which on the peer runs after its count exchange of
  ``ep + 1``, which waits for this rank's ``count_flag == ep + 1``, raised by this rank's prepare of ``ep + 1``,
  after this kernel ended (stream order; a kernel boundary writes back L2, and peers' adds are system-scope
  atomics on memory).

Deadlock freedom: producers never wait, so with every program resident (``grid <= capacity``, asserted from the
compiled kernel's occupancy and LDS, probes/RESULTS.md P3) every consumer's wait ends. A peer's producers run
after its count exchange, which needs nothing from this rank's stage1. Every spin is bounded (``flags.spin_eq``).

fp8 / w4: GEMM1 writes bf16 h + partial amaxes; ``gemm1.quant_h`` runs after the kernel (two-pass requant, gemm1.py).
a8w4: the producers copy the E8M0 scale bytes of each row with it; GEMM1 requantizes h per 1x32 in its epilogue.
"""

import os
import re
from dataclasses import replace

import torch
import triton
import triton.language as tl

import iris
from iris.device.utils import read_realtime

from .flags import cta_acquire_fence, cta_acquire_fence_1w, cta_release_fence, cta_release_fence_1w, spin_eq
from .dispatch import copy_scales, scale_mode
from .gemm1 import BM, GU_GROUP, QM_A8W4, QM_BF16, QM_FP8, QM_W4, _work_to_tile, gemm1_tile, num_cus, num_xcds, quant_h

SITE_TILE_READY = tl.constexpr(4)
STAMP_WORDS = 8  # per program: ticket, is_producer, t_start, t_copy_done, t_end, chunks, work units, wait ticks
STAMP_UNITS = 64  # then (start, end) of the first STAMP_UNITS GEMM units (start after the tile wait)
_STAMP_WORDS, _STAMP_UNITS = tl.constexpr(STAMP_WORDS), tl.constexpr(STAMP_UNITS)
# Timing-only experiments (wrong results; for attributing the fused kernel's time): bit 1 no copies, 2 no GEMM,
# 4 no tile wait + acquire, 8 no producer release fence, 16 no consumer acquire fence. A1_STAGE1_TIMING_ONLY=<bits>.
TIMING_ONLY = int(os.environ.get("A1_STAGE1_TIMING_ONLY", "0"))
# Cache modifiers of the producer copies, "<load>,<store>" (tl.load / tl.store syntax; gfx950: load ".cg" and store
# ".cs" set the non-temporal bit). A1_STAGE1_COPY_CM overrides Stage1Fused(copy_cm=...).
COPY_CM_ENV = os.environ.get("A1_STAGE1_COPY_CM")
COPY_ELEMS = 16384  # int32 per producer load/store block (64 KiB)
CTR_WORDS = 16  # [0] ticket, [2] global work, [8 + x] work of XCD x


@triton.jit
def _uniform(x):
    """``x`` (equal in every lane) moved to an SGPR with ``v_readfirstlane``, so branches on it are scalar.

    A scalar ``tl.atomic_add`` runs on one lane and comes back through an LDS broadcast in a VGPR, which LLVM
    treats as divergent. This alone does not make a claim loop safe: a ``while`` loop that claimed producer
    chunks with an atomic at its end was compiled into an irreducible, exec-masked loop (``%irr.guard``) in which
    lane 0 (doing the atomic) and the other lanes ran the body's ``s_barrier`` s on different paths, and the CTA
    hung, with or without this. Producers therefore use a static schedule; the consumer claim loop compiles to a
    structured loop (check the ISA for ``irr.guard`` after changing it).
    """
    return tl.inline_asm_elementwise("v_readfirstlane_b32 $0, $1", "=s,v", [x], dtype=tl.int32, is_pure=True, pack=1)


@triton.jit
def _atomic_ticket(ptr):
    return _uniform(tl.atomic_add(ptr, 1, sem="relaxed", scope="gpu"))


@triton.jit
def _xcc_id():
    return tl.inline_asm_elementwise(
        "s_getreg_b32 $0, hwreg(HW_REG_XCC_ID, 0, 16)", "=s", [], dtype=tl.int32, is_pure=True, pack=1
    )


@triton.jit
def _claim(ctr_ptr, pid, grid, w_split, phase, CLAIM: tl.constexpr, NUM_XCDS: tl.constexpr):
    """Next work id (and claim phase) of program ``pid``.

    ``CLAIM`` 0: one global counter. 1: one counter per XCD, ids ``it * grid + xcd * grid / NUM_XCDS + j`` (the ids
    in flight on one XCD are contiguous, as in ``gemm1._xcd_remap``), no stealing. 2: per-XCD counters for the ids
    below ``w_split`` (a multiple of ``grid``), then the global counter for the rest (the tail is shared, so a fast XCD
    takes over the remaining work)."""
    if CLAIM == 0:
        w = _atomic_ticket(ctr_ptr + 2)
    else:
        x = _xcc_id() % NUM_XCDS  # the XCD this program runs on (hardware register, not pid % NUM_XCDS)
        per = grid // NUM_XCDS
        if phase == 0:
            j = _atomic_ticket(ctr_ptr + 8 + x)
            w = (j // per) * grid + x * per + j % per
            if CLAIM == 2:
                if w >= w_split:
                    phase = 1
                    w = w_split + _atomic_ticket(ctr_ptr + 2)
        else:
            w = w_split + _atomic_ticket(ctr_ptr + 2)
    return w, phase


@triton.jit
def _copy_chunk(
    xw_ptr,
    xs_ptr,
    w_ptr,
    perm_ptr,
    dst_row_ptr,
    recv_x,
    recv_scale,
    recv_src,
    recv_weight,
    tile_ready,
    heap_bases,
    rank,
    d,
    first,
    n,
    W_ROW: tl.constexpr,
    K: tl.constexpr,
    CHUNK: tl.constexpr,
    R: tl.constexpr,
    BLOCK_W: tl.constexpr,
    SCALE_MODE: tl.constexpr,
    S_ROW: tl.constexpr,
    S_BLOCK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    DBG: tl.constexpr,
    FENCE_1W: tl.constexpr,
    NUM_THREADS: tl.constexpr,
    LD_CM: tl.constexpr = "",
    ST_CM: tl.constexpr = "",
):
    """Copy entries ``first .. first + CHUNK`` (< n) of destination ``d``, fence, publish per-tile row counts."""
    for r0 in range(0, CHUNK, R):
        ri = r0 + tl.arange(0, R)
        m = first + ri < n
        e = first + ri
        pos = tl.load(perm_ptr + e, mask=m, other=0)
        row = tl.load(dst_row_ptr + e, mask=m, other=0).to(tl.int64)
        tok = (pos // K).to(tl.int64)
        for c0 in range(0, W_ROW, BLOCK_W):
            cols = c0 + tl.arange(0, BLOCK_W)
            mm = m[:, None] & (cols < W_ROW)[None, :]
            v = tl.load(xw_ptr + tok[:, None] * W_ROW + cols[None, :], mask=mm, cache_modifier=LD_CM)
            dst = recv_x + row[:, None] * W_ROW + cols[None, :]
            if (W_ROW % 4 == 0) and (BLOCK_W >= 16):  # 16-byte rows: dwordx4 remote stores (else one dword each)
                iris.store(dst, v, rank, d, heap_bases, mask=mm, hint=(1, 16), cache_modifier=ST_CM)
            else:
                iris.store(dst, v, rank, d, heap_bases, mask=mm, cache_modifier=ST_CM)
        iris.store(recv_src + row, rank * 16777216 + pos, rank, d, heap_bases, mask=m)
        iris.store(recv_weight + row, tl.load(w_ptr + pos, mask=m), rank, d, heap_bases, mask=m)
        copy_scales(xs_ptr, recv_scale, tok, row, m, rank, d, heap_bases, SCALE_MODE, S_ROW, S_BLOCK, LD_CM, ST_CM)
    # rows of this chunk per destination m-tile; one atomic per distinct tile (its first entry in the chunk)
    ci = tl.arange(0, CHUNK)
    cm = first + ci < n
    tile = tl.where(cm, tl.load(dst_row_ptr + first + ci, mask=cm, other=0) // BLOCK_M, -1)
    same = (tile[:, None] == tile[None, :]) & cm[None, :]
    cnt = tl.sum(same.to(tl.int32), axis=1)
    earlier = tl.sum((same & (ci[None, :] < ci[:, None])).to(tl.int32), axis=1)
    lead = cm & (earlier == 0)
    if (DBG & 8) == 0:
        if FENCE_1W:
            cta_release_fence_1w(NUM_THREADS)
        else:
            cta_release_fence()
    iris.atomic_add(tile_ready + tile, cnt, rank, d, heap_bases, mask=lead, sem="release", scope="sys")


@triton.jit
def _stage1_kernel(
    # producer side (this rank's entries)
    xw_ptr,  # [T, W_ROW] int32 view of the (quantized) rows
    xs_ptr,  # [T] fp32 row scales (fp8, w4) or [T, S_ROW] int32 view of E8M0 bytes (a8w4)
    w_ptr,  # [T * K] fp32 routing weights
    perm_ptr,
    dst_row_ptr,
    dst_start_ptr,
    recv_xw,  # recv_x, int32 view (symmetric)
    recv_scale,  # copy target: fp32 [MAX_ROWS] or int32 [MAX_ROWS, S_ROW] (symmetric)
    recv_src,
    recv_weight,
    tile_ready,  # [2, MAX_TILES] int32 (symmetric)
    # consumer side (this rank's receive buffers)
    x_ptr,  # recv_x as bf16 / fp8
    x_scale_ptr,  # recv_scale as GEMM1 reads it: fp32 [MAX_ROWS] or uint8 E8M0 [MAX_ROWS, H / 32]
    w1_ptr,
    w1_scale_ptr,
    tile_expert_ptr,
    num_tiles_ptr,
    tile_rows_ptr,
    h_ptr,
    amax_ptr,
    # control
    ctr_ptr,  # [CTR_WORDS] int32, local, zeroed before the launch
    epoch_ptr,
    diag_ptr,
    stamp_ptr,
    heap_bases,
    rank,
    limit,
    WORLD: tl.constexpr,
    MAX_TILES: tl.constexpr,
    P: tl.constexpr,
    W_ROW: tl.constexpr,
    K: tl.constexpr,
    CHUNK: tl.constexpr,
    R: tl.constexpr,
    BLOCK_W: tl.constexpr,
    SCALE_MODE: tl.constexpr,
    S_ROW: tl.constexpr,
    S_BLOCK: tl.constexpr,
    H: tl.constexpr,
    I: tl.constexpr,
    QM: tl.constexpr,
    CLAMP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    FUSED_DOT: tl.constexpr,
    SWZ: tl.constexpr,
    PRESHUF: tl.constexpr,
    FAST_EPI: tl.constexpr,
    CLAIM: tl.constexpr,
    TAIL_ROUNDS: tl.constexpr,
    TIMEOUT: tl.constexpr,
    STAMPS: tl.constexpr,
    ZERO_BLOCK: tl.constexpr,
    FENCE_1W: tl.constexpr,
    NUM_THREADS: tl.constexpr,
    LD_CM: tl.constexpr,
    ST_CM: tl.constexpr,
    HEAD: tl.constexpr = 0,
    R_HEAD: tl.constexpr = 1,
    ROLE: tl.constexpr = 0,
    DBG: tl.constexpr = 0,
):
    pid = tl.program_id(0)
    grid = tl.num_programs(0)
    if STAMPS:
        t_start = read_realtime()
    ticket = _atomic_ticket(ctr_ptr)
    # Producer roles. 0: arrival ticket. 1: pid (P / NUM_XCDS producers per XCD; workgroups are dispatched round-robin
    # over the XCDs). 2: packed, pid -> (pid % NUM_XCDS) * (grid / NUM_XCDS) + pid // NUM_XCDS, so the producers fill
    # whole XCDs (P = 64 at grid 256: XCDs 0 and 1) and the copies' interference stays on those XCDs.
    if ROLE == 1:
        ticket = pid
    elif ROLE == 2:
        ticket = (pid % NUM_XCDS) * (grid // NUM_XCDS) + pid // NUM_XCDS
    ep = tl.load(epoch_ptr)
    par = ep & 1
    ready = tile_ready + par * MAX_TILES

    n_chunks = 0
    if ticket < P:
        if ticket == 0:  # zero the other parity's TILE_READY for the next call (module docstring)
            nxt = tile_ready + (1 - par) * MAX_TILES
            for z in range(0, MAX_TILES, ZERO_BLOCK):
                zo = z + tl.arange(0, ZERO_BLOCK)
                tl.store(nxt + zo, tl.zeros((ZERO_BLOCK,), tl.int32), mask=zo < MAX_TILES)
        max_n = 0
        for dd in tl.static_range(WORLD):
            max_n = tl.maximum(max_n, tl.load(dst_start_ptr + dd + 1) - tl.load(dst_start_ptr + dd))
        # HEAD > 0: the first round (u < P) copies HEAD entries per unit, so the m-tiles every consumer claims first are
        # published early; later units copy CHUNK entries, starting after the P / WORLD head chunks (H0 entries)
        H0 = (P // WORLD) * HEAD
        if HEAD > 0:
            total_units = P + tl.cdiv(tl.maximum(max_n - H0, 0), CHUNK) * WORLD
        else:
            total_units = tl.cdiv(max_n, CHUNK) * WORLD
        if DBG & 1:
            total_units = 0
        # static round-robin (no claim atomic in this loop, see _uniform); P % WORLD == 0, so for a fixed chunk
        # index c the WORLD units are a permutation of the destinations, and producer p visits a new destination
        # at every step
        for u in range(ticket, total_units, P):
            d = (u + u // P + rank) % WORLD
            c = u // WORLD
            start = tl.load(dst_start_ptr + d)
            n = tl.load(dst_start_ptr + d + 1) - start
            if HEAD > 0:
                if u < P:
                    if c * HEAD < n:
                        _copy_chunk(
                            xw_ptr,
                            xs_ptr,
                            w_ptr,
                            perm_ptr + start,
                            dst_row_ptr + start,
                            recv_xw,
                            recv_scale,
                            recv_src,
                            recv_weight,
                            ready,
                            heap_bases,
                            rank,
                            d,
                            c * HEAD,
                            n,
                            W_ROW,
                            K,
                            HEAD,
                            R_HEAD,
                            BLOCK_W,
                            SCALE_MODE,
                            S_ROW,
                            S_BLOCK,
                            BLOCK_M,
                            DBG,
                            FENCE_1W,
                            NUM_THREADS,
                            LD_CM,
                            ST_CM,
                        )
                        n_chunks += 1
                else:
                    if H0 + (c - P // WORLD) * CHUNK < n:
                        _copy_chunk(
                            xw_ptr,
                            xs_ptr,
                            w_ptr,
                            perm_ptr + start,
                            dst_row_ptr + start,
                            recv_xw,
                            recv_scale,
                            recv_src,
                            recv_weight,
                            ready,
                            heap_bases,
                            rank,
                            d,
                            H0 + (c - P // WORLD) * CHUNK,
                            n,
                            W_ROW,
                            K,
                            CHUNK,
                            R,
                            BLOCK_W,
                            SCALE_MODE,
                            S_ROW,
                            S_BLOCK,
                            BLOCK_M,
                            DBG,
                            FENCE_1W,
                            NUM_THREADS,
                            LD_CM,
                            ST_CM,
                        )
                        n_chunks += 1
            else:
                if c * CHUNK < n:
                    _copy_chunk(
                        xw_ptr,
                        xs_ptr,
                        w_ptr,
                        perm_ptr + start,
                        dst_row_ptr + start,
                        recv_xw,
                        recv_scale,
                        recv_src,
                        recv_weight,
                        ready,
                        heap_bases,
                        rank,
                        d,
                        c * CHUNK,
                        n,
                        W_ROW,
                        K,
                        CHUNK,
                        R,
                        BLOCK_W,
                        SCALE_MODE,
                        S_ROW,
                        S_BLOCK,
                        BLOCK_M,
                        DBG,
                        FENCE_1W,
                        NUM_THREADS,
                        LD_CM,
                        ST_CM,
                    )
                    n_chunks += 1
    if STAMPS:
        t_copy = read_realtime()

    # consumers (and producers once the copy queue is empty)
    n_tiles_n: tl.constexpr = I // BLOCK_N
    num_tiles = tl.load(num_tiles_ptr)
    total = num_tiles * n_tiles_n
    if DBG & 2:
        total = 0
    last_m = -1
    n_work = 0
    wait_ticks = tl.zeros((), tl.int64)
    # CLAIM 2: per-XCD order for all but the last TAIL_ROUNDS rounds of work ids
    w_split = tl.maximum(total // grid - TAIL_ROUNDS, 0) * grid if CLAIM == 2 else total
    phase = pid * 0
    w, phase = _claim(ctr_ptr, pid, grid, w_split, phase, CLAIM, NUM_XCDS)
    while w < total:
        pid_m, pid_n = _work_to_tile(w, num_tiles, n_tiles_n, GROUP_M)
        if (pid_m != last_m) & ((DBG & 4) == 0):
            if STAMPS:
                tw = read_realtime()
            spin_eq(ready + pid_m, tl.load(tile_rows_ptr + pid_m), diag_ptr, SITE_TILE_READY, pid_m, ep, TIMEOUT)
            if (DBG & 16) == 0:
                if FENCE_1W:
                    cta_acquire_fence_1w(NUM_THREADS)
                else:
                    cta_acquire_fence()
            if STAMPS:
                wait_ticks += read_realtime() - tw
            last_m = pid_m
        if STAMPS:
            if n_work < _STAMP_UNITS:
                tl.store(
                    stamp_ptr + pid * (_STAMP_WORDS + 2 * _STAMP_UNITS) + _STAMP_WORDS + 2 * n_work, read_realtime()
                )
        expert = tl.load(tile_expert_ptr + pid_m)
        gemm1_tile(
            x_ptr,
            x_scale_ptr,
            w1_ptr,
            w1_scale_ptr,
            h_ptr,
            amax_ptr,
            expert,
            pid_m,
            pid_n,
            H,
            I,
            limit,
            QM,
            CLAMP,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            FUSED_DOT,
            SWZ,
            PRESHUF,
            FAST_EPI,
        )
        if STAMPS:
            if n_work < _STAMP_UNITS:
                tl.store(
                    stamp_ptr + pid * (_STAMP_WORDS + 2 * _STAMP_UNITS) + _STAMP_WORDS + 2 * n_work + 1, read_realtime()
                )
        n_work += 1
        w, phase = _claim(ctr_ptr, pid, grid, w_split, phase, CLAIM, NUM_XCDS)
    if STAMPS:
        sp = stamp_ptr + pid * (_STAMP_WORDS + 2 * _STAMP_UNITS)
        tl.store(sp, ticket.to(tl.int64))
        tl.store(sp + 1, (ticket < P).to(tl.int64) + 2 * (_xcc_id() % NUM_XCDS).to(tl.int64))
        tl.store(sp + 2, t_start)
        tl.store(sp + 3, t_copy)
        tl.store(sp + 4, read_realtime())
        tl.store(sp + 5, tl.zeros((), tl.int64) + n_chunks)
        tl.store(sp + 6, tl.zeros((), tl.int64) + n_work)
        tl.store(sp + 7, wait_ticks)


# --------------------------------------------------------------------------- host side


def resident_capacity(compiled, device=None, lds_per_cu: int = 160 * 1024, simds_per_cu: int = 4) -> dict:
    """Programs that can be resident at once (probes/RESULTS.md P3 formula, gfx950 defaults)."""
    compiled._init_handles()  # n_regs / n_spills are filled when the binary is loaded
    m = re.search(r";\s*Occupancy:\s+(\d+)", compiled.asm["amdgcn"])
    occ = int(m.group(1)) if m else 1
    w = compiled.metadata.num_warps
    by_waves = (simds_per_cu * occ) // w
    lds = compiled.metadata.shared
    by_lds = lds_per_cu // lds if lds else by_waves
    per_cu = min(by_waves, by_lds)
    return {
        "n_regs": compiled.n_regs,
        "n_spills": compiled.n_spills,
        "shared": lds,
        "occupancy": occ,
        "per_cu": per_cu,
        "total": per_cu * num_cus(device),
        "mfma": sorted(set(re.findall(r"v_mfma\w*", compiled.asm["amdgcn"]))),
    }


class Stage1Fused:
    """Fused dispatch ‖ GEMM1 of one layer. Buffers are allocated once (graph-capturable launches).

    ``producers``: P (copy programs); ``programs``: grid (default: GEMM1 config's programs per CU; capped by and
    asserted against the resident capacity); ``chunk``: entries per fence + flag publish.
    """

    def __init__(
        self,
        ctx,
        sync,
        max_tiles: int,
        gemm,  # TritonGemm adapter (w1, w1_scale, cfg1, ws)
        producers: int = 64,
        chunk: int = 64,
        rows: int = 0,
        block_w: int = 0,
        programs: int = 0,
        claim: int = 0,
        tail_rounds: int = 2,
        fence_1w: bool = True,
        copy_cm: str = ".cg,.cs",
        head: int = 32,
        role: int = 0,
        stamps: bool = False,
        gemm_overrides: dict | None = None,
    ):
        self.sync, self.gemm, self.max_tiles = sync, gemm, max_tiles
        self.P, self.chunk, self.rows, self.block_w = producers, chunk, rows, block_w
        assert chunk & (chunk - 1) == 0
        assert producers % ctx.get_num_ranks() == 0, "producers must be a multiple of the world size"
        self.claim, self.tail_rounds = claim, tail_rounds
        self.role = role
        self.head = min(head, chunk)  # entries per unit in the producers' first round (0: CHUNK)
        assert self.head & (self.head - 1) == 0
        self.fence_1w = fence_1w
        self.ld_cm, self.st_cm = (COPY_CM_ENV if COPY_CM_ENV is not None else copy_cm).split(",")
        dev = ctx.get_device()
        self.tile_ready = ctx.zeros((2, max_tiles), dtype=torch.int32)  # symmetric, written by peers
        self.ctr = torch.zeros(CTR_WORDS, dtype=torch.int32, device=dev)
        self.xcds = num_xcds(dev)
        # GEMM1 config of the fused kernel: the adapter's, with optional overrides (num_warps, matrix_instr_nonkdim;
        # the weight-scale layout must stay the adapter's)
        self.cfg = replace(gemm.cfg1, **(gemm_overrides or {}))
        assert self.cfg.SWIZZLE_SCALE == gemm.cfg1.SWIZZLE_SCALE and self.cfg.BLOCK_N == gemm.cfg1.BLOCK_N
        assert self.cfg.PRESHUF == gemm.cfg1.PRESHUF
        cfg = self.cfg
        self.programs = programs or num_cus(dev) * cfg.programs_per_cu
        self.programs = max(self.xcds, self.programs // self.xcds * self.xcds)
        n_stamp = STAMP_WORDS + 2 * STAMP_UNITS
        self.stamps = torch.zeros((self.programs, n_stamp), dtype=torch.int64, device=dev) if stamps else None
        self.resources = None

    def _args(self, plan, xw, xs, weights, recv, h_out, amax):
        g, s = self.gemm, self.sync
        H = recv.x_rows.shape[1]
        inter = g.shape.inter
        cfg = self.cfg
        qm = g.qm
        W_ROW = xw.shape[1]
        mode, s_row = scale_mode(xs)
        # default: whole rows per load ([R, BLOCK_W] with R * BLOCK_W = COPY_ELEMS int32), so each producer has many
        # bytes in flight; the copy is latency bound per program (a 256-column block made it ~1.6x slower)
        block_w = self.block_w or min(triton.next_power_of_2(W_ROW), COPY_ELEMS)
        rows = min(self.rows or max(1, COPY_ELEMS // block_w), self.chunk)
        assert self.chunk % rows == 0
        args = (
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
            self.tile_ready,
            recv.x_rows,
            recv.scale_rows,
            g.w1,
            g.w1_scale if qm != QM_BF16 else g.w1,
            plan.tile_expert,
            plan.num_tiles,
            plan.tile_rows,
            h_out,
            amax,
            self.ctr,
            s.epoch,
            s.diag,
            self.stamps if self.stamps is not None else s.diag,
            s.heap_bases,
            s.rank,
            float(g.shape.swiglu_limit),
        )
        kw = dict(
            WORLD=s.world,
            MAX_TILES=self.max_tiles,
            P=self.P,
            W_ROW=W_ROW,
            K=weights.shape[1],
            CHUNK=self.chunk,
            R=rows,
            BLOCK_W=block_w,
            SCALE_MODE=mode,
            S_ROW=s_row,
            S_BLOCK=triton.next_power_of_2(s_row),
            H=H,
            I=inter,
            QM=qm,
            CLAMP=g.shape.swiglu_limit > 0,
            BLOCK_M=BM,
            BLOCK_N=cfg.BLOCK_N,
            BLOCK_K=cfg.BLOCK_K,
            GROUP_M=cfg.GROUP_M,
            NUM_XCDS=self.xcds,
            FUSED_DOT=cfg.FUSED_DOT,
            SWZ=qm >= QM_W4 and cfg.SWIZZLE_SCALE,
            PRESHUF=qm >= QM_W4 and cfg.PRESHUF,
            FAST_EPI=cfg.FAST_EPI,
            CLAIM=self.claim,
            TAIL_ROUNDS=self.tail_rounds,
            TIMEOUT=s.timeout,
            STAMPS=self.stamps is not None,
            ZERO_BLOCK=1024,
            FENCE_1W=self.fence_1w,
            NUM_THREADS=64 * cfg.num_warps,
            LD_CM=self.ld_cm,
            ST_CM=self.st_cm,
            HEAD=self.head,
            ROLE=self.role,
            R_HEAD=min(rows, self.head) if self.head else 1,
            DBG=TIMING_ONLY,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
            waves_per_eu=cfg.waves_per_eu,
            matrix_instr_nonkdim=cfg.matrix_instr_nonkdim,
            kpack=cfg.kpack,
        )
        assert inter % cfg.BLOCK_N == 0 and cfg.BLOCK_N % GU_GROUP == 0 and H % cfg.BLOCK_K == 0
        return args, kw

    def __call__(self, plan, xw, xs, weights, recv, h, h_scale):
        """Dispatch this rank's rows and run GEMM1 on the rows this rank receives (h, h_scale as gemm1.gemm1)."""
        g = self.gemm
        two_pass = g.qm in (QM_FP8, QM_W4)  # bf16 scratch h + quant_h after the kernel
        if two_pass:
            h_out, amax = g.ws.h_tmp, g.ws.amax
        elif g.qm == QM_A8W4:
            h_out, amax = h, h_scale
        else:
            h_out, amax = h, h
        args, kw = self._args(plan, xw, xs, weights, recv, h_out, amax)
        if self.resources is None:  # compile, then check that every program is resident (P3)
            compiled = _stage1_kernel.warmup(*args, grid=(1,), **kw)
            self.resources = resident_capacity(compiled, recv.x.device)
            self.resources["grid"] = self.programs
        cap = self.resources["total"]
        if self.programs > cap or self.P >= self.programs:
            raise RuntimeError(f"stage1 grid {self.programs} (P={self.P}) exceeds resident capacity {self.resources}")
        self.ctr.zero_()
        _stage1_kernel[(self.programs,)](*args, **kw)
        if two_pass:
            quant_h(g.ws, plan.num_tiles, h, h_scale)

    def stamp_summary(self):
        """Per-role timeline (us from the earliest program start) of the last launch; needs ``stamps=True``."""
        s = self.stamps.cpu()
        t0 = int(s[:, 2].min())

        def us(v):
            return float(v) / 100.0  # 100 MHz ticks

        role, xcd = s[:, 1] & 1, s[:, 1] >> 1
        prod = s[role == 1]
        cons = s[role == 0]
        out = {
            "kernel_us": us(int(s[:, 4].max()) - t0),
            "start_spread_us": us(int(s[:, 2].max()) - t0),
            "producers": int(prod.shape[0]),
            "copy_done_us_max": us(int(prod[:, 3].max()) - t0) if prod.shape[0] else 0.0,
            "copy_done_us_min": us(int(prod[:, 3].min()) - t0) if prod.shape[0] else 0.0,
            "chunks": int(prod[:, 5].sum()),
            "work_units": int(s[:, 6].sum()),
            "work_units_producers": int(prod[:, 6].sum()),
            "wait_us_mean_consumer": us(float(cons[:, 7].float().mean())) if cons.shape[0] else 0.0,
            "wait_us_max": us(int(s[:, 7].max())),
            "end_us_min": us(int(s[:, 4].min()) - t0),
            # per XCD: programs, producers, units, last end (us)
            "xcd": [
                [
                    int((xcd == x).sum()),
                    int(((xcd == x) & (role == 1)).sum()),
                    int(s[xcd == x, 6].sum()),
                    round(us(int(s[xcd == x, 4].max()) - t0)) if (xcd == x).any() else 0,
                ]
                for x in range(int(xcd.max()) + 1)
            ],
        }
        # GEMM unit durations (start after the tile wait), split at the last producer's copy end
        n = s[:, 6].clamp(max=STAMP_UNITS)
        valid = torch.arange(STAMP_UNITS)[None, :] < n[:, None]
        st, en = s[:, STAMP_WORDS::2][valid], s[:, STAMP_WORDS + 1 :: 2][valid]
        if st.numel():
            dur = (en - st).double() / 100.0
            t_copy = int(prod[:, 3].max()) if prod.shape[0] else t0
            during = st < t_copy
            out["unit_us_mean"] = round(float(dur.mean()), 2)
            out["unit_us_during_copy"] = round(float(dur[during].mean()), 2) if during.any() else 0.0
            out["unit_us_after_copy"] = round(float(dur[~during].mean()), 2) if (~during).any() else 0.0
            out["units_during_copy"] = int(during.sum())
            out["unit_cu_ms"] = round(float(dur.sum()) / 1e3, 2)  # sum of unit durations over all programs
            # claim + tile wait + acquire between consecutive units of a program (excludes its first unit)
            st2, en2 = s[:, STAMP_WORDS::2], s[:, STAMP_WORDS + 1 :: 2]
            nxt = valid[:, 1:] & valid[:, :-1]
            gap = (st2[:, 1:] - en2[:, :-1])[nxt].double() / 100.0
            out["gap_us_mean"] = round(float(gap.mean()), 2) if gap.numel() else 0.0
        return out
