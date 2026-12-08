# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""
Grouped GEMM2 + routing weight + scatter to the token's source rank (``CONTRACT.md``).

``y[r] = recv_weight[r] * (h[r] @ w2[tile_expert[r // BM]].T)``, rounded to bf16, and stored into
``combine_buf[j]`` on rank ``s`` where ``recv_src[r] = s * 2**24 + j``. Pad rows (``recv_src == -1``) are
skipped.

The remote store is ``iris.store`` semantics (translate a local symmetric-heap pointer to rank ``s``'s
address with ``heap_bases``), but the translation is done **per row** (``s`` differs between the rows of
one tile), so every row is written with one vector store instead of one masked store per rank.

Persistent like GEMM1 (same work remap and ``GROUP_M`` grouping), over ``num_tiles * (H // BLOCK_N)``.

Modes:
* scatter (``combine_buf`` + ``heap_bases`` given): the A1 path.
* local (``out`` given): ``out[r] = y[r]`` for every row of the valid tiles (pad rows included, with
  weight 0), for single-GPU tests and benchmarks.

Numerics (mode ``QM`` as in kernels/gemm1.py, inferred from the dtypes):
* fp8: h is fp8 with a per-row scale (``h_scale``), w2 fp8 with a per-output-channel scale.
* w4: h fp8 with a per-row scale; w2 MXFP4 (packed e2m1 ``uint8 [E, H, I/2]`` + E8M0 ``uint8 [E, H, I/32]``),
  ``tl.dot_scaled`` with A scale 1.0, row scale in the epilogue.
* a8w4: h fp8 with E8M0 scales per 32 columns (``uint8 [MAX_ROWS, I/32]``, from the GEMM1 epilogue); both scales
  go to the MFMA.
"""

from dataclasses import dataclass, replace

import torch
import triton
import triton.language as tl

from .gemm1 import (
    BM,
    MXG,
    QM_A8W4,
    QM_BF16,
    QM_W4,
    _work_to_tile,
    _xcd_remap,
    h_scale_swizzled,
    num_xcds,
    persistent_grid,
    quant_mode,
    unswizzle_mx_scale,
)
from .prepare import round_e4m3_rne
from .src_code import rank_of, slot_of

PGROUP = 128  # fp8 combine payload: one fp32 scale per PGROUP columns

SRC_SHIFT = 24
SRC_MASK = (1 << SRC_SHIFT) - 1

LAST = {}  # last compiled GEMM kernel (n_regs / n_spills / metadata.shared for benchmarks)


@dataclass(frozen=True)
class Gemm2Config:
    BLOCK_N: int = 256  # hidden columns per program
    BLOCK_K: int = 64
    GROUP_M: int = 8
    num_warps: int = 8
    num_stages: int = 2
    programs_per_cu: int = 2
    waves_per_eu: int = 0
    matrix_instr_nonkdim: int = 16
    kpack: int = 1
    SWIZZLE_SCALE: bool = False  # MXFP4: w2_scale preshuffled (kernels.gemm1.swizzle_mx_scale)


# Best of the sweep in bench/bench_grouped_gemm.py (MI355X, DSV4 shape, 49152 rows over 48 experts).
DEFAULT_BF16 = Gemm2Config(BLOCK_N=256, BLOCK_K=64, num_stages=3, programs_per_cu=1)
DEFAULT_FP8 = Gemm2Config(BLOCK_N=256, BLOCK_K=128, num_stages=3, programs_per_cu=1, matrix_instr_nonkdim=32)
DEFAULT_W4 = Gemm2Config(BLOCK_N=512, BLOCK_K=128, num_stages=3, programs_per_cu=1, matrix_instr_nonkdim=32)
# a8w4: 4 warps for the async A-scale load (see kernels/gemm1.py DEFAULT_A8W4): 1.23 vs 1.44-1.51 ms with 8 warps
DEFAULT_A8W4 = Gemm2Config(BLOCK_N=256, BLOCK_K=256, num_stages=2, programs_per_cu=1, num_warps=4, SWIZZLE_SCALE=True)


def default_config(qm: int) -> Gemm2Config:
    return {0: DEFAULT_BF16, 1: DEFAULT_FP8, QM_W4: DEFAULT_W4, QM_A8W4: DEFAULT_A8W4}[qm]


def fit_config(cfg: Gemm2Config, H: int, inter: int) -> Gemm2Config:
    """Shrink BLOCK_K / BLOCK_N for small shapes (tests): BLOCK_K | I, BLOCK_N | H (drops SWIZZLE_SCALE below
    BLOCK_K 256)."""
    bk, bn = cfg.BLOCK_K, cfg.BLOCK_N
    while inter % bk:
        bk //= 2
    while H % bn:
        bn //= 2
    swz = cfg.SWIZZLE_SCALE and bk % 256 == 0
    if (bk, bn, swz) == (cfg.BLOCK_K, cfg.BLOCK_N, cfg.SWIZZLE_SCALE):
        return cfg
    return replace(cfg, BLOCK_K=bk, BLOCK_N=bn, SWIZZLE_SCALE=swz)


@triton.jit
def _gemm2_kernel(
    h_ptr,
    h_scale_ptr,
    w2_ptr,
    w2_scale_ptr,
    tile_expert_ptr,
    num_tiles_ptr,
    recv_src_ptr,
    recv_weight_ptr,
    out_ptr,  # local: [MAX_ROWS, H]; scatter: combine_buf [MAX_T * K, H] on the symmetric heap
    pscale_ptr,  # fp8 payload: [rows, H // PGROUP] fp32 scales (same rows as out_ptr; same heap as out_ptr)
    heap_bases,
    cur_rank,
    H: tl.constexpr,
    I: tl.constexpr,
    QM: tl.constexpr,
    SCATTER: tl.constexpr,
    PAYLOAD_FP8: tl.constexpr,
    PGROUP: tl.constexpr,
    PFMAX: tl.constexpr,
    PINV_FMAX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    SWZ: tl.constexpr,
    A_SWZ: tl.constexpr,
):
    pid = tl.program_id(0)
    grid = tl.num_programs(0)
    n_tiles_n: tl.constexpr = H // BLOCK_N
    num_tiles = tl.load(num_tiles_ptr)
    total = num_tiles * n_tiles_n
    n_iter = tl.cdiv(total, grid)

    offs_bm = tl.arange(0, BLOCK_M)
    offs_bn = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    if SCATTER:
        # byte offset of combine_buf inside this rank's heap; same offset on every rank
        heap_off = tl.cast(out_ptr, tl.uint64) - tl.load(heap_bases + cur_rank)
        scale_off = tl.cast(pscale_ptr, tl.uint64) - tl.load(heap_bases + cur_rank)

    for it in range(0, n_iter):
        w = _xcd_remap(it, pid, grid, NUM_XCDS)
        if w < total:
            pid_m, pid_n = _work_to_tile(w, num_tiles, n_tiles_n, GROUP_M)
            expert = tl.load(tile_expert_ptr + pid_m).to(tl.int64)
            rows = pid_m.to(tl.int64) * BLOCK_M + offs_bm
            cols = pid_n * BLOCK_N + offs_bn

            a_ptrs = h_ptr + rows[:, None] * I + offs_k[None, :]
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            if QM >= 2:  # MXFP4 w2: packed e2m1 along K + E8M0 per 32
                wrow = (expert * H + cols).to(tl.int64)
                offs_kp = tl.arange(0, BLOCK_K // 2)
                offs_ks = tl.arange(0, BLOCK_K // 32)
                b_ptrs = w2_ptr + wrow[None, :] * (I // 2) + offs_kp[:, None]  # [BLOCK_K / 2, BLOCK_N]
                if SWZ:  # [BLOCK_N / 32, BLOCK_K] slab of the preshuffled scales (row = 32 w2 rows, I bytes)
                    srow = expert * (H // 32) + pid_n * (BLOCK_N // 32) + tl.arange(0, BLOCK_N // 32)
                    bs_ptrs = w2_scale_ptr + srow[:, None] * I + offs_k[None, :]
                    BS_STEP: tl.constexpr = BLOCK_K
                else:
                    bs_ptrs = w2_scale_ptr + wrow[:, None] * (I // 32) + offs_ks[None, :]  # [BLOCK_N, BLOCK_K / 32]
                    BS_STEP: tl.constexpr = BLOCK_K // 32
                if A_SWZ:  # a8w4, preshuffled h scales (GEMM1 epilogue): [BLOCK_M / 32, BLOCK_K] slab
                    arow = pid_m.to(tl.int64) * (BLOCK_M // 32) + tl.arange(0, BLOCK_M // 32)
                    as_ptrs = h_scale_ptr + arow[:, None] * I + offs_k[None, :]
                    AS_STEP: tl.constexpr = BLOCK_K
                else:  # a8w4: [BLOCK_M, BLOCK_K / 32]
                    as_ptrs = h_scale_ptr + rows[:, None] * (I // 32) + offs_ks[None, :]
                    AS_STEP: tl.constexpr = BLOCK_K // 32
                for _k in range(0, I // BLOCK_K):
                    a = tl.load(a_ptrs)
                    b = tl.load(b_ptrs)
                    bs = tl.load(bs_ptrs)
                    if SWZ:
                        bs = unswizzle_mx_scale(bs, BLOCK_N, BLOCK_K // 32)
                    if QM == 3:
                        hs_k = tl.load(as_ptrs)
                        if A_SWZ:
                            hs_k = unswizzle_mx_scale(hs_k, BLOCK_M, BLOCK_K // 32)
                        acc = tl.dot_scaled(a, hs_k, "e4m3", b, bs, "e2m1", acc, fast_math=True)
                        as_ptrs += AS_STEP
                    else:
                        acc = tl.dot_scaled(a, None, "e4m3", b, bs, "e2m1", acc, fast_math=True)
                    a_ptrs += BLOCK_K
                    b_ptrs += BLOCK_K // 2
                    bs_ptrs += BS_STEP
            else:
                b_ptrs = w2_ptr + (expert * H + cols[None, :]).to(tl.int64) * I + offs_k[:, None]
                for _k in range(0, I // BLOCK_K):
                    a = tl.load(a_ptrs)
                    b = tl.load(b_ptrs)
                    acc = tl.dot(a, b, acc)
                    a_ptrs += BLOCK_K
                    b_ptrs += BLOCK_K

            wt = tl.load(recv_weight_ptr + rows)
            if QM == 1:
                hs = tl.load(h_scale_ptr + rows)
                ws = tl.load(w2_scale_ptr + expert * H + cols)
                acc = acc * (hs * wt)[:, None] * ws[None, :]
            elif QM == 2:
                hs = tl.load(h_scale_ptr + rows)
                acc = acc * (hs * wt)[:, None]
            else:
                acc = acc * wt[:, None]
            NG: tl.constexpr = H // PGROUP  # scale columns per row
            G: tl.constexpr = BLOCK_N // PGROUP  # scale columns per tile
            if PAYLOAD_FP8:
                # fp8 payload with one fp32 scale per PGROUP columns; same rounding as quant_fp8 / torch
                y3 = tl.reshape(acc, (BLOCK_M, G, PGROUP))
                psc = tl.maximum(tl.max(tl.abs(y3), axis=2), 1e-12) * PINV_FMAX  # [BLOCK_M, G]
                q3 = tl.math.div_rn(y3, psc[:, :, None])
                q3 = round_e4m3_rne(tl.minimum(tl.maximum(q3, -PFMAX), PFMAX))
                y = tl.reshape(q3, (BLOCK_M, BLOCK_N)).to(out_ptr.dtype.element_ty)
            else:
                y = acc.to(out_ptr.dtype.element_ty)
            gcols = pid_n * G + tl.arange(0, G)

            if SCATTER:
                src = tl.load(recv_src_ptr + rows)
                valid = src >= 0
                s = tl.where(valid, rank_of(src), cur_rank)
                j = tl.where(valid, slot_of(src), 0).to(tl.int64)  # not `src & 0xFFFFFF`: kernels/src_code.py
                base = tl.load(heap_bases + s) + heap_off  # uint64 [BLOCK_M]
                row_ptr = tl.cast(base, out_ptr.dtype) + j * H
                ptrs = row_ptr[:, None] + cols[None, :]
                ptrs = tl.max_contiguous(tl.multiple_of(ptrs, (1, 16)), (1, 16))
                tl.store(ptrs, y, mask=valid[:, None])
                if PAYLOAD_FP8:
                    sbase = tl.load(heap_bases + s) + scale_off
                    sptrs = (tl.cast(sbase, pscale_ptr.dtype) + j * NG)[:, None] + gcols[None, :]
                    tl.store(sptrs, psc, mask=valid[:, None])
            else:
                tl.store(out_ptr + rows[:, None] * H + cols[None, :], y)
                if PAYLOAD_FP8:
                    tl.store(pscale_ptr + rows[:, None] * NG + gcols[None, :], psc)


def gemm2(
    h,
    h_scale,
    w2,
    w2_scale,
    tile_expert,
    num_tiles,
    recv_weight,
    *,
    recv_src=None,
    combine_buf=None,
    heap_bases=None,
    rank: int = 0,
    out=None,
    combine_scale=None,
    out_scale=None,
    config: Gemm2Config | None = None,
):
    """Grouped GEMM2 with weight epilogue; scatter (``combine_buf``) or local (``out``) mode.

    Args:
        h: [MAX_ROWS, I] bf16 or fp8; h_scale: [MAX_ROWS] fp32 (fp8, w4) or uint8 E8M0 (a8w4, as written by
            ``gemm1``: preshuffled [MAX_ROWS/32, I] if ``I % 256 == 0``, else [MAX_ROWS, I/32]).
        w2: [E_loc, H, I] bf16 or fp8, or MXFP4 packed uint8 [E_loc, H, I/2]; w2_scale: [E_loc, H] fp32 (fp8) or
            uint8 E8M0 [E_loc, H, I/32] (MXFP4; preshuffled [E_loc, H/32, I] with ``config.SWIZZLE_SCALE``).
        tile_expert: [MAX_TILES] int32; num_tiles: [1] int32 (device).
        recv_weight: [MAX_ROWS] fp32. recv_src: [MAX_ROWS] int32 (scatter mode).
        combine_buf: symmetric-heap [MAX_T * K, H] bf16, or fp8 (e4m3fn) with ``combine_scale``
            [MAX_T * K, H // 128] fp32 on the same heap (one scale per 128 columns); heap_bases: iris heap
            bases; rank: this rank.
        out: local mode output [MAX_ROWS, H] bf16, or fp8 with ``out_scale`` [MAX_ROWS, H // 128] fp32.
    Returns: ``out`` (local) or ``combine_buf`` (scatter).
    """
    max_rows, inter = h.shape
    E_loc, H, Iw = w2.shape
    qm = quant_mode(h.dtype, w2.dtype, h_scale)
    mx = qm >= QM_W4
    assert (Iw * 2 if mx else Iw) == inter and max_rows % BM == 0
    cfg = config or fit_config(default_config(qm), H, inter)
    if config is None and mx:  # default config: follow the layout of the given scales
        cfg = replace(cfg, SWIZZLE_SCALE=w2_scale.shape[1] == H // 32)
    assert H % cfg.BLOCK_N == 0 and inter % cfg.BLOCK_K == 0
    assert w2.dtype == h.dtype or (mx and h.dtype == torch.float8_e4m3fn)
    swz = mx and cfg.SWIZZLE_SCALE
    if mx:
        assert w2_scale.dtype == torch.uint8 and w2_scale.is_contiguous() and cfg.BLOCK_K % MXG == 0
        assert w2_scale.shape == ((E_loc, H // 32, inter) if swz else (E_loc, H, inter // MXG)), (w2_scale.shape, swz)
        assert not swz or cfg.BLOCK_K % 256 == 0
    a_swz = qm == QM_A8W4 and h_scale_swizzled(inter)
    if qm == QM_A8W4:
        assert h_scale.shape == ((max_rows // 32, inter) if a_swz else (max_rows, inter // MXG)), h_scale.shape
        assert h_scale.is_contiguous() and (not a_swz or cfg.BLOCK_K % 256 == 0)
    assert h.is_contiguous() and w2.is_contiguous()
    dev = h.device
    scatter = combine_buf is not None
    if scatter:
        assert recv_src is not None and heap_bases is not None
        assert combine_buf.shape[1] == H and combine_buf.is_contiguous()
        dst, dst_scale = combine_buf, combine_scale
    else:
        if out is None:
            out = torch.empty((max_rows, H), dtype=torch.bfloat16, device=dev)
        dst, dst_scale = out, out_scale
        recv_src = recv_weight  # unused
        heap_bases = tile_expert  # unused
    if qm == QM_BF16:
        h_scale = w2_scale = recv_weight  # unused
    payload_fp8 = dst.dtype == torch.float8_e4m3fn
    if payload_fp8:
        assert H % PGROUP == 0 and cfg.BLOCK_N % PGROUP == 0
        assert dst_scale is not None and dst_scale.dtype == torch.float32 and dst_scale.is_contiguous()
        assert dst_scale.shape == (dst.shape[0], H // PGROUP)
    else:
        assert dst.dtype == torch.bfloat16
        dst_scale = recv_weight  # unused
    pfmax = float(torch.finfo(torch.float8_e4m3fn).max)
    grid = persistent_grid(cfg.programs_per_cu, dev)
    LAST["kernel"] = _gemm2_kernel[(grid,)](
        h,
        h_scale,
        w2,
        w2_scale,
        tile_expert,
        num_tiles,
        recv_src,
        recv_weight,
        dst,
        dst_scale,
        heap_bases,
        rank,
        H=H,
        I=inter,
        QM=qm,
        SCATTER=scatter,
        PAYLOAD_FP8=payload_fp8,
        PGROUP=PGROUP,
        PFMAX=pfmax,
        PINV_FMAX=float(torch.tensor(1.0 / pfmax, dtype=torch.float32)),
        BLOCK_M=BM,
        BLOCK_N=cfg.BLOCK_N,
        BLOCK_K=cfg.BLOCK_K,
        GROUP_M=cfg.GROUP_M,
        NUM_XCDS=num_xcds(dev),
        SWZ=swz,
        A_SWZ=a_swz,
        num_warps=cfg.num_warps,
        num_stages=cfg.num_stages,
        waves_per_eu=cfg.waves_per_eu,
        matrix_instr_nonkdim=cfg.matrix_instr_nonkdim,
        kpack=cfg.kpack,
    )
    return dst
