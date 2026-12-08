# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""
Grouped GEMM1 + SwiGLU over the padded receive layout of ``CONTRACT.md``.

``h[r] = swiglu(x[r] @ w1[tile_expert[r // BM]].T)`` for every row ``r`` of the first ``num_tiles`` m-tiles.

* ``w1`` is in kernel layout (``common.reference.interleave_gate_up(group=16)``): groups of 16 gate rows
  alternate with 16 up rows. The kernel keeps two accumulators (gate and up) of ``BLOCK_N`` output columns
  each; output column ``c`` reads w1 rows ``(c // 16) * 32 + c % 16`` (gate) and ``+ 16`` (up).
* Persistent: ``grid = programs``; each program walks work ids ``pid, pid + grid, ...`` over
  ``num_tiles * (I // BLOCK_N)`` (``num_tiles`` is read on the device, so the launch is graph-safe and
  needs no host sync). Work ids are remapped so that the ids in flight on one XCD are contiguous, then
  grouped ``GROUP_M`` m-tiles at a time (the m-tiles of one expert reuse the same weight tiles in L2).
* Numerics (``common/reference.py``; the kernel mode ``QM`` is inferred from the dtypes, see :func:`quant_mode`):
  - bf16: bf16 x and w1, fp32 accumulate, h stored bf16.
  - fp8 F1: fp8 x with a per-row scale, fp8 w1 with a per-output-channel scale, fp32 accumulate, scales
    applied in the epilogue; h requantized **per row** to fp8.
  - w4: fp8 x with a per-row scale, MXFP4 w1 (packed e2m1 ``uint8 [E, 2I, H/2]`` + E8M0 ``uint8 [E, 2I, H/32]``,
    same gate/up interleave on rows); ``tl.dot_scaled`` (gfx950: ``v_mfma_scale_f32_*_f8f6f4``, A scale 1.0),
    row scale applied in the epilogue; h requantized per row to fp8 as for fp8 (two passes, below).
  - a8w4: fp8 x with one E8M0 scale per 32 columns (``uint8 [MAX_ROWS, H/32]``), MXFP4 w1; both scales go to the
    MFMA. h is requantized **per 1x32 group inside the epilogue** (FlyDSL's rounding,
    ``common.reference.quant_mxfp8_h``): a group of 32 columns is tile-local, so there is no second pass and no
    bf16 scratch; ``h_scale`` is ``uint8 [MAX_ROWS, I/32]``.

Per-row requantization of h (fp8, w4) needs the amax over all ``I`` columns of a row, which are spread over
``I // BLOCK_N`` programs. Choice: **two passes**. GEMM1 writes h in bf16 to a scratch buffer plus the
partial amax of each (row, n-tile) into ``amax[MAX_ROWS, I // BLOCK_N]`` (plain stores: no atomics, no
memset, graph-replay safe); a small ``quant_h`` kernel reduces the partial amaxes and writes fp8 h and
``h_scale``. Alternatives rejected: one program owning all of I (a 128 x 3072 fp32 accumulator does not
fit); atomic_max into a per-row amax (needs a memset per launch, and still a second pass). Cost: about
``rows * I * (2 + 2 + 1)`` bytes of extra traffic (~0.75 GB at 49k rows, ~0.15 ms). The bf16 rounding of h
before requant adds ~2^-9 relative error, negligible next to the fp8 step. A later option is quantizing in
GEMM2's A load (GEMM2 reads bf16 h and the per-row amax directly).
"""

from dataclasses import dataclass, replace

import torch
import triton
import triton.language as tl
from triton.language.extra.hip import libdevice as hip_libdevice

from .prepare import round_e4m3_rne

BM = 128  # m-tile rows (CONTRACT.md)
GU_GROUP = 16  # gate/up interleave group
MXG = 32  # elements per E8M0 scale
# kernel quant modes (constexpr QM)
QM_BF16, QM_FP8, QM_W4, QM_A8W4 = 0, 1, 2, 3

LAST = {}  # last compiled GEMM kernel (n_regs / n_spills / metadata.shared for benchmarks)


@dataclass(frozen=True)
class Gemm1Config:
    BLOCK_N: int = 128  # output (h) columns per program; reads 2 * BLOCK_N rows of w1
    BLOCK_K: int = 128
    GROUP_M: int = 8
    num_warps: int = 8
    num_stages: int = 2
    programs_per_cu: int = 2
    waves_per_eu: int = 0
    matrix_instr_nonkdim: int = 16
    kpack: int = 1
    FUSED_DOT: bool = True  # one dot over 2 * BLOCK_N interleaved w1 rows (else two dots, gate and up)
    SWIZZLE_SCALE: bool = False  # MXFP4: w1_scale in the gfx950 (CDNA4) preshuffled layout, swizzle_mx_scale()
    PRESHUF: bool = False  # MXFP4: w1 in the MFMA-operand preshuffled layout (preshuffle_w4), loaded without LDS
    FAST_EPI: int = 0  # bits: 1 SwiGLU with native exp / reciprocal, 2 a8w4 h requant with the hardware RNE cast only


# Best of the sweep in bench/bench_grouped_gemm.py (MI355X, DSV4 shape, 49152 rows over 48 experts). MXFP4: BLOCK_K
# 256 with the preshuffled weight scales (vectorized scale reads from LDS) was the step (w4: 2.19 vs 2.74 ms).
DEFAULT_BF16 = Gemm1Config(BLOCK_N=128, BLOCK_K=64, num_stages=3, programs_per_cu=1)
DEFAULT_FP8 = Gemm1Config(BLOCK_N=128, BLOCK_K=128, num_stages=3, programs_per_cu=1, matrix_instr_nonkdim=32)
DEFAULT_W4 = Gemm1Config(BLOCK_N=128, BLOCK_K=256, num_stages=2, programs_per_cu=1, SWIZZLE_SCALE=True)
# a8w4: 4 warps, so the [128, BLOCK_K/32] A-scale tile (1 KiB) is 4 B per thread and takes the async (direct-to-LDS)
# load path; with 8 warps it is 2 B per thread, loaded synchronously through registers (2.36 vs 2.45-2.70 ms).
# PRESHUF (weights straight to registers, no LDS for B) and FAST_EPI 3 (native exp / rcp in SwiGLU, hardware RNE fp8
# cast): 2.29 -> 2.11 ms (MI355X).
DEFAULT_A8W4 = Gemm1Config(
    BLOCK_N=128,
    BLOCK_K=256,
    num_stages=2,
    programs_per_cu=1,
    num_warps=4,
    SWIZZLE_SCALE=True,
    PRESHUF=True,
    FAST_EPI=3,
)


def swizzle_mx_scale(scale: torch.Tensor) -> torch.Tensor:
    """E8M0 weight scales ``[E, N, K/32]`` -> gfx950 preshuffled ``[E, N/32, K]`` (aiter ``shuffle_scale_moe`` for
    gfx950: 32-row stripes, 8 scale columns per 256-byte chunk). The kernels load a ``[BLOCK_N/32, BLOCK_K]`` slab
    and undo it in registers (:func:`unswizzle_mx_scale`), which matches the scaled-MFMA scale layout."""
    E, N, KS = scale.shape
    assert N % 32 == 0 and KS % 8 == 0
    x = scale.reshape(E, N // 32, 2, 16, KS // 8, 2, 4, 1).permute(0, 1, 4, 6, 3, 5, 2, 7)
    return x.reshape(E, N // 32, KS * 32).contiguous()


def preshuffle_w4(w: torch.Tensor) -> torch.Tensor:
    """Packed MXFP4 weights ``[E, N, K/2]`` -> ``[E, N/16, K/2 * 16]``: per 16-row group, the 16-byte K pieces of the 16
    rows are adjacent (``(K/64, 2, 16 rows, 16 B)``), so one wave-wide 16-byte load per lane is exactly the B operand
    of a 16x16x128 scaled MFMA (aiter's ``shuffle_weight`` for the Triton preshuffled-B kernels). GEMM1 then loads the
    weights straight into registers (Triton's LDS bypass for preshuffled dot operands)."""
    E, N, KB = w.shape
    assert N % 16 == 0 and KB % 32 == 0
    x = w.reshape(E, N // 16, 16, KB // 32, 2, 16).permute(0, 1, 3, 4, 2, 5)
    return x.reshape(E, N // 16, KB * 16).contiguous()


@triton.jit
def unswizzle_mx_scale(x, BLOCK_N: tl.constexpr, SCALE_K: tl.constexpr):
    """``[BLOCK_N/32, SCALE_K*32]`` slab of :func:`swizzle_mx_scale` -> ``[BLOCK_N, SCALE_K]`` (aiter
    ``unswizzle_mx_scale_cdna4``)."""
    x = x.reshape(BLOCK_N // 32, SCALE_K // 8, 4, 16, 2, 2, 1)
    x = x.permute(0, 5, 3, 1, 4, 2, 6)
    return x.reshape(BLOCK_N, SCALE_K)


def quant_mode(x_dtype, w_dtype, x_scale=None) -> int:
    """Kernel mode from the operand dtypes: MXFP4 weights are uint8; a8w4 has uint8 (E8M0) activation scales."""
    if w_dtype == torch.uint8:
        return QM_A8W4 if x_scale is not None and x_scale.dtype == torch.uint8 else QM_W4
    return QM_BF16 if x_dtype in (torch.bfloat16, torch.float16) else QM_FP8


def default_config(qm: int) -> Gemm1Config:
    return {QM_BF16: DEFAULT_BF16, QM_FP8: DEFAULT_FP8, QM_W4: DEFAULT_W4, QM_A8W4: DEFAULT_A8W4}[qm]


def fit_config(cfg: Gemm1Config, H: int, inter: int) -> Gemm1Config:
    """Shrink BLOCK_K / BLOCK_N for small shapes (tests): BLOCK_K | H, BLOCK_N | I (drops SWIZZLE_SCALE below
    BLOCK_K 256)."""
    bk, bn = cfg.BLOCK_K, cfg.BLOCK_N
    while H % bk:
        bk //= 2
    while inter % bn:
        bn //= 2
    swz = cfg.SWIZZLE_SCALE and bk % 256 == 0
    pre = cfg.PRESHUF and bk % 64 == 0
    if (bk, bn, swz, pre) == (cfg.BLOCK_K, cfg.BLOCK_N, cfg.SWIZZLE_SCALE, cfg.PRESHUF):
        return cfg
    return replace(cfg, BLOCK_K=bk, BLOCK_N=bn, SWIZZLE_SCALE=swz, PRESHUF=pre)


@triton.jit
def _work_to_tile(w, num_tiles, n_tiles_n, GROUP_M: tl.constexpr):
    """Logical work id -> (m-tile, n-tile), GROUP_M m-tiles at a time, m fastest inside a group.

    The last group holds ``num_tiles % GROUP_M`` m-tiles when that is not 0, so every ``w < num_tiles * n_tiles_n``
    maps to a distinct valid (m, n).
    """
    width = GROUP_M * n_tiles_n
    group = w // width
    first_m = group * GROUP_M
    group_size = tl.minimum(num_tiles - first_m, GROUP_M)
    local = w - group * width
    pid_m = first_m + local % group_size
    pid_n = local // group_size
    return pid_m, pid_n


@triton.jit
def _xcd_remap(it, pid, grid, NUM_XCDS: tl.constexpr):
    """Work id of program ``pid`` at iteration ``it`` such that the ids running on one XCD are contiguous.

    Programs are dispatched round-robin over XCDs (pid % NUM_XCDS); ``grid`` is a multiple of NUM_XCDS.
    """
    per_xcd = grid // NUM_XCDS
    return it * grid + (pid % NUM_XCDS) * per_xcd + pid // NUM_XCDS


@triton.jit
def swizzled_scale_offset(r, c, KS: tl.constexpr):
    """Byte offset of scale (row ``r``, scale column ``c``) of an ``[R, KS]`` E8M0 matrix in the preshuffled layout of
    :func:`swizzle_mx_scale` (``[R/32, KS*32]``; FlyDSL's ``_s1_osd`` layout: ``d0*KS*32 + d3*256 + d5*64 + d2*4 +
    d4*2 + d1``)."""
    return (r // 32) * (KS * 32) + (c // 8) * 256 + (c % 4) * 64 + (r % 16) * 4 + ((c // 4) % 2) * 2 + (r // 16) % 2


@triton.jit
def mx_requant_store(h, rows, cols, out_ptr, out_scale_ptr, scol0, N: tl.constexpr, BLOCK_M: tl.constexpr,
                     BLOCK_N: tl.constexpr, SCALE_SWZ: tl.constexpr, HW_RNE: tl.constexpr = False):  # fmt: skip
    """fp8 + E8M0 per 32 columns of fp32 ``h [BLOCK_M, BLOCK_N]`` (``common.reference.quant_mxfp8_h``, FlyDSL's GEMM1
    epilogue rounding): ``e = max(round_pow2(amax) - 8, 0)``, ``q = fp8_rne(h * 2**(127 - e))``; values stay < 384.
    Stores ``out[rows, cols]`` and the scale of (row, ``scol0 + g``) of the ``[rows, N/32]`` scale matrix, row-major
    or (``SCALE_SWZ``) preshuffled (:func:`swizzled_scale_offset`)."""
    G: tl.constexpr = BLOCK_N // 32
    h3 = tl.reshape(h, (BLOCK_M, G, 32))
    amax = tl.max(tl.abs(h3), axis=2)
    e = ((amax.to(tl.int32, bitcast=True) + 0x400000) & -8388608) >> 23
    e = tl.minimum(tl.maximum(e - 8, 0), 254)
    qs = ((254 - e) << 23).to(tl.float32, bitcast=True)
    q3 = h3 * qs[:, :, None]
    q3 = tl.minimum(tl.maximum(q3, -448.0), 448.0)
    if not HW_RNE:  # gfx950 casts fp32 -> e4m3fn with v_cvt_scalef32_pk_fp8_f32 (RNE): no software rounding needed
        q3 = round_e4m3_rne(q3)
    q = tl.reshape(q3, (BLOCK_M, BLOCK_N)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + rows[:, None] * N + cols[None, :], q)
    scols = scol0 + tl.arange(0, G)
    if SCALE_SWZ:
        soff = swizzled_scale_offset(rows[:, None], scols[None, :], N // 32)
    else:
        soff = rows[:, None] * (N // 32) + scols[None, :]
    tl.store(out_scale_ptr + soff, e.to(tl.uint8))


def h_scale_swizzled(inter: int) -> bool:
    """a8w4: GEMM1 writes h's E8M0 scales preshuffled (GEMM2's A scale, loaded like the weight scales) when the
    32-column groups of a row fill 256-column chunks (``I % 256 == 0``); row-major otherwise (small test shapes)."""
    return inter % 256 == 0


def unswizzle_act_scale(scale: torch.Tensor, cols: int) -> torch.Tensor:
    """Host inverse of the preshuffled ``[R/32, KS*32]`` layout -> row-major ``[R, KS]`` (tests, checks)."""
    r32, n = scale.shape
    KS = cols
    x = scale.reshape(r32, KS // 8, 4, 16, 2, 2, 1).permute(0, 5, 3, 1, 4, 2, 6)
    return x.reshape(r32 * 32, KS).contiguous()


@triton.jit
def gemm1_tile(
    x_ptr,
    x_scale_ptr,
    w1_ptr,
    w1_scale_ptr,
    h_ptr,
    amax_ptr,
    expert,
    pid_m,
    pid_n,
    H: tl.constexpr,
    I: tl.constexpr,
    limit,
    QM: tl.constexpr,
    CLAMP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    FUSED_DOT: tl.constexpr,
    SWZ: tl.constexpr = False,
    PRESHUF: tl.constexpr = False,
    FAST_EPI: tl.constexpr = 0,
):
    """One (m-tile, n-tile) of GEMM1 + SwiGLU for local expert ``expert`` (shared with kernels/stage1_fused.py).

    ``QM`` (module docstring): 0 bf16, 1 fp8, 2 w4, 3 a8w4. ``h_ptr`` / ``amax_ptr``: bf16 h and nothing (bf16), bf16
    scratch h and partial amaxes (fp8, w4), fp8 h and its E8M0 scales (a8w4; preshuffled ``[MAX_ROWS/32, I]`` if
    ``I % 256 == 0``, else ``[MAX_ROWS, I/32]``, see :func:`h_scale_swizzled`).
    """
    n_tiles_n: tl.constexpr = I // BLOCK_N
    offs_bm = tl.arange(0, BLOCK_M)
    offs_bn = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    # w1 row of output column c (gate); up is +GU_GROUP.
    w_row_g = (offs_bn // 16) * 32 + offs_bn % 16
    expert = expert.to(tl.int64)
    row0 = pid_m.to(tl.int64) * BLOCK_M
    rows = row0 + offs_bm
    col0 = pid_n * BLOCK_N
    wrow_g = expert * (2 * I) + (col0 // 16) * 32 + w_row_g  # [BLOCK_N]
    # x and x_scale may be views of the > 2 GB symmetric heap (fused stage1). The AMD backend only canonicalizes pointer
    # arguments specialized as < 2 GB (tt.pointer_range=32), so loop-carried pointer tensors into the heap stay global
    # loads: for the async copies to LDS, global_load_lds with a ds_bpermute address shuffle and an exec-masked branch
    # per instruction (+30 VGPRs). a8w4 GEMM1 alone: 2.29 -> 2.62 ms with x in a 3 GiB buffer. Addressing every K step
    # as splat(64-bit scalar tile base) + int32 offsets of known small range lets ConvertToBufferOps use buffer loads
    # (2.31 ms). w4 keeps the loop-carried pointers: with buffer loads for A its EP8 fused stage1 was ~0.15 ms slower
    # (its GEMM alone unchanged; it slowed only next to the producer copies).
    x_tile = x_ptr + row0 * H
    xs_tile = x_scale_ptr + row0 * (H // 32 if QM == 3 else 1)
    a_offs = offs_bm[:, None] * H + offs_k[None, :]
    if QM >= 2:
        tl.static_assert(FUSED_DOT, "MXFP4 GEMM1 needs FUSED_DOT")
        # MXFP4 w1: rows 2*col0 .. 2*col0 + 2*BLOCK_N (gate/up groups of 16), packed e2m1 along K + E8M0 per 32
        offs_b2 = tl.arange(0, 2 * BLOCK_N)
        wrow = expert * (2 * I) + 2 * col0 + offs_b2
        offs_kp = tl.arange(0, BLOCK_K // 2)
        offs_ks = tl.arange(0, BLOCK_K // 32)
        if PRESHUF:  # [2 * BLOCK_N / 16, BLOCK_K / 2 * 16]: 16-row groups, K-step slab contiguous per group
            grp = (expert * (2 * I) + 2 * col0) // 16 + tl.arange(0, 2 * BLOCK_N // 16)
            b_ptrs = w1_ptr + grp[:, None] * (H // 2 * 16) + tl.arange(0, BLOCK_K // 2 * 16)[None, :]
            B_STEP: tl.constexpr = BLOCK_K // 2 * 16
        else:
            b_ptrs = w1_ptr + wrow[None, :] * (H // 2) + offs_kp[:, None]  # [BLOCK_K / 2, 2 * BLOCK_N]
            B_STEP: tl.constexpr = BLOCK_K // 2
        if SWZ:  # [2 * BLOCK_N / 32, BLOCK_K] slab of the preshuffled scales (row = 32 w1 rows, H bytes)
            srow = expert * (2 * I // 32) + (2 * col0) // 32 + tl.arange(0, 2 * BLOCK_N // 32)
            bs_ptrs = w1_scale_ptr + srow[:, None] * H + offs_k[None, :]
            BS_STEP: tl.constexpr = BLOCK_K
        else:
            bs_ptrs = w1_scale_ptr + wrow[:, None] * (H // 32) + offs_ks[None, :]  # [2 * BLOCK_N, BLOCK_K / 32]
            BS_STEP: tl.constexpr = BLOCK_K // 32
        as_offs = offs_bm[:, None] * (H // 32) + offs_ks[None, :]  # a8w4: [BLOCK_M, BLOCK_K / 32]
        a_ptrs = x_ptr + rows[:, None] * H + offs_k[None, :]  # w4
        acc = tl.zeros((BLOCK_M, 2 * BLOCK_N), dtype=tl.float32)
        for k in range(0, H // BLOCK_K):
            if QM == 3:
                a = tl.load(x_tile + k * BLOCK_K + a_offs)
            else:
                a = tl.load(a_ptrs)
                a_ptrs += BLOCK_K
            b = tl.load(b_ptrs)
            if PRESHUF:
                b = b.reshape(2 * BLOCK_N // 16, BLOCK_K // 64, 2, 16, 16).permute(0, 3, 1, 2, 4)
                b = b.reshape(2 * BLOCK_N, BLOCK_K // 2).trans(1, 0)
            bs = tl.load(bs_ptrs)
            if SWZ:
                bs = unswizzle_mx_scale(bs, 2 * BLOCK_N, BLOCK_K // 32)
            if QM == 3:
                xs_k = tl.load(xs_tile + k * (BLOCK_K // 32) + as_offs)
                acc = tl.dot_scaled(a, xs_k, "e4m3", b, bs, "e2m1", acc, fast_math=True)
            else:
                acc = tl.dot_scaled(a, None, "e4m3", b, bs, "e2m1", acc, fast_math=True)
            b_ptrs += B_STEP
            bs_ptrs += BS_STEP
        if QM == 2:
            xs = tl.load(x_scale_ptr + rows)
            acc = acc * xs[:, None]
        acc4 = tl.reshape(acc, (BLOCK_M, BLOCK_N // 16, 2, 16))
        acc_g, acc_u = tl.split(tl.permute(acc4, (0, 1, 3, 2)))
        acc_g = tl.reshape(acc_g, (BLOCK_M, BLOCK_N))
        acc_u = tl.reshape(acc_u, (BLOCK_M, BLOCK_N))
    elif FUSED_DOT:
        # rows 2*col0 .. 2*col0 + 2*BLOCK_N of the interleaved w1: gate/up groups of 16
        offs_b2 = tl.arange(0, 2 * BLOCK_N)
        wrow = expert * (2 * I) + 2 * col0 + offs_b2
        b_ptrs = w1_ptr + wrow[None, :] * H + offs_k[:, None]
        acc = tl.zeros((BLOCK_M, 2 * BLOCK_N), dtype=tl.float32)
        for k in range(0, H // BLOCK_K):
            a = tl.load(x_tile + k * BLOCK_K + a_offs)
            b = tl.load(b_ptrs)
            acc = tl.dot(a, b, acc)
            b_ptrs += BLOCK_K
        if QM == 1:
            xs = tl.load(xs_tile + offs_bm)
            ws = tl.load(w1_scale_ptr + wrow)
            acc = acc * xs[:, None] * ws[None, :]
        acc4 = tl.reshape(acc, (BLOCK_M, BLOCK_N // 16, 2, 16))
        acc_g, acc_u = tl.split(tl.permute(acc4, (0, 1, 3, 2)))
        acc_g = tl.reshape(acc_g, (BLOCK_M, BLOCK_N))
        acc_u = tl.reshape(acc_u, (BLOCK_M, BLOCK_N))
    else:
        bg_ptrs = w1_ptr + wrow_g[None, :] * H + offs_k[:, None]
        bu_ptrs = bg_ptrs + 16 * H
        acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, H // BLOCK_K):
            a = tl.load(x_tile + k * BLOCK_K + a_offs)
            bg = tl.load(bg_ptrs)
            bu = tl.load(bu_ptrs)
            acc_g = tl.dot(a, bg, acc_g)
            acc_u = tl.dot(a, bu, acc_u)
            bg_ptrs += BLOCK_K
            bu_ptrs += BLOCK_K
        if QM == 1:
            xs = tl.load(xs_tile + offs_bm)
            wsg = tl.load(w1_scale_ptr + wrow_g)
            wsu = tl.load(w1_scale_ptr + wrow_g + 16)
            acc_g = acc_g * xs[:, None] * wsg[None, :]
            acc_u = acc_u * xs[:, None] * wsu[None, :]
    if CLAMP:
        acc_g = tl.minimum(acc_g, limit)
        acc_u = tl.minimum(tl.maximum(acc_u, -limit), limit)
    if FAST_EPI & 1:  # silu(g) * u = g * u / (1 + exp(-g)) with v_exp / v_rcp (no IEEE division)
        h = hip_libdevice.fast_dividef(acc_g * acc_u, 1.0 + hip_libdevice.fast_expf(-acc_g))
    else:
        h = acc_g * tl.sigmoid(acc_g) * acc_u

    cols = col0 + offs_bn
    if QM == 3:
        mx_requant_store(
            h,
            rows,
            cols,
            h_ptr,
            amax_ptr,
            pid_n * (BLOCK_N // 32),
            I,
            BLOCK_M,
            BLOCK_N,
            I % 256 == 0,
            (FAST_EPI & 2) != 0,
        )
    else:
        h_out = h.to(h_ptr.dtype.element_ty)
        tl.store(h_ptr + rows[:, None] * I + cols[None, :], h_out)
        if QM == 1 or QM == 2:
            # amax of what quant_h will read (the bf16-rounded h)
            amax = tl.max(tl.abs(h_out.to(tl.float32)), axis=1)
            tl.store(amax_ptr + rows * n_tiles_n + pid_n, amax)


@triton.jit
def _gemm1_kernel(
    x_ptr,
    x_scale_ptr,
    w1_ptr,
    w1_scale_ptr,
    tile_expert_ptr,
    num_tiles_ptr,
    h_ptr,  # bf16 [MAX_ROWS, I]: h (bf16) or the scratch h (fp8, w4); fp8 h (a8w4)
    amax_ptr,  # fp32 [MAX_ROWS, I // BLOCK_N] (fp8, w4); uint8 h_scale [MAX_ROWS, I // 32] (a8w4)
    H: tl.constexpr,
    I: tl.constexpr,
    limit,
    QM: tl.constexpr,
    CLAMP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    FUSED_DOT: tl.constexpr,
    SWZ: tl.constexpr,
    PRESHUF: tl.constexpr = False,
    FAST_EPI: tl.constexpr = 0,
):
    pid = tl.program_id(0)
    grid = tl.num_programs(0)
    n_tiles_n: tl.constexpr = I // BLOCK_N
    num_tiles = tl.load(num_tiles_ptr)
    total = num_tiles * n_tiles_n
    n_iter = tl.cdiv(total, grid)

    for it in range(0, n_iter):
        w = _xcd_remap(it, pid, grid, NUM_XCDS)
        if w < total:
            pid_m, pid_n = _work_to_tile(w, num_tiles, n_tiles_n, GROUP_M)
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


@triton.jit
def _quant_h_kernel(
    h_tmp_ptr,
    amax_ptr,
    num_tiles_ptr,
    h_ptr,
    h_scale_ptr,
    I: tl.constexpr,
    N_PART: tl.constexpr,
    N_PART_P2: tl.constexpr,
    FP8_MAX: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    """Per-row fp8 requant of h: scale = max(amax, 1e-12) / FP8_MAX, q = clamp(h / scale)."""
    pid = tl.program_id(0)
    grid = tl.num_programs(0)
    n_rows = tl.load(num_tiles_ptr) * 128
    offs_r = tl.arange(0, ROWS)
    offs_p = tl.arange(0, N_PART_P2)
    offs_i = tl.arange(0, BLOCK_I)
    for r0 in range(pid * ROWS, n_rows, grid * ROWS):
        rows = (r0 + offs_r).to(tl.int64)
        part = tl.load(amax_ptr + rows[:, None] * N_PART + offs_p[None, :], mask=offs_p[None, :] < N_PART, other=0.0)
        amax = tl.maximum(tl.max(part, axis=1), 1e-12)
        scale = amax / FP8_MAX
        inv = 1.0 / scale
        tl.store(h_scale_ptr + rows, scale)
        for i0 in range(0, I, BLOCK_I):
            cols = i0 + offs_i
            v = tl.load(h_tmp_ptr + rows[:, None] * I + cols[None, :]).to(tl.float32)
            q = tl.minimum(tl.maximum(v * inv[:, None], -FP8_MAX), FP8_MAX)
            tl.store(h_ptr + rows[:, None] * I + cols[None, :], q.to(h_ptr.dtype.element_ty))


def num_cus(device=None) -> int:
    return torch.cuda.get_device_properties(device or torch.cuda.current_device()).multi_processor_count


def num_xcds(device=None) -> int:
    arch = torch.cuda.get_device_properties(device or torch.cuda.current_device()).gcnArchName
    return 8 if arch.startswith(("gfx942", "gfx950")) else 1


def persistent_grid(programs_per_cu: int, device=None) -> int:
    g = num_cus(device) * programs_per_cu
    x = num_xcds(device)
    return max(x, g // x * x)


class Gemm1Workspace:
    """Scratch for the fp8 path (bf16 h and partial amax). Reuse across calls / graph replays."""

    def __init__(self, max_rows: int, inter: int, block_n: int, device):
        self.h_tmp = torch.empty((max_rows, inter), dtype=torch.bfloat16, device=device)
        self.amax = torch.empty((max_rows, inter // block_n), dtype=torch.float32, device=device)


def gemm1(
    x,
    x_scale,
    w1,
    w1_scale,
    tile_expert,
    num_tiles,
    swiglu_limit: float,
    *,
    h=None,
    h_scale=None,
    workspace: Gemm1Workspace | None = None,
    config: Gemm1Config | None = None,
):
    """Grouped GEMM1 + SwiGLU (+ fp8 requant). See module docstring and CONTRACT.md.

    Args:
        x: [MAX_ROWS, H] bf16 or fp8. x_scale: [MAX_ROWS] fp32 (fp8, w4), uint8 E8M0 [MAX_ROWS, H/32] (a8w4),
            ignored for bf16.
        w1: [E_loc, 2I, H] in interleave_gate_up(16) layout, bf16 or fp8; or MXFP4 packed uint8 [E_loc, 2I, H/2]
            (``config.PRESHUF``: :func:`preshuffle_w4` of it, [E_loc, 2I/16, H/2 * 16]).
        w1_scale: [E_loc, 2I] fp32 (fp8) or uint8 E8M0 [E_loc, 2I, H/32] (MXFP4), same row interleave; with
            ``config.SWIZZLE_SCALE`` the preshuffled ``[E_loc, 2I/32, H]`` (:func:`swizzle_mx_scale`).
        tile_expert: [MAX_TILES] int32. num_tiles: [1] int32 (device).
        h, h_scale: optional outputs ([MAX_ROWS, I] bf16 or fp8; h_scale [MAX_ROWS] fp32 for fp8 / w4,
            uint8 E8M0 for a8w4: preshuffled [MAX_ROWS/32, I] if ``h_scale_swizzled(I)``, else [MAX_ROWS, I/32]).
    Returns:
        (h, h_scale) -- h_scale is None for bf16.
    """
    max_rows, H = x.shape
    E_loc, N2, Hw = w1.shape
    qm = quant_mode(x.dtype, w1.dtype, x_scale)
    mx = qm >= QM_W4
    pre = mx and Hw == H * 8  # preshuffle_w4 layout [E, N/16, K/2 * 16]
    if pre:
        N2, Hw = N2 * 16, Hw // 16
    inter = N2 // 2
    assert (Hw * 2 if mx else Hw) == H and max_rows % BM == 0
    cfg = config or fit_config(default_config(qm), H, inter)
    if config is None and mx:  # default config: follow the layout of the given weights and scales
        cfg = replace(cfg, SWIZZLE_SCALE=w1_scale.shape[1] == N2 // 32, PRESHUF=pre)
    assert cfg.PRESHUF == pre, "w1 layout (preshuffle_w4) and config.PRESHUF disagree"
    assert inter % cfg.BLOCK_N == 0 and cfg.BLOCK_N % GU_GROUP == 0 and H % cfg.BLOCK_K == 0
    assert w1.dtype == x.dtype or (mx and x.dtype == torch.float8_e4m3fn)
    assert x.is_contiguous() and w1.is_contiguous()
    dev = x.device
    swz = mx and cfg.SWIZZLE_SCALE
    if mx:
        assert w1_scale.dtype == torch.uint8 and w1_scale.is_contiguous()
        assert w1_scale.shape == ((E_loc, N2 // 32, H) if swz else (E_loc, N2, H // MXG)), (w1_scale.shape, swz)
        assert not swz or cfg.BLOCK_K % 256 == 0
    if qm == QM_A8W4:
        assert cfg.BLOCK_K % MXG == 0 and cfg.BLOCK_N % MXG == 0
        assert x_scale.shape == (max_rows, H // MXG)
        if h is None:
            h = torch.empty((max_rows, inter), dtype=x.dtype, device=dev)
        hs_shape = (max_rows // 32, inter) if h_scale_swizzled(inter) else (max_rows, inter // MXG)
        if h_scale is None:
            h_scale = torch.empty(hs_shape, dtype=torch.uint8, device=dev)
        assert h_scale.dtype == torch.uint8 and h_scale.shape == hs_shape and h_scale.is_contiguous()
        h_out, amax = h, h_scale
    elif qm in (QM_FP8, QM_W4):
        assert x_scale is not None and w1_scale is not None
        if workspace is None:
            workspace = Gemm1Workspace(max_rows, inter, cfg.BLOCK_N, dev)
        if h is None:
            h = torch.empty((max_rows, inter), dtype=x.dtype, device=dev)
        if h_scale is None:
            h_scale = torch.empty((max_rows,), dtype=torch.float32, device=dev)
        h_out, amax = workspace.h_tmp, workspace.amax
        assert amax.shape[1] == inter // cfg.BLOCK_N
    else:
        if h is None:
            h = torch.empty((max_rows, inter), dtype=torch.bfloat16, device=dev)
        h_out, amax = h, h
        x_scale = w1_scale = x  # unused
    grid = persistent_grid(cfg.programs_per_cu, dev)
    LAST["kernel"] = _gemm1_kernel[(grid,)](
        x,
        x_scale,
        w1,
        w1_scale,
        tile_expert,
        num_tiles,
        h_out,
        amax,
        H=H,
        I=inter,
        limit=float(swiglu_limit),
        QM=qm,
        CLAMP=swiglu_limit > 0,
        BLOCK_M=BM,
        BLOCK_N=cfg.BLOCK_N,
        BLOCK_K=cfg.BLOCK_K,
        GROUP_M=cfg.GROUP_M,
        NUM_XCDS=num_xcds(dev),
        FUSED_DOT=cfg.FUSED_DOT,
        SWZ=swz,
        PRESHUF=cfg.PRESHUF,
        FAST_EPI=cfg.FAST_EPI,
        num_warps=cfg.num_warps,
        num_stages=cfg.num_stages,
        waves_per_eu=cfg.waves_per_eu,
        matrix_instr_nonkdim=cfg.matrix_instr_nonkdim,
        kpack=cfg.kpack,
    )
    if qm in (QM_FP8, QM_W4):
        quant_h(workspace, num_tiles, h, h_scale)
    return h, (None if qm == QM_BF16 else h_scale)


def quant_h(workspace: Gemm1Workspace, num_tiles, h, h_scale):
    """Second pass of the fp8 path: per-row requant of the bf16 scratch h into fp8 ``h`` and ``h_scale``."""
    max_rows, inter = workspace.h_tmp.shape
    n_part = workspace.amax.shape[1]
    _quant_h_kernel[(num_cus(h.device) * 4,)](
        workspace.h_tmp,
        workspace.amax,
        num_tiles,
        h,
        h_scale,
        I=inter,
        N_PART=n_part,
        N_PART_P2=triton.next_power_of_2(n_part),
        FP8_MAX=float(torch.finfo(h.dtype).max),
        ROWS=16,
        BLOCK_I=min(inter, 512),
        num_warps=4,
    )


def layout_from_counts(counts, device, max_rows: int | None = None):
    """Padded receive layout (CONTRACT.md) for given rows per local expert; for tests and benchmarks.

    Returns ``(tile_expert [MAX_TILES] int32, num_tiles [1] int32, row_expert [MAX_ROWS] int64 (-1 = pad),
    max_rows)``. Expert segments start at multiples of BM; ``tile_expert`` is -1 past the last tile.
    """
    tiles = [(c + BM - 1) // BM for c in counts]
    n_tiles = sum(tiles)
    if max_rows is None:
        max_rows = max(n_tiles, 1) * BM
    max_tiles = max_rows // BM
    assert n_tiles <= max_tiles
    tile_expert = torch.full((max_tiles,), -1, dtype=torch.int32)
    row_expert = torch.full((max_rows,), -1, dtype=torch.int64)
    t = 0
    for e, (c, nt) in enumerate(zip(counts, tiles)):
        tile_expert[t : t + nt] = e
        row_expert[t * BM : t * BM + c] = e
        t += nt
    num_tiles = torch.tensor([n_tiles], dtype=torch.int32)
    return tile_expert.to(device), num_tiles.to(device), row_expert.to(device), max_rows
