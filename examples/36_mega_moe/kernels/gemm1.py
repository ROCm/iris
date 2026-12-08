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
* Numerics (``common/reference.py``):
  - bf16: bf16 x and w1, fp32 accumulate, h stored bf16.
  - fp8 F1: fp8 x with a per-row scale, fp8 w1 with a per-output-channel scale, fp32 accumulate, scales
    applied in the epilogue; h requantized **per row** to fp8.

Per-row requantization of h (fp8) needs the amax over all ``I`` columns of a row, which are spread over
``I // BLOCK_N`` programs. Choice: **two passes**. GEMM1 writes h in bf16 to a scratch buffer plus the
partial amax of each (row, n-tile) into ``amax[MAX_ROWS, I // BLOCK_N]`` (plain stores: no atomics, no
memset, graph-replay safe); a small ``quant_h`` kernel reduces the partial amaxes and writes fp8 h and
``h_scale``. Alternatives rejected: one program owning all of I (a 128 x 3072 fp32 accumulator does not
fit); atomic_max into a per-row amax (needs a memset per launch, and still a second pass). Cost: about
``rows * I * (2 + 2 + 1)`` bytes of extra traffic (~0.75 GB at 49k rows, ~0.15 ms). The bf16 rounding of h
before requant adds ~2^-9 relative error, negligible next to the fp8 step. A later option is quantizing in
GEMM2's A load (GEMM2 reads bf16 h and the per-row amax directly).
"""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

BM = 128  # m-tile rows (CONTRACT.md)
GU_GROUP = 16  # gate/up interleave group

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


# Best of the sweep in bench/bench_grouped_gemm.py (MI355X, DSV4 shape, 49152 rows over 48 experts).
DEFAULT_BF16 = Gemm1Config(BLOCK_N=128, BLOCK_K=64, num_stages=3, programs_per_cu=1)
DEFAULT_FP8 = Gemm1Config(BLOCK_N=128, BLOCK_K=128, num_stages=3, programs_per_cu=1, matrix_instr_nonkdim=32)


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
    FP8: tl.constexpr,
    CLAMP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    FUSED_DOT: tl.constexpr,
):
    """One (m-tile, n-tile) of GEMM1 + SwiGLU for local expert ``expert`` (shared with kernels/stage1_fused.py)."""
    n_tiles_n: tl.constexpr = I // BLOCK_N
    offs_bm = tl.arange(0, BLOCK_M)
    offs_bn = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    # w1 row of output column c (gate); up is +GU_GROUP.
    w_row_g = (offs_bn // 16) * 32 + offs_bn % 16
    expert = expert.to(tl.int64)
    rows = pid_m.to(tl.int64) * BLOCK_M + offs_bm
    col0 = pid_n * BLOCK_N
    wrow_g = expert * (2 * I) + (col0 // 16) * 32 + w_row_g  # [BLOCK_N]

    a_ptrs = x_ptr + rows[:, None] * H + offs_k[None, :]
    if FUSED_DOT:
        # rows 2*col0 .. 2*col0 + 2*BLOCK_N of the interleaved w1: gate/up groups of 16
        offs_b2 = tl.arange(0, 2 * BLOCK_N)
        wrow = expert * (2 * I) + 2 * col0 + offs_b2
        b_ptrs = w1_ptr + wrow[None, :] * H + offs_k[:, None]
        acc = tl.zeros((BLOCK_M, 2 * BLOCK_N), dtype=tl.float32)
        for _k in range(0, H // BLOCK_K):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            acc = tl.dot(a, b, acc)
            a_ptrs += BLOCK_K
            b_ptrs += BLOCK_K
        if FP8:
            xs = tl.load(x_scale_ptr + rows)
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
        for _k in range(0, H // BLOCK_K):
            a = tl.load(a_ptrs)
            bg = tl.load(bg_ptrs)
            bu = tl.load(bu_ptrs)
            acc_g = tl.dot(a, bg, acc_g)
            acc_u = tl.dot(a, bu, acc_u)
            a_ptrs += BLOCK_K
            bg_ptrs += BLOCK_K
            bu_ptrs += BLOCK_K
        if FP8:
            xs = tl.load(x_scale_ptr + rows)
            wsg = tl.load(w1_scale_ptr + wrow_g)
            wsu = tl.load(w1_scale_ptr + wrow_g + 16)
            acc_g = acc_g * xs[:, None] * wsg[None, :]
            acc_u = acc_u * xs[:, None] * wsu[None, :]
    if CLAMP:
        acc_g = tl.minimum(acc_g, limit)
        acc_u = tl.minimum(tl.maximum(acc_u, -limit), limit)
    h = acc_g * tl.sigmoid(acc_g) * acc_u

    cols = col0 + offs_bn
    h_out = h.to(h_ptr.dtype.element_ty)
    tl.store(h_ptr + rows[:, None] * I + cols[None, :], h_out)
    if FP8:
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
    h_ptr,  # bf16 [MAX_ROWS, I]: h (bf16) or the scratch h (fp8)
    amax_ptr,  # fp32 [MAX_ROWS, I // BLOCK_N] (fp8 only)
    H: tl.constexpr,
    I: tl.constexpr,
    limit,
    FP8: tl.constexpr,
    CLAMP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    FUSED_DOT: tl.constexpr,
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
                FP8,
                CLAMP,
                BLOCK_M,
                BLOCK_N,
                BLOCK_K,
                FUSED_DOT,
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
    """Grouped GEMM1 + SwiGLU (+ per-row fp8 requant). See module docstring and CONTRACT.md.

    Args:
        x: [MAX_ROWS, H] bf16 or fp8. x_scale: [MAX_ROWS] fp32 (fp8 only; ignored for bf16).
        w1: [E_loc, 2I, H] in interleave_gate_up(16) layout, bf16 or fp8. w1_scale: [E_loc, 2I] fp32 (fp8).
        tile_expert: [MAX_TILES] int32. num_tiles: [1] int32 (device).
        h, h_scale: optional outputs ([MAX_ROWS, I] bf16 or fp8; [MAX_ROWS] fp32 for fp8).
    Returns:
        (h, h_scale) -- h_scale is None for bf16.
    """
    max_rows, H = x.shape
    E_loc, N2, Hw = w1.shape
    inter = N2 // 2
    assert Hw == H and max_rows % BM == 0
    fp8 = x.dtype not in (torch.bfloat16, torch.float16)
    cfg = config or (DEFAULT_FP8 if fp8 else DEFAULT_BF16)
    assert inter % cfg.BLOCK_N == 0 and cfg.BLOCK_N % GU_GROUP == 0 and H % cfg.BLOCK_K == 0
    assert w1.dtype == x.dtype
    assert x.is_contiguous() and w1.is_contiguous()
    dev = x.device
    if fp8:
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
        FP8=fp8,
        CLAMP=swiglu_limit > 0,
        BLOCK_M=BM,
        BLOCK_N=cfg.BLOCK_N,
        BLOCK_K=cfg.BLOCK_K,
        GROUP_M=cfg.GROUP_M,
        NUM_XCDS=num_xcds(dev),
        FUSED_DOT=cfg.FUSED_DOT,
        num_warps=cfg.num_warps,
        num_stages=cfg.num_stages,
        waves_per_eu=cfg.waves_per_eu,
        matrix_instr_nonkdim=cfg.matrix_instr_nonkdim,
        kpack=cfg.kpack,
    )
    if not fp8:
        return h, None
    quant_h(workspace, num_tiles, h, h_scale)
    return h, h_scale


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
