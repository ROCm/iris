#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""Grouped GEMM1 (+SwiGLU) and GEMM2 (+weight, peer scatter) of the MegaMoE example vs the torch reference."""

import gc
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

import iris

PROJECT_ROOT = Path(__file__).resolve()
while not (PROJECT_ROOT / "tests").is_dir() or not (PROJECT_ROOT / "examples").is_dir():
    if PROJECT_ROOT == PROJECT_ROOT.parent:
        raise FileNotFoundError("Could not find project root")
    PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "examples" / "36_mega_moe"))

from common import reference as ref  # noqa: E402
from common.routing import SMALL, MoEShape  # noqa: E402
from kernels.gemm1 import BM, gemm1, layout_from_counts  # noqa: E402
from kernels.gemm2 import gemm2  # noqa: E402

MEDIUM = MoEShape(hidden=1024, inter=512, experts=8, topk=6, swiglu_limit=10.0)
WIDE = MoEShape(hidden=7168, inter=3072, experts=8, topk=6, swiglu_limit=10.0)  # DSV4 row width
# Rows per local expert: empty experts, a single row, exactly one tile, one-past, several tiles.
COUNTS = {
    "small": (SMALL, [0, 1, 127, 128, 129, 300, 0, 50]),
    "medium": (MEDIUM, [200, 0, 513, 64]),
}


def _device():
    return torch.device(f"cuda:{torch.cuda.current_device()}")


class Case:
    """Inputs of one grouped-GEMM test in the CONTRACT.md receive layout (single GPU)."""

    def __init__(self, shape, counts, numerics, seed=0, extra_tiles=2):
        dev = _device()
        self.shape, self.counts, self.numerics = shape, counts, numerics
        n_tiles = sum((c + BM - 1) // BM for c in counts)
        self.tile_expert, self.num_tiles, self.row_expert, self.max_rows = layout_from_counts(
            counts, dev, max_rows=(n_tiles + extra_tiles) * BM
        )
        g = torch.Generator(device=dev).manual_seed(seed)
        x = torch.randn((self.max_rows, shape.hidden), generator=g, device=dev).to(torch.bfloat16)
        self.weight = torch.rand((self.max_rows,), generator=g, device=dev)
        self.weight[self.row_expert < 0] = 0.0
        fp8 = ref.fp8_dtype(dev) if numerics == "fp8" else None
        self.w = ref.make_expert_weights(range(len(counts)), shape, device=dev, fp8=fp8)
        if fp8 is None:
            self.x, self.x_scale = x, None
            self.w1k, self.w1k_scale = ref.interleave_gate_up(self.w.w1), None
            self.w2k, self.w2k_scale = self.w.w2.contiguous(), None
        else:
            self.x, self.x_scale = ref.quant_fp8_rowwise(x, fp8)
            self.w1k = ref.interleave_gate_up(self.w.w1_q.view(torch.uint8)).view(fp8)
            self.w1k_scale = ref.interleave_gate_up(self.w.w1_scale.unsqueeze(-1)).squeeze(-1).contiguous()
            self.w2k, self.w2k_scale = self.w.w2_q.contiguous(), self.w.w2_scale.contiguous()

    def expected(self):
        """Per valid row: (h fp32, weighted y fp32) from common.reference."""
        h_ref = torch.zeros((self.max_rows, self.shape.inter), device=self.x.device)
        y_ref = torch.zeros((self.max_rows, self.shape.hidden), device=self.x.device)
        for e in range(len(self.counts)):
            idx = (self.row_expert == e).nonzero().squeeze(1)
            if idx.numel() == 0:
                continue
            rows = self.x[idx]
            if self.numerics == "fp8":
                a = ref.dequant_fp8_rowwise(rows, self.x_scale[idx])
                g1 = a @ ref.dequant_fp8_rowwise(self.w.w1_q[e], self.w.w1_scale[e]).T
                y = ref.expert_forward(rows, self.w, e, self.shape, "fp8", row_scale=self.x_scale[idx])
            else:
                g1 = rows.float() @ self.w.w1[e].float().T
                y = ref.expert_forward(rows, self.w, e, self.shape, "bf16")
            h_ref[idx] = ref.swiglu(g1, self.shape.inter, self.shape.swiglu_limit)
            y_ref[idx] = y * self.weight[idx, None]
        return h_ref, y_ref


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-30)).item()


@pytest.mark.parametrize("numerics", ["bf16", "fp8"])
@pytest.mark.parametrize("case", list(COUNTS))
def test_gemm1_gemm2_local(case, numerics):
    shape, counts = COUNTS[case]
    c = Case(shape, counts, numerics)
    h, h_scale = gemm1(c.x, c.x_scale, c.w1k, c.w1k_scale, c.tile_expert, c.num_tiles, shape.swiglu_limit)
    out = torch.full((c.max_rows, shape.hidden), float("nan"), dtype=torch.bfloat16, device=c.x.device)
    gemm2(h, h_scale, c.w2k, c.w2k_scale, c.tile_expert, c.num_tiles, c.weight, out=out)
    torch.cuda.synchronize()
    h_ref, y_ref = c.expected()
    valid = c.row_expert >= 0
    h_got = ref.dequant_fp8_rowwise(h, h_scale) if numerics == "fp8" else h.float()
    tol_h, tol_y = (1e-2, 1e-2) if numerics == "bf16" else (6e-2, 3e-2)
    assert _rel(h_got[valid], h_ref[valid]) < tol_h
    # y vs the reference expert_forward (which itself requantizes h for fp8)
    assert _rel(out[valid], y_ref[valid]) < tol_y
    n_valid_rows = int(c.num_tiles.item()) * BM
    # pad rows inside valid tiles: weight 0 -> exactly zero; rows past num_tiles untouched
    pad = (~valid).nonzero().squeeze(1)
    pad_in = pad[pad < n_valid_rows]
    assert bool((out[pad_in] == 0).all())
    assert bool(out[n_valid_rows:].isnan().all())


def test_gemm1_all_empty():
    c = Case(SMALL, [0, 0, 0], "bf16")
    h = torch.full((c.max_rows, SMALL.inter), 7.0, dtype=torch.bfloat16, device=c.x.device)
    gemm1(c.x, None, c.w1k, None, c.tile_expert, c.num_tiles, SMALL.swiglu_limit, h=h)
    torch.cuda.synchronize()
    assert bool((h == 7.0).all())


# --------------------------------------------------------------------------- multi-rank scatter


@pytest.fixture
def shmem():
    if not dist.is_initialized() or dist.get_world_size() < 2:
        pytest.skip("needs torch.distributed with >= 2 ranks")
    ctx = iris.iris(1 << 30)
    try:
        yield ctx
    finally:
        ctx.barrier()
        del ctx
        gc.collect()


@pytest.mark.parametrize("numerics", ["bf16", "fp8"])
@pytest.mark.parametrize("shape", [SMALL, WIDE], ids=["small", "wide"])
def test_gemm2_scatter(shmem, numerics, shape):
    """Each rank scatters its rows to (src rank, slot) on every rank; compare with the local-mode rows."""
    rank, world = shmem.get_rank(), shmem.get_num_ranks()
    counts = [0, 1, 127, 128, 129, 300, 0, 50]
    c = Case(shape, counts, numerics, seed=100 + rank)
    dev = c.x.device
    slots = 1024  # combine_buf rows per rank (>= rows any rank receives)
    # every valid row gets a unique (src rank, slot) across all ranks: global row id g -> (g % world, g // world)
    valid = c.row_expert >= 0
    n_valid = int(valid.sum())
    base = torch.tensor([n_valid], device=dev)
    all_n = [torch.zeros_like(base) for _ in range(world)]
    dist.all_gather(all_n, base)
    offset = sum(int(t) for t in all_n[:rank])
    g = torch.arange(n_valid, device=dev) + offset
    src = torch.full((c.max_rows,), -1, dtype=torch.int32, device=dev)
    src[valid] = ((g % world) * (1 << 24) + g // world).to(torch.int32)
    assert int((g // world).max()) < slots

    h, h_scale = gemm1(c.x, c.x_scale, c.w1k, c.w1k_scale, c.tile_expert, c.num_tiles, shape.swiglu_limit)
    y = gemm2(h, h_scale, c.w2k, c.w2k_scale, c.tile_expert, c.num_tiles, c.weight)
    buf = shmem.zeros((slots, shape.hidden), dtype=torch.bfloat16)
    shmem.barrier()
    gemm2(
        h,
        h_scale,
        c.w2k,
        c.w2k_scale,
        c.tile_expert,
        c.num_tiles,
        c.weight,
        recv_src=src,
        combine_buf=buf,
        heap_bases=shmem.get_heap_bases(),
        rank=rank,
    )
    torch.cuda.synchronize()
    shmem.barrier()

    # expected buffer on this rank, from every rank's local-mode rows
    ys = [torch.empty_like(y) for _ in range(world)]
    srcs = [torch.empty_like(src) for _ in range(world)]
    dist.all_gather(ys, y)
    dist.all_gather(srcs, src)
    exp = torch.zeros_like(buf)
    for q in range(world):
        sel = (srcs[q] >= 0) & ((srcs[q] >> 24) == rank)
        exp[(srcs[q][sel] & 0xFFFFFF).long()] = ys[q][sel]
    assert torch.equal(buf, exp)
