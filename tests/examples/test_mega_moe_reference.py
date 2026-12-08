#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""Checks of the MegaMoE example's torch reference and routing (examples/36_mega_moe/common)."""

import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

PROJECT_ROOT = Path(__file__).resolve()
while not (PROJECT_ROOT / "tests").is_dir() or not (PROJECT_ROOT / "examples").is_dir():
    if PROJECT_ROOT == PROJECT_ROOT.parent:
        raise FileNotFoundError("Could not find project root")
    PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "examples" / "36_mega_moe"))

from common import reference as ref  # noqa: E402
from common.routing import ROUTES, SMALL, make_inputs, routing_histogram  # noqa: E402

# Unequal token counts per rank exercise the variable-size exchange.
TOKENS = (96, 160, 64, 128, 32, 200, 8, 100)
# Tolerances between the two references (same math, different GEMM batch sizes). fp8 also sees
# an occasional one-ulp requantization flip of the hidden row.
TOL = {"fp32": 1e-5, "bf16": 1e-2, "fp8": 2e-2, "w4": 2e-2, "a8w4": 2e-2}


# rel-L2 bound of each quantized reference vs the fp32 golden output (SMALL shape)
GOLDEN_BOUND = {"bf16": 1e-2, "fp8": 1e-1, "w4": 0.3, "a8w4": 0.3}


def _dist():
    if not dist.is_initialized():
        pytest.skip("torch.distributed not initialized")
    return dist.get_rank(), dist.get_world_size(), torch.device(f"cuda:{torch.cuda.current_device()}")


@pytest.mark.parametrize("route", ROUTES)
def test_routing_deterministic_and_valid(route):
    rank, world, device = _dist()
    shape = SMALL
    L = shape.local_experts(world)
    x0, w0, i0 = make_inputs(TOKENS[rank], rank, world, shape, route, device=device)
    x1, w1, i1 = make_inputs(TOKENS[rank], rank, world, shape, route, device=device)
    assert torch.equal(x0, x1) and torch.equal(w0, w1) and torch.equal(i0, i1)
    assert i0.min() >= 0 and i0.max() < shape.experts
    # No token names an expert twice.
    s = torch.sort(i0, dim=1).values
    assert bool((s[:, 1:] != s[:, :-1]).all())
    torch.testing.assert_close(w0.sum(1), torch.ones_like(w0[:, 0]))
    # Every rank regenerates the same routing for rank 0 as rank 0 itself.
    _, _, ids_r0 = make_inputs(TOKENS[0], 0, world, shape, route, device=device)
    gathered = [torch.empty_like(ids_r0) for _ in range(world)]
    dist.all_gather(gathered, ids_r0)
    assert all(torch.equal(g, gathered[0]) for g in gathered)
    hist = routing_histogram(i0, shape, world)
    assert hist.sum() == i0.numel()
    if route == "hot-rank0" and world > 1:
        assert hist[0].sum() > hist[1:].sum(1).float().mean()
    if route == "rank-balanced-last":
        # The first slot on each destination is the hot (last) expert; extra slots are cold.
        assert int(hist[:, L - 1].sum()) == TOKENS[rank] * min(shape.topk, world)


@pytest.mark.parametrize("numerics", ref.NUMERICS)
@pytest.mark.parametrize("route", ROUTES)
def test_local_matches_distributed(route, numerics):
    rank, world, device = _dist()
    shape = SMALL
    x, w, ids = make_inputs(TOKENS[rank], rank, world, shape, route, device=device)
    if rank == 0:  # one invalid slot exercises skipping
        ids = ids.clone()
        ids[0, -1] = -1
    rank_w = ref.make_rank_weights(rank, world, shape, device=device, numerics=numerics)
    local = ref.reference_local(x, w, ids, shape, numerics)
    distributed = ref.reference_distributed(x, w, ids, shape, rank_w, numerics)
    err_out = ref.rel_l2(distributed.out, local.out)
    err_payload = ref.rel_l2(distributed.payload, local.payload)
    assert err_out < TOL[numerics], f"rank {rank}: out rel-L2 {err_out:.2e}"
    assert err_payload < TOL[numerics], f"rank {rank}: payload rel-L2 {err_payload:.2e}"
    assert local.out.abs().max() > 0
    if numerics != "fp32":
        # Quantized references stay close to the fp32 golden value.
        golden = ref.reference_local(x, w, ids, shape, "fp32")
        # fp8 F1 (4 e4m3 roundings: x, w1, hidden, w2) measured ~6.9e-2 at the SMALL shape; MXFP4 weights (rel-L2
        # quant error ~0.116 per weight) ~0.2.
        bound = GOLDEN_BOUND[numerics]
        assert ref.rel_l2(local.out, golden.out) < bound


def test_mxfp4_quant_known_values():
    """aiter per_1x32 MXFP4: scale = ceil_pow2(amax / 6) (E8M0), e2m1 round-to-nearest-even, low nibble first."""
    _, _, device = _dist()
    x = torch.tensor([[0.0, 0.25, 0.3, -0.75, 1.25, 2.5, 5.0, 7.0] * 4], device=device)
    q, s = ref.quant_mxfp4(x)
    assert s.tolist() == [[128]]  # ceil_pow2(7 / 6) = 2
    assert ref.dequant_mxfp4(q, s)[0, :8].tolist() == [0.0, 0.0, 0.0, -1.0, 1.0, 2.0, 4.0, 8.0]
    assert q[0, 0].item() == 0x00 and q[0, 1].item() == (0x9 << 4) | 0x0  # -0.5 (code 0x9) in the high nibble
    # zero block: E8M0 0 (2**-127), all zero codes
    z, zs = ref.quant_mxfp4(torch.zeros((1, 32), device=device))
    assert zs.item() == 0 and not bool(z.any())


def test_mx_fp8_scales():
    """a8w4 activation (RoundUp vs 448) and hidden (nearest pow2, 2**8 headroom) E8M0 conventions."""
    _, _, device = _dist()
    f8 = ref.fp8_dtype(device)
    x = torch.zeros((1, 64), device=device)
    x[0, 0], x[0, 32] = 400.0, 500.0
    _, s = ref.quant_mxfp8_act(x, f8)
    assert s.tolist() == [[127, 128]]  # 400 / 448 -> 2**0; 500 / 448 -> 2**1
    h = torch.zeros((1, 64), device=device)
    h[0, 0], h[0, 32] = 1.4, 1.6  # round_pow2: 1 and 2 -> e8m0 = 127 - 8, 128 - 8
    q, s = ref.quant_mxfp8_h(h, f8)
    assert s.tolist() == [[119, 120]]
    assert float(ref.dequant_mxfp8(q, s)[0, 0]) == 1.375 and float(ref.dequant_mxfp8(q, s)[0, 32]) == 1.625


def test_interleave_gate_up_roundtrip():
    _, _, device = _dist()
    w1 = torch.arange(2 * 64 * 4, dtype=torch.float32, device=device).view(1, 128, 4)
    inter = ref.interleave_gate_up(w1, group=16)
    # rows 0..15 are gate 0..15, rows 16..31 are up 0..15, rows 32..47 gate 16..31, ...
    assert torch.equal(inter[0, :16], w1[0, :16])
    assert torch.equal(inter[0, 16:32], w1[0, 64:80])
    assert torch.equal(inter[0, 32:48], w1[0, 16:32])
    back = inter.view(1, 4, 2, 16, 4).transpose(1, 2).reshape(1, 128, 4)
    assert torch.equal(back, w1)
