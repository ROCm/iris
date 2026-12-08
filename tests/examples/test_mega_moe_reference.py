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
TOL = {"fp32": 1e-5, "bf16": 1e-2, "fp8": 2e-2}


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
    fp8 = ref.fp8_dtype(device) if numerics == "fp8" else None
    rank_w = ref.make_rank_weights(rank, world, shape, device=device, fp8=fp8)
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
        # fp8 F1 (4 e4m3 roundings: x, w1, hidden, w2) measured ~6.9e-2 at the SMALL shape.
        bound = 1e-2 if numerics == "bf16" else 1e-1
        assert ref.rel_l2(local.out, golden.out) < bound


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
