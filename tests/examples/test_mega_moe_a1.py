#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""MegaMoE Variant A1 (examples/36_mega_moe/a1.py): end-to-end layer vs the torch reference.

python tests/run_tests_distributed.py tests/examples/test_mega_moe_a1.py --num_ranks 2
"""

import gc
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

import iris

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "36_mega_moe"
sys.path.insert(0, str(EXAMPLE))

import a1  # noqa: E402
from common import reference as ref  # noqa: E402
from common.routing import ROUTES, SMALL, make_inputs, tokens_per_rank  # noqa: E402
from kernels.prepare import quant_fp8  # noqa: E402

TOKENS = (96, 160, 64, 200, 32, 128, 8, 100)  # unequal per rank


@pytest.fixture(scope="module")
def ctx():
    if not dist.is_initialized() or dist.get_world_size() < 2:
        pytest.skip("needs torch.distributed with >= 2 ranks")
    shmem = iris.iris(1 << 30)
    yield shmem
    shmem.barrier()
    del shmem
    gc.collect()


def _gemm_backends():
    backends = ["torch"]
    if (EXAMPLE / "kernels" / "gemm1.py").exists() and (EXAMPLE / "kernels" / "gemm2.py").exists():
        backends.append("triton")
    return backends


def test_quant_matches_reference(ctx):
    """The prepare-side fp8 quant is bit-identical to common.reference.quant_fp8_rowwise."""
    device = ctx.get_device()
    fp8 = ref.fp8_dtype(device)
    if fp8 != torch.float8_e4m3fn:
        pytest.skip("e4m3fn only")
    g = torch.Generator(device=device).manual_seed(5)
    x = torch.randn((300, 7168), device=device, dtype=torch.bfloat16, generator=g)
    x[::7] *= 1e-3  # exercise fp8 subnormals
    q_ref, s_ref = ref.quant_fp8_rowwise(x, fp8)
    q, s = torch.empty_like(q_ref), torch.empty_like(s_ref)
    quant_fp8(x, q, s)
    assert torch.equal(s, s_ref)
    assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))


@pytest.mark.parametrize("gemm", _gemm_backends())
@pytest.mark.parametrize("numerics", ["bf16", "fp8"])
def test_layer_all_routes(ctx, gemm, numerics):
    rank, world, device = ctx.get_rank(), ctx.get_num_ranks(), ctx.get_device()
    tokens = tokens_per_rank(world, list(TOKENS[:world]))
    layer = a1.A1Layer(ctx, SMALL, max(tokens), numerics, gemm=gemm, capturable=True)
    cache = {}
    for route in ROUTES:
        inputs = a1.all_inputs(SMALL, world, tokens, route, 1234, device)
        x, w, ids = inputs[rank]
        out = layer.forward(x, w, ids)
        torch.cuda.synchronize()
        layer.sync.check()
        st = a1.check_stages(layer, inputs)
        assert st["stages_ok"], (route, st)
        rr = ref.reference_local(x, w, ids, SMALL, numerics, cache=cache)
        cmp = a1.compare(layer, out, rr, ids)
        assert cmp["out_rel_l2"] <= a1.TOL[numerics], (route, cmp)
    del layer
    ctx.barrier()


@pytest.mark.parametrize("numerics", ["bf16", "fp8"])
def test_layer_fp8_payload(ctx, numerics):
    """fp8 combine payload (one scale per 128 columns): matches the reference that models the same quantization."""
    if "triton" not in _gemm_backends():
        pytest.skip("fp8 payload needs the triton GEMMs")
    rank, world, device = ctx.get_rank(), ctx.get_num_ranks(), ctx.get_device()
    tokens = tokens_per_rank(world, list(TOKENS[:world]))
    layer = a1.A1Layer(ctx, SMALL, max(tokens), numerics, gemm="triton", capturable=True, payload="fp8")
    cache = {}
    for route in ROUTES:
        inputs = a1.all_inputs(SMALL, world, tokens, route, 1234, device)
        x, w, ids = inputs[rank]
        out = layer.forward(x, w, ids)
        torch.cuda.synchronize()
        layer.sync.check()
        st = a1.check_stages(layer, inputs)
        assert st["stages_ok"], (route, st)
        rr = ref.reference_local(x, w, ids, SMALL, numerics, cache=cache, payload="fp8")
        cmp = a1.compare(layer, out, rr, ids)
        assert cmp["out_rel_l2"] <= a1.tolerance(numerics, "fp8"), (route, cmp)
        assert cmp["payload_rel_l2"] <= a1.tolerance(numerics, "fp8"), (route, cmp)
    del layer
    ctx.barrier()


@pytest.mark.parametrize("gemm", _gemm_backends())
def test_graph_replay_changing_routing(ctx, gemm):
    """Capture once, replay with three routings in rotation; no memset of flags between replays."""
    rank, world = ctx.get_rank(), ctx.get_num_ranks()
    tokens = tokens_per_rank(world, list(TOKENS[:world]))
    layer = a1.A1Layer(ctx, SMALL, max(tokens), "bf16", gemm=gemm, capturable=True)
    res = a1.run_graph(layer, SMALL, tokens, "rank-mixed-skew", a1.TOL["bf16"], [1, 2, 50], 1234, "local", {})
    for n in (1, 2, 50):
        assert res[n]["fails"] == 0, res
    del layer
    ctx.barrier()


def test_regenerated_inputs_match(ctx):
    """Every rank regenerates the same inputs for a peer (the stage checks rely on it)."""
    rank, world, device = ctx.get_rank(), ctx.get_num_ranks(), ctx.get_device()
    x, w, ids = make_inputs(TOKENS[0], 0, world, SMALL, "uniform", device=device)
    g = [torch.empty_like(ids) for _ in range(world)]
    dist.all_gather(g, ids)
    assert all(torch.equal(t, g[0]) for t in g)
