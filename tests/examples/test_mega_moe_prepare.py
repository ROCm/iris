#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""MegaMoE prepare (examples/36_mega_moe/kernels/prepare.py): the Triton plan vs the torch reference, bit for bit.

python tests/run_tests_distributed.py tests/examples/test_mega_moe_prepare.py --num_ranks 2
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

from common.routing import DSV4, ROUTES, SMALL, MoEShape, make_inputs  # noqa: E402
from kernels.flags import SyncState  # noqa: E402
from kernels.prepare import Plan, prepare, prepare_torch  # noqa: E402

BM = 128
TINY = MoEShape(hidden=256, inter=128, experts=16, topk=4)  # E + 1 bins < 64: padded histogram
# (shape, tokens per rank); unequal tokens, several sort blocks at DSV4 (6 * 3000 entries > Plan.BLK), a rank
# without tokens, and few tokens (empty experts)
CASES = [
    (SMALL, (96, 160, 64, 200, 32, 128, 8, 100)),
    (TINY, (5, 0, 33, 1, 17, 64, 2, 9)),
    (DSV4, (3000, 1700, 2048, 171, 1024, 2900, 1, 683)),
]


@pytest.fixture(scope="module")
def ctx():
    if not dist.is_initialized() or dist.get_world_size() < 2:
        pytest.skip("needs torch.distributed with >= 2 ranks")
    shmem = iris.iris(1 << 28)
    yield shmem
    shmem.barrier()
    del shmem
    gc.collect()


def _plans(ctx, shape, max_tokens):
    world = ctx.get_num_ranks()
    L, K = shape.local_experts(world), shape.topk
    max_tiles = -(-(world * max_tokens * K + L * (BM - 1)) // BM)
    sync = SyncState(ctx, timeout_us=20_000_000)
    dev = ctx.get_device()
    plans = [Plan(world, shape, max_tokens, max_tiles, BM, dev, ctx) for _ in range(2)]
    ctx.barrier()
    return sync, plans


def _sync(ctx):
    """Between two prepare calls: count flags are compared by equality, so a rank must not raise the next call's
    flag before every peer has seen this one (in the layer, the combine of each call orders this)."""
    torch.cuda.synchronize()
    ctx.barrier()


FIELDS = ("count_mat", "cnt", "dst_start", "tile_expert", "num_tiles", "tile_rows")


def _check(new, old, n, tag):
    for f in FIELDS:
        assert torch.equal(getattr(new, f), getattr(old, f)), (tag, f, getattr(new, f), getattr(old, f))
    assert torch.equal(new.perm[:n], old.perm[:n]), tag
    assert torch.equal(new.dst_row[:n], old.dst_row[:n]), tag


@pytest.mark.parametrize("case", range(len(CASES)))
def test_prepare_matches_torch(ctx, case):
    shape, tokens = CASES[case]
    rank, world, dev = ctx.get_rank(), ctx.get_num_ranks(), ctx.get_device()
    tokens = tokens[:world]
    sync, (new, old) = _plans(ctx, shape, max(tokens))
    for route in ROUTES:
        _, _, ids = make_inputs(tokens[rank], rank, world, shape, route, seed=77, device=dev)
        # and with some entries routed nowhere (-1); same number of calls on every rank (collective exchange)
        g = torch.Generator(device=dev).manual_seed(rank)
        drop = torch.rand(ids.shape, device=dev, generator=g) < 0.2
        variants = [ids, torch.where(drop, -1, ids).contiguous()]
        for v, ids_v in enumerate(variants):
            for interleave in (True, False):
                for tile_rows in (True, False):
                    tag = (route, v, interleave, tile_rows)
                    prepare(sync, new, shape, ids_v, BM, interleave=interleave, tile_rows=tile_rows)
                    _sync(ctx)
                    prepare_torch(sync, old, shape, ids_v, BM, interleave=interleave, tile_rows=tile_rows)
                    torch.cuda.synchronize()
                    sync.check()
                    _check(new, old, ids_v.numel(), tag)
                    ctx.barrier()  # peers write count_mat of the next call at once (in the layer: after combine)
    ctx.barrier()


def test_prepare_graph_replay(ctx):
    """Captured once, replayed with new routing in the same buffer: still bit-identical (no host-side sizes)."""
    shape = SMALL
    rank, world, dev = ctx.get_rank(), ctx.get_num_ranks(), ctx.get_device()
    T = 150 + 7 * rank
    sync, (new, old) = _plans(ctx, shape, T)
    ids = make_inputs(T, rank, world, shape, "uniform", seed=5, device=dev)[2].clone()
    prepare(sync, new, shape, ids, BM, tile_rows=True)  # compile outside the capture
    torch.cuda.synchronize()
    ctx.barrier()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=s):
            prepare(sync, new, shape, ids, BM, tile_rows=True)
    torch.cuda.synchronize()
    for i, route in enumerate(ROUTES):
        ids.copy_(make_inputs(T, rank, world, shape, route, seed=900 + i, device=dev)[2])
        torch.cuda.synchronize()
        ctx.barrier()
        graph.replay()
        _sync(ctx)
        prepare_torch(sync, old, shape, ids, BM, tile_rows=True)
        torch.cuda.synchronize()
        sync.check()
        _check(new, old, ids.numel(), route)
        ctx.barrier()
    ctx.barrier()
