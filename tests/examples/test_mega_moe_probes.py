#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Quick correctness checks for the MegaMoE M1 primitive probes (examples/36_mega_moe/probes).

python tests/run_tests_distributed.py tests/examples/test_mega_moe_probes.py --num_ranks 2
"""

import gc
import importlib.util
from pathlib import Path

import pytest
import torch.distributed as dist

import iris

PROBE_DIR = Path(__file__).resolve().parents[2] / "examples" / "36_mega_moe" / "probes"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"mega_moe_{name}", PROBE_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


P2 = _load("p1_p2_flag_handoff")
P3 = _load("p3_persistent_progress")
P4 = _load("p4_peer_bandwidth")
P5 = _load("p5_flag_latency")


@pytest.fixture
def ctx():
    if not dist.is_initialized() or dist.get_world_size() < 2:
        pytest.skip("needs torch.distributed with >= 2 ranks")
    shmem = iris.iris(1 << 30)
    try:
        yield shmem
    finally:
        shmem.barrier()
        del shmem
        gc.collect()


def test_flag_handoff_no_stale_reads(ctx):
    """P1+P2: peer row + CTA-wide release fence + sys-scope flag; the consumer never sees an old row."""
    r = P2.run(ctx, iters=4096, channels=8, sem="release_acquire", fix="both", timeout_us=2_000_000)
    assert r["timeouts"] == 0
    assert r["handoffs_checked"] == 4096 * 8
    assert r["stale_elements"] == 0, r


def test_persistent_kernel_progress(ctx):
    """P3: residency formula matches the measured capacity; producer/consumer at that grid finishes."""
    cap = P3.measure_capacity(num_warps=4)
    assert cap["formula_grid_completes"]
    assert cap["measured_capacity"] == cap["formula"]["total"], cap
    r = P3.run_prodcons(cap["formula"]["total"], n_items=2048, n_prod=8, num_warps=4)
    assert r["consumer_timeouts"] == 0
    assert r["items_correct"] == 2048


def test_peer_copy_correct(ctx):
    """P4: the all-to-all row copy lands every row at the right slot on every peer."""
    r = P4.run(ctx, ks=(4,), rows=256, reps=1)
    assert r["ok"]


def test_flag_pingpong_completes(ctx):
    """P5: ping-pong between ranks 0 and 1 finishes without timing out."""
    for payload in (False, True):
        r = P5.run(ctx, iters=256, payload=payload, timeout_us=2_000_000)
        if r["rank"] == 0:
            assert not r["timed_out"]
