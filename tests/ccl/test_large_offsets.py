# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
Collectives on tensors with more than 2**31 elements.

A row offset (row * row_stride) past 2**31 elements wraps if the kernel computes
it in 32 bits, so the collective reads and writes the wrong rows. The shapes
here are sized from the world size so the largest tensor of each collective is
just past that limit at any rank count.

The data encodes the row, and for all_to_all and all_gather the source rank
too, so a block that lands in the wrong place or comes from the wrong rank is
caught. bf16 holds every value here exactly, so the checks compare for equality
against a per-row column instead of a full-size reference tensor.
"""

import gc

import pytest
import torch
import torch.distributed as dist

import iris
from iris.ccl import Config

try:
    from triton.experimental import gluon  # noqa: F401

    GLUON_AVAILABLE = True
except ImportError:
    GLUON_AVAILABLE = False

DTYPE = torch.bfloat16
# Largest tensor: 2**31 + 2**27 elements, about 6% past the int32 limit.
TARGET_ELEMENTS = 2**31 + 2**27
N = 4096
HEAP_SIZE = 2**35  # input and output are ~4.6 GB each in bf16
ROW_PERIOD = 16


def _rows_for(elements_per_row):
    """Rows so that rows * elements_per_row >= TARGET_ELEMENTS, rounded up to 256."""
    rows = -(-TARGET_ELEMENTS // elements_per_row)
    return -(-rows // 256) * 256


def _code(src, rows, world_size, device):
    """Per-row value rank src sends: 1 + src + world_size * (row % ROW_PERIOD).

    At most 1 + 7 + 8 * 15 = 128 for 8 ranks, an integer bf16 holds exactly.
    """
    row = torch.arange(rows, device=device) % ROW_PERIOD
    return (1 + src + world_size * row).to(DTYPE)


def _check(block, expected_col, what):
    """block (rows, cols) must equal expected_col (rows,) in every column."""
    wrong = torch.count_nonzero(block != expected_col[:, None]).item()
    assert wrong == 0, f"{what}: {wrong} of {block.numel()} elements are wrong"


@pytest.fixture
def shmem():
    if not dist.is_initialized():
        pytest.skip("torch.distributed not initialized")
    ctx = iris.iris(HEAP_SIZE)
    yield ctx
    ctx.barrier()
    del ctx
    gc.collect()


@pytest.mark.parametrize(
    "use_gluon",
    [False, pytest.param(True, marks=pytest.mark.skipif(not GLUON_AVAILABLE, reason="Gluon not available"))],
)
def test_all_to_all_large(shmem, use_gluon):
    rank, world_size = shmem.get_rank(), shmem.get_num_ranks()
    # (M, N * world_size) in and out: column block t goes to / comes from rank t.
    M = _rows_for(N * world_size)
    inp = shmem.zeros((M, N * world_size), dtype=DTYPE)
    out = shmem.zeros((M, N * world_size), dtype=DTYPE)
    mine = _code(rank, M, world_size, inp.device)
    for target in range(world_size):
        inp[:, target * N : (target + 1) * N] = mine[:, None]

    shmem.barrier()
    shmem.ccl.all_to_all(out, inp, config=Config(use_gluon=use_gluon))
    torch.cuda.synchronize()
    for src in range(world_size):
        _check(
            out[:, src * N : (src + 1) * N],
            _code(src, M, world_size, out.device),
            f"rank {rank}: all_to_all block from rank {src} ({M}x{N * world_size})",
        )


@pytest.mark.parametrize(
    "config_kwargs",
    [
        pytest.param({}, id="persistent"),
        pytest.param({"all_gather_variant": "partitioned", "comm_sms": 64}, id="partitioned"),
        pytest.param(
            {"use_gluon": True, "block_size_m": 32, "block_size_n": 1024, "comm_sms": 64},
            id="gluon",
            marks=pytest.mark.skipif(not GLUON_AVAILABLE, reason="Gluon not available"),
        ),
    ],
)
def test_all_gather_large(shmem, config_kwargs):
    rank, world_size = shmem.get_rank(), shmem.get_num_ranks()
    # (M, N) in, (world_size * M, N) out: row block src is rank src's input.
    M = _rows_for(N * world_size)
    inp = shmem.zeros((M, N), dtype=DTYPE)
    out = shmem.zeros((world_size * M, N), dtype=DTYPE)
    inp[:] = _code(rank, M, world_size, inp.device)[:, None]

    shmem.barrier()
    shmem.ccl.all_gather(out, inp, config=Config(**config_kwargs))
    torch.cuda.synchronize()
    for src in range(world_size):
        _check(
            out[src * M : (src + 1) * M],
            _code(src, M, world_size, out.device),
            f"rank {rank}: all_gather block from rank {src} ({world_size * M}x{N})",
        )


@pytest.mark.parametrize("variant", ["atomic", "two_shot", "one_shot"])
def test_all_reduce_large(shmem, variant):
    rank, world_size = shmem.get_rank(), shmem.get_num_ranks()
    M = _rows_for(N)
    inp = shmem.zeros((M, N), dtype=DTYPE)
    out = shmem.zeros((M, N), dtype=DTYPE)
    # Every rank sends 1 + row % ROW_PERIOD, so the sum is world_size times that: at most
    # 8 * 16 = 128, and every partial sum along the way is an integer bf16 holds exactly.
    # The row term is what catches a misplaced tile.
    row_code = (1 + torch.arange(M, device=inp.device) % ROW_PERIOD).to(DTYPE)
    inp[:] = row_code[:, None]

    shmem.barrier()
    shmem.ccl.all_reduce(out, inp, config=Config(all_reduce_variant=variant))
    torch.cuda.synchronize()
    _check(out, row_code * world_size, f"rank {rank}: all_reduce ({variant}, {M}x{N})")
