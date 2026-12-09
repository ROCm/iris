# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
Tests for all_gather_matmul_copy_engine.

Each rank owns A_sharded (M, K_local), gathers the K dimension across ranks,
and computes C = A_gathered @ B. This file exercises both the host-initiated
and device-initiated copy-engine paths against a torch reference.
"""

import gc
import pytest
import torch
import torch.distributed as dist

import iris
from iris.ops.all_gather_matmul_copy_engine import (
    all_gather_matmul_copy_engine,
    all_gather_matmul_copy_engine_preamble,
)
from tritonblas.matmul import _make_matmul_selector


HEAP_SIZE = 1 << 33  # 8 GB

# (1024, 512, 1024) stays divisible by any selector block size at 1-8 ranks (K_local % block_k, M % block_m)
SHAPES = [(256, 128, 256), (1024, 512, 1024)]


def _make_inputs(rank, world_size, M, K_local, N, dtype):
    device = f"cuda:{rank}"
    K = K_local * world_size

    torch.manual_seed(42 + rank)
    A_sharded = torch.randn(M, K_local, dtype=dtype, device=device)

    torch.manual_seed(123)
    B = torch.randn(K, N, dtype=dtype, device=device)

    return A_sharded, B


def _assert_output_matches_reference(output, A_sharded, B, rank, world_size, atol, rtol, context):
    """Compare with torch: all-gather A along K, then A_gathered @ B."""
    A_gathered_list = [torch.empty_like(A_sharded) for _ in range(world_size)]
    dist.all_gather(A_gathered_list, A_sharded)
    ref_output = torch.matmul(torch.cat(A_gathered_list, dim=1), B)
    torch.cuda.synchronize()

    max_diff = (output - ref_output).abs().max().item()
    assert torch.allclose(output, ref_output, atol=atol, rtol=rtol), (
        f"Rank {rank}: Max diff {max_diff}, expected < {atol} ({context})"
    )


def _make_selector(M, N, K, dtype, device):
    return _make_matmul_selector(
        M,
        N,
        K,
        dtype,
        dtype,
        dtype,
        device,
        streamk=False,
    )


@pytest.mark.parametrize("dtype, atol, rtol", [(torch.float16, 5e-2, 5e-2)])
@pytest.mark.parametrize("device_initiated", [False, True])
@pytest.mark.parametrize("M,K_local,N", SHAPES)
def test_all_gather_matmul_copy_engine(dtype, atol, rtol, device_initiated, M, K_local, N):
    """Test all_gather_matmul_copy_engine against torch all_gather + matmul."""
    if not dist.is_initialized():
        pytest.skip("torch.distributed not initialized")

    ctx = iris.iris(HEAP_SIZE, engines=("sdma",))
    rank = ctx.get_rank()
    world_size = ctx.get_num_ranks()
    K = K_local * world_size

    A_sharded, B = _make_inputs(rank, world_size, M, K_local, N, dtype)
    selector = _make_selector(M, N, K, dtype, B.device)

    if M % selector.block_m != 0:
        pytest.skip(f"M={M} must be divisible by block_m={selector.block_m}")
    if K % selector.block_k != 0:
        pytest.skip(f"K={K} must be divisible by block_k={selector.block_k}")
    if K_local % selector.block_k != 0:
        pytest.skip(f"K_local={K_local} must be divisible by block_k={selector.block_k}")

    A_sharded_shmem = ctx.zeros((M, K_local), dtype=dtype)
    A_sharded_shmem.copy_(A_sharded)
    B_shmem = ctx.zeros((K, N), dtype=dtype)
    B_shmem.copy_(B)
    output = ctx.zeros((M, N), dtype=dtype)

    workspace = all_gather_matmul_copy_engine_preamble(
        ctx,
        A_sharded_shmem,
        B_shmem,
        selector=selector,
    )

    ctx.barrier()

    all_gather_matmul_copy_engine(
        ctx,
        output,
        A_sharded_shmem,
        B_shmem,
        workspace=workspace,
        device_initiated=device_initiated,
        trace=False,
    )

    torch.cuda.synchronize()
    ctx.barrier()

    _assert_output_matches_reference(
        output,
        A_sharded,
        B,
        rank,
        world_size,
        atol,
        rtol,
        f"device_initiated={device_initiated}, M={M}, K_local={K_local}, N={N}",
    )

    # Clean up to prevent OOM in subsequent tests
    ctx.barrier()
    del A_sharded, B, A_sharded_shmem, B_shmem, output, workspace, ctx
    gc.collect()


if __name__ == "__main__":
    import sys

    if not dist.is_initialized():
        print("Run with: torchrun --nproc_per_node=2 tests/ops/test_all_gather_matmul_copy_engine.py")
        sys.exit(1)

    rank = dist.get_rank()
    torch.cuda.set_device(rank)
    print(f"[Rank {rank}] Tests in this file require pytest + torchrun. See tests/run_tests_distributed.py")
