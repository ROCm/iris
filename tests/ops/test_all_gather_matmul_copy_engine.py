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
    all_gather_matmul_copy_engine_prepost_transfers,
)
from tritonblas.matmul import _make_matmul_selector


def _make_reference(rank, world_size, M, K_local, N, dtype):
    """Build a torch reference output for all_gather + matmul."""
    device = f"cuda:{rank}"
    K = K_local * world_size

    torch.manual_seed(42 + rank)
    A_sharded = torch.randn(M, K_local, dtype=dtype, device=device)

    torch.manual_seed(123)
    B = torch.randn(K, N, dtype=dtype, device=device)

    A_gathered_list = [torch.zeros(M, K_local, dtype=dtype, device=device) for _ in range(world_size)]
    dist.all_gather(A_gathered_list, A_sharded)
    A_gathered_ref = torch.cat(A_gathered_list, dim=1)
    ref_output = torch.matmul(A_gathered_ref, B)
    torch.cuda.synchronize()
    return A_sharded, B, ref_output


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


@pytest.mark.parametrize(
    "dtype, atol, rtol",
    [
        (torch.float16, 1e-2, 1e-2),
        (torch.bfloat16, 1e-2, 1e-2),
    ],
)
@pytest.mark.parametrize(
    "M,K_local,N",
    [
        (128, 32, 64),
        (256, 64, 128),
        (512, 64, 128),
        # K_local divisible by the selector's block_k at up to 8 ranks
        (256, 128, 256),
        (1024, 512, 1024),
    ],
)
@pytest.mark.parametrize("device_initiated", [False, True])
@pytest.mark.parametrize("prepost", [False, True])
def test_all_gather_matmul_copy_engine(dtype, atol, rtol, M, K_local, N, device_initiated, prepost):
    """Test all_gather_matmul_copy_engine against torch all_gather + matmul."""
    if not dist.is_initialized():
        pytest.skip("torch.distributed not initialized")
    if prepost and device_initiated:
        pytest.skip("prepost only applies to host-initiated transfers")

    heap_size = 2**33
    ctx = iris.iris(heap_size, engines=("sdma",))
    rank = ctx.get_rank()
    world_size = ctx.get_num_ranks()

    K = K_local * world_size

    selector = _make_selector(M, N, K, dtype, torch.device(f"cuda:{rank}"))
    if M % selector.block_m != 0:
        pytest.skip(f"M={M} must be divisible by block_m={selector.block_m}")
    if K_local % selector.block_k != 0:
        pytest.skip(f"K_local={K_local} must be divisible by block_k={selector.block_k}")

    A_sharded, B, ref_output = _make_reference(rank, world_size, M, K_local, N, dtype)

    A_sharded_shmem = ctx.zeros((M, K_local), dtype=dtype)
    A_sharded_shmem.copy_(A_sharded)
    B_shmem = ctx.zeros((K, N), dtype=dtype)
    B_shmem.copy_(B)
    output = ctx.zeros((M, N), dtype=dtype)

    workspace = all_gather_matmul_copy_engine_preamble(ctx, A_sharded_shmem, B_shmem, selector=selector)

    # Two calls on one workspace exercise the trigger / prepost generation pairing and the GEMM's wait counters.
    for iteration in range(2):
        output.zero_()
        torch.cuda.synchronize()
        ctx.barrier()

        if prepost:
            all_gather_matmul_copy_engine_prepost_transfers(ctx, A_sharded_shmem, workspace)

        all_gather_matmul_copy_engine(
            ctx,
            output,
            A_sharded_shmem,
            B_shmem,
            workspace=workspace,
            device_initiated=device_initiated,
            copy_engine_transfers_preposted=prepost,
            trace=False,
        )

        torch.cuda.synchronize()
        ctx.barrier()

        max_diff = (output - ref_output).abs().max().item()
        assert torch.allclose(output, ref_output, atol=atol, rtol=rtol), (
            f"Rank {rank}: Max diff {max_diff}, expected < {atol} "
            f"(device_initiated={device_initiated}, prepost={prepost}, iteration={iteration}, "
            f"M={M}, K_local={K_local}, N={N})"
        )

    # The second call reused the first call's pre-bound launcher (submit kernel or trigger kernel).
    assert len(workspace.launch_cache) == 1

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
