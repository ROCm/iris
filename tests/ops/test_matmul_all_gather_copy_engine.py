# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
Tests for matmul_all_gather_copy_engine.

Each rank computes C_local = A_local @ B and the copy engine scatters the
result tiles so every rank observes the gathered output C.
"""

import gc

import pytest
import torch
import torch.distributed as dist

import iris
from iris.ops.matmul_all_gather_host_copy_engine import (
    matmul_all_gather_host_copy_engine,
    matmul_all_gather_host_copy_engine_preamble,
)
from iris.ops.matmul_all_gather_copy_engine import (
    matmul_all_gather_copy_engine,
    matmul_all_gather_copy_engine_preamble,
)
from tritonblas.matmul import _make_matmul_selector


HEAP_SIZE = 1 << 33  # 8 GB


def _assert_gathered_rows_match(output, A_local, B, rank, world_size, atol, rtol, copy_engine_mode):
    """Compare the gathered output with every rank's local A_local @ B, all-gathered along M."""
    local_ref = torch.matmul(A_local, B)
    ref_list = [torch.empty_like(local_ref) for _ in range(world_size)]
    dist.all_gather(ref_list, local_ref)
    ref = torch.cat(ref_list, dim=0)
    torch.cuda.synchronize()

    max_diff = torch.abs(output - ref).max().item()
    assert torch.allclose(output, ref, atol=atol, rtol=rtol), (
        f"Max difference: {max_diff}, expected < {atol}\n"
        f"Rank {rank}: matmul_all_gather_copy_engine (mode={copy_engine_mode}) output doesn't match reference"
    )


def _make_selector(M_local, N, K, dtype, device):
    return _make_matmul_selector(
        M_local,
        N,
        K,
        dtype,
        dtype,
        dtype,
        device,
        streamk=False,
    )


@pytest.mark.parametrize("dtype, atol, rtol", [(torch.float16, 5e-2, 5e-2)])
@pytest.mark.parametrize("copy_engine_mode", ["host", "device"])
@pytest.mark.parametrize("M,N,K", [(1024, 256, 256)])
def test_matmul_all_gather_copy_engine(dtype, atol, rtol, copy_engine_mode, M, N, K):
    if not dist.is_initialized():
        pytest.skip("torch.distributed not initialized")

    shmem = iris.iris(HEAP_SIZE, engines=("sdma",))
    rank = shmem.get_rank()
    world_size = shmem.get_num_ranks()
    device = torch.device(f"cuda:{rank}")

    if M % world_size != 0:
        pytest.skip(f"M={M} not divisible by world_size={world_size}")

    M_local = M // world_size
    selector = _make_selector(M_local, N, K, dtype, device)

    if M_local % selector.block_m != 0:
        pytest.skip(f"M_local={M_local} must be divisible by block_size_m={selector.block_m}")
    if K % selector.block_k != 0:
        pytest.skip(f"K={K} must be divisible by block_size_k={selector.block_k}")

    A_local = shmem.randn((M_local, K), dtype=dtype)
    B = shmem.randn((K, N), dtype=dtype)
    output = shmem.zeros((M, N), dtype=dtype)

    if copy_engine_mode == "device":
        workspace = matmul_all_gather_copy_engine_preamble(
            shmem,
            A_local,
            B,
            selector=selector,
        )
    else:
        workspace = matmul_all_gather_host_copy_engine_preamble(
            shmem,
            A_local,
            B,
            trace=False,
            selector=selector,
        )

    shmem.barrier()

    if copy_engine_mode == "device":
        matmul_all_gather_copy_engine(
            shmem,
            output,
            A_local,
            B,
            workspace=workspace,
        )
    else:
        matmul_all_gather_host_copy_engine(
            shmem,
            output,
            A_local,
            B,
            workspace=workspace,
            trace=False,
        )

    torch.cuda.synchronize()
    shmem.barrier()

    _assert_gathered_rows_match(output, A_local, B, rank, world_size, atol, rtol, copy_engine_mode)

    shmem.barrier()
    del output, B, A_local, workspace, shmem
    gc.collect()


if __name__ == "__main__":
    import sys

    if not dist.is_initialized():
        print("Run with: torchrun --nproc_per_node=2 tests/ops/test_matmul_all_gather_copy_engine.py")
        sys.exit(1)

    rank = dist.get_rank()
    torch.cuda.set_device(rank)
    print(f"[Rank {rank}] Tests in this file require pytest + torchrun. See tests/run_tests_distributed.py")
