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


@pytest.mark.parametrize(
    "dtype, atol, rtol",
    [
        (torch.float16, 0.5, 0.01),
        (torch.bfloat16, 0.5, 0.01),
    ],
)
@pytest.mark.parametrize(
    "M, N, K",
    [
        (64, 64, 32),
        (512, 256, 512),
        (1024, 2048, 1024),
        # M_local divisible by the selector's block_m at up to 8 ranks
        (1024, 256, 256),
        # Spans several launch waves, so the GEMM signals more than one gate
        (16384, 8192, 256),
    ],
)
@pytest.mark.parametrize("copy_engine_mode", ["host", "device"])
def test_matmul_all_gather_copy_engine(dtype, atol, rtol, M, N, K, copy_engine_mode):
    """Test the host- and device-initiated matmul_all_gather copy-engine ops against torch."""
    if not dist.is_initialized():
        pytest.skip("torch.distributed not initialized")

    heap_size = 2**33  # 8GB
    shmem = iris.iris(heap_size, engines=("sdma",))
    rank = shmem.get_rank()
    world_size = shmem.get_num_ranks()

    # M must be divisible by world_size for row-wise sharding
    if M % world_size != 0:
        pytest.skip(f"M={M} not divisible by world_size={world_size}")

    M_local = M // world_size

    selector = _make_selector(M_local, N, K, dtype, torch.device(f"cuda:{rank}"))
    if M_local % selector.block_m != 0:
        pytest.skip(f"M_local={M_local} must be divisible by block_m={selector.block_m}")
    if K % selector.block_k != 0:
        pytest.skip(f"K={K} must be divisible by block_k={selector.block_k}")

    # Create shmem tensors directly
    A_local = shmem.randn((M_local, K), dtype=dtype)
    B = shmem.randn((K, N), dtype=dtype)
    output = shmem.zeros((M, N), dtype=dtype)

    # Reference: compute local GEMM, then all-gather along M dimension
    A_ref = A_local.clone()
    B_ref = B.clone()
    C_local_ref = torch.matmul(A_ref, B_ref)
    C_gathered_list = [torch.zeros(M_local, N, dtype=dtype, device=f"cuda:{rank}") for _ in range(world_size)]
    dist.all_gather(C_gathered_list, C_local_ref)
    pytorch_output = torch.cat(C_gathered_list, dim=0)  # Concatenate along M dimension
    torch.cuda.synchronize()

    if copy_engine_mode == "device":
        workspace = matmul_all_gather_copy_engine_preamble(shmem, A_local, B, selector=selector)
    else:
        workspace = matmul_all_gather_host_copy_engine_preamble(shmem, A_local, B, trace=False, selector=selector)

    # Gates are cumulative across launches, so run twice and clear the output in between to check
    # that the second launch waits for its own generation of tile signals.
    for flag_iteration in range(2):
        output.zero_()
        torch.cuda.synchronize()
        shmem.barrier()

        if copy_engine_mode == "device":
            matmul_all_gather_copy_engine(shmem, output, A_local, B, workspace=workspace, flag_iteration=flag_iteration)
        else:
            matmul_all_gather_host_copy_engine(
                shmem, output, A_local, B, workspace=workspace, flag_iteration=flag_iteration, trace=False
            )

        torch.cuda.synchronize()
        shmem.barrier()

        max_diff = torch.abs(output - pytorch_output).max().item()

        assert torch.allclose(output, pytorch_output, atol=atol, rtol=rtol), (
            f"Max difference: {max_diff}, expected < {atol}\n"
            f"Rank {rank}: matmul_all_gather copy engine (mode={copy_engine_mode}, launch={flag_iteration}) "
            "output doesn't match reference"
        )

    shmem.barrier()
    del output, B, A_local, workspace, shmem
    gc.collect()
