#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch
import numpy as np
import iris

import importlib.util
from pathlib import Path

current_dir = Path(__file__).parent
file_path = (current_dir / "../../examples/00_load/load_bench.py").resolve()
module_name = "load_bench"
spec = importlib.util.spec_from_file_location(module_name, file_path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.skip(reason="Test is inconsistent and needs debugging - tracked in issue")
@pytest.mark.parametrize(
    "dtype",
    [
        torch.int8,
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ],
)
@pytest.mark.parametrize(
    "buffer_size, heap_size",
    [
        ((1 << 32), (1 << 33)),
    ],
)
@pytest.mark.parametrize(
    "block_size",
    [
        512,
        1024,
    ],
)
def test_load_bench(dtype, buffer_size, heap_size, block_size):
    shmem = None
    try:
        shmem = iris.iris(heap_size)
        num_ranks = shmem.get_num_ranks()

        bandwidth_matrix = np.zeros((num_ranks, num_ranks), dtype=np.float32)
        element_size_bytes = torch.tensor([], dtype=dtype).element_size()
        source_buffer = shmem.ones(buffer_size // element_size_bytes, dtype=dtype)
        result_buffer = shmem.zeros_like(source_buffer)

        shmem.barrier()

        for source_rank in range(num_ranks):
            for destination_rank in range(num_ranks):
                bandwidth_gbps = module.bench_load(
                    shmem, source_rank, destination_rank, source_buffer, result_buffer, block_size, dtype
                )
                bandwidth_matrix[source_rank, destination_rank] = bandwidth_gbps
                shmem.barrier()
    finally:
        # Final barrier to ensure all ranks complete before test cleanup
        # This helps with test isolation when running multiple tests
        # Note: shmem.barrier() already does cuda.synchronize()
        if shmem is not None:
            try:
                shmem.barrier()
            except Exception:
                pass  # Ignore errors during cleanup
            # Explicitly delete the shmem instance to trigger cleanup
            del shmem
            # Force garbage collection to ensure IPC handles are cleaned up
            import gc

            gc.collect()


def test_load_bench_with_validation():
    """Validation must pass when the ones fill is loaded correctly."""
    dtype = torch.float16
    heap_size = 1 << 30  # 1 GiB heap
    buffer_size = 1 << 20  # 1 MiB buffer
    block_size = 512

    shmem = None
    try:
        shmem = iris.iris(heap_size)
        num_ranks = shmem.get_num_ranks()
        element_size_bytes = torch.tensor([], dtype=dtype).element_size()
        source_buffer = shmem.ones(buffer_size // element_size_bytes, dtype=dtype)
        result_buffer = shmem.zeros_like(source_buffer)

        shmem.barrier()

        # Load from the last rank into rank 0 and validate the result.
        # bench_load raises if validation fails.
        bandwidth_gbps = module.bench_load(
            shmem,
            0,
            num_ranks - 1,
            source_buffer,
            result_buffer,
            block_size,
            dtype,
            validate=True,
            num_experiments=1,
            num_warmup=1,
        )

        assert isinstance(bandwidth_gbps, float)
        assert bandwidth_gbps >= 0.0
        if shmem.get_rank() == 0:
            assert torch.allclose(result_buffer, torch.ones_like(result_buffer), atol=0)
    finally:
        if shmem is not None:
            try:
                shmem.barrier()
            except Exception:
                pass
            del shmem
            import gc

            gc.collect()
