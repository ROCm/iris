#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Benchmark for fused GEMM + all-reduce (iris.ops)."""

import torch
import torch.distributed as dist
import tritonblas
import iris.bench as bench
from tritonblas.matmul import persistent_matmul_lt
from iris.ops import FusedConfig, matmul_all_reduce_preamble


@bench.register
@bench.axis("num_ranks", [2, 4, 8])
@bench.axis("M", [1024, 4096, 16384])
@bench.axis("N", [3584])
@bench.axis("K", [8192])
@bench.axis("dtype", [torch.float16])
def pytorch_matmul_all_reduce(state, ctx):
    """PyTorch/RCCL baseline: torch.mm + dist.all_reduce.

    Standard distributed training pattern: local matmul followed by all-reduce.
    """
    M, N, K = state["M"], state["N"], state["K"]
    dtype = state["dtype"]
    rank = ctx.get_rank()
    world_size = ctx.get_num_ranks()

    torch.manual_seed(123 + rank)
    A = ctx.randn((M, K), dtype=dtype)
    torch.manual_seed(456)
    B = ctx.randn((K, N), dtype=dtype)
    C = ctx.zeros((M, N), dtype=dtype)

    state.set_flops(2 * M * N * K)

    # HBM bytes: matmul A + B + C
    hbm_bytes = (M * K + K * N + M * N) * C.element_size()
    state.set_bytes(hbm_bytes)

    # XGMI bytes: PyTorch uses ring all-reduce (two-shot)
    xgmi_bytes = 2 * (world_size - 1) * M * N * C.element_size() // world_size
    state.add_counter("xgmi_bytes", xgmi_bytes)

    state.exec(
        lambda: (
            torch.mm(A, B, out=C),
            dist.all_reduce(C, op=dist.ReduceOp.SUM),
        ),
    )


@bench.register
@bench.axis("num_ranks", [2, 4, 8])
@bench.axis("M", [1024, 4096, 16384])
@bench.axis("N", [3584])
@bench.axis("K", [8192])
@bench.axis("dtype", [torch.float16])
def tritonblas_rccl_matmul_all_reduce(state, ctx):
    """TritonBLAS + RCCL baseline: tritonblas.matmul + dist.all_reduce.

    Optimized matmul with standard RCCL all-reduce.
    """
    M, N, K = state["M"], state["N"], state["K"]
    dtype = state["dtype"]
    rank = ctx.get_rank()
    world_size = ctx.get_num_ranks()

    torch.manual_seed(123 + rank)
    A = ctx.randn((M, K), dtype=dtype)
    torch.manual_seed(456)
    B = ctx.randn((K, N), dtype=dtype)
    C = ctx.zeros((M, N), dtype=dtype)

    selector = tritonblas.OrigamiMatmulSelector(
        M,
        N,
        K,
        A.dtype,
        B.dtype,
        C.dtype,
        A.device,
    )

    state.set_flops(2 * M * N * K)

    # HBM bytes: matmul A + B + C
    hbm_bytes = (M * K + K * N + M * N) * C.element_size()
    state.set_bytes(hbm_bytes)

    # XGMI bytes: RCCL uses ring all-reduce (two-shot)
    xgmi_bytes = 2 * (world_size - 1) * M * N * C.element_size() // world_size
    state.add_counter("xgmi_bytes", xgmi_bytes)

    state.exec(
        lambda: (
            persistent_matmul_lt(A, B, C, selector, config=None, work_stealing=False),
            dist.all_reduce(C, op=dist.ReduceOp.SUM),
        ),
    )


@bench.register
@bench.axis("num_ranks", [2, 4, 8])
@bench.axis("M", [1024, 4096, 16384])
@bench.axis("N", [3584])
@bench.axis("K", [8192])
@bench.axis("dtype", [torch.float16])
@bench.axis("variant", ["atomic", "two_shot"])
def matmul_all_reduce(state, ctx):
    M, N, K = state["M"], state["N"], state["K"]
    dtype = state["dtype"]
    variant = state["variant"]
    world_size = ctx.get_num_ranks()

    A = ctx.zeros((M, K), dtype=dtype)
    A.fill_(float(ctx.get_rank() + 1) * 0.01)
    B = torch.randn((K, N), device="cuda", dtype=dtype)
    C = ctx.zeros((M, N), dtype=dtype)

    config = FusedConfig(all_reduce_variant=variant)
    workspace = matmul_all_reduce_preamble(ctx, C, A, B, config=config)

    state.set_flops(2 * M * N * K)

    def _run():
        workspace.prepared = False
        ctx.ops.matmul_all_reduce(C, A, B, config=config, workspace=workspace)

    def _preamble():
        C.zero_()
        if workspace.locks is not None:
            workspace.locks.zero_()
        if workspace.aux_buffer is not None:
            workspace.aux_buffer.zero_()
        workspace.prepared = True

    state.exec(_run, preamble_fn=_preamble)


if __name__ == "__main__":
    bench.main()
