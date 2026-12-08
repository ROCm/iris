#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""
Dense GEMM ceilings for the MegaMoE shapes on one GPU (plan section 8.1).

One dense GEMM over all received rows of a rank (EP8, 8192 tokens/rank, top-6: M = 49,152):

* GEMM1: M x N=6144 x K=7168   (gate + up)
* GEMM2: M x N=7168 x K=3072

fp8 runs ``torch._scaled_mm`` (hipBLASLt) with per-row A and per-column B scales and a bf16
output; bf16 runs ``torch.matmul``. Both are timed by CUDA-graph replay: ``b2b ms`` is the mean of back-to-back replays (PF/s uses it),
``iso min`` the fastest isolated replay. MI355X reference from
the MegaMoE deep dive: 1.57 ms / 0.88 ms in fp8.

    python examples/36_mega_moe/bench/bench_gemm.py [--m 49152] [--iters 50]
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.reference import fp8_dtype  # noqa: E402
from common.timing import capture_graph, time_graph  # noqa: E402

SHAPES = {"gemm1": (6144, 7168), "gemm2": (7168, 3072)}  # name -> (N, K)


def make_fp8_mm(m, n, k, scaling, device):
    dt = fp8_dtype(device)
    a = torch.randn(m, k, device=device).to(dt)
    w = torch.randn(n, k, device=device).to(dt)  # [N, K] row-major, passed as a column-major [K, N]
    if scaling == "rowwise":
        sa = torch.rand(m, 1, device=device) + 0.5
        sb = torch.rand(1, n, device=device) + 0.5
    else:
        sa = torch.tensor(1.0, device=device)
        sb = torch.tensor(1.0, device=device)
    out = torch.empty(m, n, dtype=torch.bfloat16, device=device)

    def fn():
        torch._scaled_mm(a, w.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16, out=out)

    return fn


def make_bf16_mm(m, n, k, device):
    a = torch.randn(m, k, device=device, dtype=torch.bfloat16)
    w = torch.randn(n, k, device=device, dtype=torch.bfloat16)
    out = torch.empty(m, n, dtype=torch.bfloat16, device=device)

    def fn():
        torch.matmul(a, w.t(), out=out)

    return fn


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--m", type=int, default=49152)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--dtypes", default="fp8-rowwise,fp8-tensorwise,bf16")
    args = p.parse_args()
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    print(f"# {props.name} {props.gcnArchName} CUs={props.multi_processor_count} torch={torch.__version__}")
    print(f"{'gemm':6} {'dtype':15} {'M':>6} {'N':>5} {'K':>5} {'b2b ms':>10} {'iso min':>8} {'PF/s':>6}")
    for name, (n, k) in SHAPES.items():
        for dtype in args.dtypes.split(","):
            try:
                if dtype.startswith("fp8"):
                    fn = make_fp8_mm(args.m, n, k, dtype.split("-")[1], device)
                else:
                    fn = make_bf16_mm(args.m, n, k, device)
                fn()
                torch.cuda.synchronize()
                r = time_graph(capture_graph(fn), iters=args.iters, back_to_back=True)
                iso = time_graph(capture_graph(fn), iters=args.iters)
            except Exception as e:  # noqa: BLE001 - report and continue with the other configs
                print(f"{name:6} {dtype:15} FAILED: {type(e).__name__}: {str(e).splitlines()[0][:120]}")
                continue
            pfs = 2 * args.m * n * k / (r["median_ms"] * 1e-3) / 1e15
            print(f"{name:6} {dtype:15} {args.m:6} {n:5} {k:5} {r['median_ms']:10.3f} {iso['min_ms']:8.3f} {pfs:6.2f}")


if __name__ == "__main__":
    main()
