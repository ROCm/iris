#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""
Single-GPU benchmark of the grouped GEMM1 (+SwiGLU, +fp8 requant) and GEMM2 (+weight, local store) kernels
on the DSV4 shape: 49152 rows over 48 local experts (EP8 at 8192 tokens/rank, top-6), CONTRACT.md layout.

Reports CUDA-graph back-to-back time, PF/s over the valid rows, and the dense hipBLASLt ceiling time
divided by ours (measured by bench_gemm.py at M=49152: fp8 rowwise 1.547 / 0.850 ms, bf16 2.666 / 1.411 ms).

    python examples/36_mega_moe/bench/bench_grouped_gemm.py [--numerics bf16 fp8] [--dist uniform skew] [--sweep]
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.reference import fp8_dtype, quant_fp8_rowwise  # noqa: E402
from common.timing import capture_graph, time_graph  # noqa: E402
from kernels import gemm1 as g1mod  # noqa: E402
from kernels import gemm2 as g2mod  # noqa: E402
from kernels.gemm1 import BM, Gemm1Config, Gemm1Workspace, gemm1, layout_from_counts, quant_h  # noqa: E402
from kernels.gemm2 import Gemm2Config, gemm2  # noqa: E402

H, I, E_LOC, ROWS = 7168, 3072, 48, 49152
CEIL = {("gemm1", "fp8"): 1.547, ("gemm2", "fp8"): 0.850, ("gemm1", "bf16"): 2.666, ("gemm2", "bf16"): 1.411}

# Sweep around the winners (num_stages=3 and the single-dot GEMM1 were the big steps; earlier rounds with
# num_stages=2, two-dot GEMM1, BLOCK_K=32/256 and programs_per_cu=2 were 10-40% slower). FUSED_DOT=False and
# num_stages=2 stay in the list as references.
G1_SWEEP = {
    "bf16": [
        Gemm1Config(BLOCK_N=128, BLOCK_K=64, num_stages=2, programs_per_cu=1, FUSED_DOT=False),
        Gemm1Config(BLOCK_N=128, BLOCK_K=64, num_stages=2, programs_per_cu=1),
        Gemm1Config(BLOCK_N=128, BLOCK_K=64, num_stages=3, programs_per_cu=1),
        Gemm1Config(BLOCK_N=128, BLOCK_K=64, num_stages=3, programs_per_cu=1, matrix_instr_nonkdim=32),
        Gemm1Config(BLOCK_N=128, BLOCK_K=64, num_stages=3, programs_per_cu=1, GROUP_M=4),
        Gemm1Config(BLOCK_N=128, BLOCK_K=32, num_stages=4, programs_per_cu=1),
        Gemm1Config(BLOCK_N=64, BLOCK_K=64, num_stages=2, programs_per_cu=2),
    ],
    "fp8": [
        Gemm1Config(BLOCK_N=128, BLOCK_K=128, num_stages=2, programs_per_cu=1, FUSED_DOT=False),
        Gemm1Config(BLOCK_N=128, BLOCK_K=128, num_stages=2, programs_per_cu=1),
        Gemm1Config(BLOCK_N=128, BLOCK_K=128, num_stages=3, programs_per_cu=1),
        Gemm1Config(BLOCK_N=128, BLOCK_K=128, num_stages=3, programs_per_cu=1, matrix_instr_nonkdim=32),
        Gemm1Config(BLOCK_N=128, BLOCK_K=128, num_stages=3, programs_per_cu=1, GROUP_M=4),
        Gemm1Config(BLOCK_N=128, BLOCK_K=64, num_stages=4, programs_per_cu=1),
        Gemm1Config(BLOCK_N=64, BLOCK_K=256, num_stages=2, programs_per_cu=2),
    ],
}
G2_SWEEP = {
    "bf16": [
        Gemm2Config(BLOCK_N=256, BLOCK_K=64, num_stages=2, programs_per_cu=1),
        Gemm2Config(BLOCK_N=256, BLOCK_K=64, num_stages=3, programs_per_cu=1),
        Gemm2Config(BLOCK_N=256, BLOCK_K=64, num_stages=3, programs_per_cu=1, matrix_instr_nonkdim=32),
        Gemm2Config(BLOCK_N=256, BLOCK_K=32, num_stages=4, programs_per_cu=1),
        Gemm2Config(BLOCK_N=128, BLOCK_K=64, num_stages=3, programs_per_cu=2),
    ],
    "fp8": [
        Gemm2Config(BLOCK_N=256, BLOCK_K=128, num_stages=2, programs_per_cu=1),
        Gemm2Config(BLOCK_N=256, BLOCK_K=128, num_stages=3, programs_per_cu=1),
        Gemm2Config(BLOCK_N=256, BLOCK_K=128, num_stages=3, programs_per_cu=1, matrix_instr_nonkdim=32),
        Gemm2Config(BLOCK_N=256, BLOCK_K=64, num_stages=4, programs_per_cu=1),
        Gemm2Config(BLOCK_N=128, BLOCK_K=128, num_stages=3, programs_per_cu=2),
        Gemm2Config(BLOCK_N=256, BLOCK_K=128, num_stages=3, programs_per_cu=1, GROUP_M=16),
    ],
}


def expert_counts(dist: str, gen) -> list[int]:
    if dist == "uniform":
        return [ROWS // E_LOC] * E_LOC
    # skew: one hot expert with 1/8 of the rows, the rest spread unevenly (not multiples of BM)
    hot = ROWS // 8
    p = torch.rand(E_LOC - 1, generator=gen) ** 2 + 0.05
    rest = torch.multinomial(p / p.sum(), ROWS - hot, replacement=True, generator=gen)
    counts = torch.bincount(rest, minlength=E_LOC - 1).tolist()
    return [hot] + counts


def kernel_info(k):
    return f"regs={k.n_regs} spills={k.n_spills} lds={k.metadata.shared // 1024}KiB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--numerics", nargs="+", default=["bf16", "fp8"])
    ap.add_argument("--dist", nargs="+", default=["uniform", "skew"])
    ap.add_argument("--gemm", nargs="+", default=["gemm1", "gemm2"])
    ap.add_argument("--sweep", action="store_true", help="try every config (else the defaults)")
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()
    dev = torch.device("cuda")
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    f8 = fp8_dtype(dev)
    print(f"device {torch.cuda.get_device_name()} CUs {g1mod.num_cus()}  H={H} I={I} E_loc={E_LOC} rows={ROWS}")

    # weights: random, scaled like the reference (values only matter for realistic fp8 ranges)
    w1_bf = (torch.randn((E_LOC, 2 * I, H), device=dev) * H**-0.25).to(torch.bfloat16)
    w2_bf = (torch.randn((E_LOC, H, I), device=dev) * I**-0.25).to(torch.bfloat16)

    for dist in args.dist:
        counts = expert_counts(dist, gen)
        n_tiles = sum((c + BM - 1) // BM for c in counts)
        tile_expert, num_tiles, row_expert, max_rows = layout_from_counts(counts, dev, max_rows=(n_tiles + 8) * BM)
        print(f"\n== dist {dist}: tiles {n_tiles}, padded rows {n_tiles * BM - ROWS} ({n_tiles * BM / ROWS - 1:.1%})")
        x_bf = torch.randn((max_rows, H), device=dev).to(torch.bfloat16)
        weight = torch.rand((max_rows,), device=dev)
        for numerics in args.numerics:
            if numerics == "fp8":
                x, xs = quant_fp8_rowwise(x_bf, f8)
                w1, w1s = quant_fp8_rowwise(w1_bf, f8)
                w2, w2s = quant_fp8_rowwise(w2_bf, f8)
            else:
                x, xs, w1, w1s, w2, w2s = x_bf, None, w1_bf, None, w2_bf, None
            h_ref = None
            for gemm in args.gemm:
                ceil = CEIL[(gemm, numerics)]
                flops = 2 * ROWS * (2 * I if gemm == "gemm1" else H) * (H if gemm == "gemm1" else I)
                if gemm == "gemm1":
                    cfgs = G1_SWEEP[numerics] if args.sweep else [None]
                else:
                    cfgs = G2_SWEEP[numerics] if args.sweep else [None]
                best = None
                for cfg in cfgs:
                    try:
                        if gemm == "gemm1":
                            bn = (cfg or (g1mod.DEFAULT_FP8 if numerics == "fp8" else g1mod.DEFAULT_BF16)).BLOCK_N
                            ws = Gemm1Workspace(max_rows, I, bn, dev) if numerics == "fp8" else None
                            h = torch.empty((max_rows, I), dtype=x.dtype, device=dev)
                            hs = torch.empty((max_rows,), dtype=torch.float32, device=dev)

                            def fn(cfg=cfg, ws=ws, h=h, hs=hs):
                                gemm1(x, xs, w1, w1s, tile_expert, num_tiles, 10.0, h=h, h_scale=hs, workspace=ws,
                                      config=cfg)  # fmt: skip

                            fn()
                            kinfo = kernel_info(g1mod.LAST["kernel"])
                            h_ref = (h, hs if numerics == "fp8" else None)
                        else:
                            if h_ref is None:
                                h_ref = gemm1(x, xs, w1, w1s, tile_expert, num_tiles, 10.0)
                            out = torch.empty((max_rows, H), dtype=torch.bfloat16, device=dev)

                            def fn(cfg=cfg, out=out):
                                gemm2(h_ref[0], h_ref[1], w2, w2s, tile_expert, num_tiles, weight, out=out,
                                      config=cfg)  # fmt: skip

                            fn()
                            kinfo = kernel_info(g2mod.LAST["kernel"])
                        graph = capture_graph(fn)
                        ms = time_graph(graph, iters=args.iters, back_to_back=True)["mean_ms"]
                        del graph
                    except Exception as e:  # noqa: BLE001 -- a config may not compile (LDS) on this arch
                        print(f"  {gemm} {numerics} {cfg}: FAILED {type(e).__name__}: {str(e)[:120]}")
                        continue
                    pf = flops / ms / 1e12
                    print(
                        f"  {gemm} {numerics:4s} {ms:7.3f} ms  {pf:5.2f} PF/s  ceiling/ours {ceil / ms:6.1%}  "
                        f"{kinfo}  {cfg}"
                    )
                    if best is None or ms < best[0]:
                        best = (ms, cfg)
                if best and len(cfgs) > 1:
                    print(
                        f"  BEST {gemm} {numerics} {dist}: {best[0]:.3f} ms ({CEIL[(gemm, numerics)] / best[0]:.1%}) {best[1]}"
                    )
                if gemm == "gemm1" and numerics == "fp8":
                    # share of the second (requant) pass, alone
                    ws = Gemm1Workspace(max_rows, I, g1mod.DEFAULT_FP8.BLOCK_N, dev)
                    gemm1(x, xs, w1, w1s, tile_expert, num_tiles, 10.0, workspace=ws)
                    h = torch.empty((max_rows, I), dtype=x.dtype, device=dev)
                    hs = torch.empty((max_rows,), dtype=torch.float32, device=dev)
                    graph = capture_graph(lambda: quant_h(ws, num_tiles, h, hs))
                    print(f"  quant_h alone {time_graph(graph, iters=args.iters, back_to_back=True)['mean_ms']:.3f} ms")
                    del graph
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
