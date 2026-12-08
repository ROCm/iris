#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""
Single-GPU benchmark of the grouped GEMM1 (+SwiGLU, +fp8 requant) and GEMM2 (+weight, local store) kernels
on the DSV4 shape: 49152 rows over 48 local experts (EP8 at 8192 tokens/rank, top-6), CONTRACT.md layout.

Reports CUDA-graph back-to-back time, PF/s over the valid rows, and the dense hipBLASLt ceiling time
divided by ours (measured by bench_gemm.py at M=49152: fp8 rowwise 1.547 / 0.850 ms, bf16 2.666 / 1.411 ms).
For the MXFP4-weight numerics (w4, a8w4) the reference is aiter's Triton a8w4 MoE GEMM on this shape (MI355X,
``aiter/ops/triton/moe/moe_op_gemm_a8w4.py``): ~2.10 ms GEMM1 / ~1.33 ms GEMM2 (2.08-2.12 / 1.31-1.36 ms).

    python examples/36_mega_moe/bench/bench_grouped_gemm.py [--numerics bf16 fp8 w4 a8w4] [--dist uniform skew]
        [--sweep]
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.reference import fp8_dtype, quant_act, quant_fp8_rowwise, quant_mxfp4  # noqa: E402
from common.timing import capture_graph, time_graph  # noqa: E402
from kernels import gemm1 as g1mod  # noqa: E402
from kernels import gemm2 as g2mod  # noqa: E402
from kernels.gemm1 import (  # noqa: E402
    BM,
    Gemm1Config,
    Gemm1Workspace,
    gemm1,
    layout_from_counts,
    quant_h,
    swizzle_mx_scale,
)
from kernels.gemm2 import Gemm2Config, gemm2  # noqa: E402

H, I, E_LOC, ROWS = 7168, 3072, 48, 49152
CEIL = {("gemm1", "fp8"): 1.547, ("gemm2", "fp8"): 0.850, ("gemm1", "bf16"): 2.666, ("gemm2", "bf16"): 1.411}
# MXFP4 weights: aiter's Triton a8w4 MoE GEMM on this shape (midpoints of 2.08-2.12 / 1.31-1.36 ms)
CEIL.update({(g, n): t for n in ("w4", "a8w4") for g, t in (("gemm1", 2.10), ("gemm2", 1.335))})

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
# MXFP4 weights (tl.dot_scaled): B is half the bytes, so wider N tiles / deeper pipelines fit in 160 KiB of LDS.
_G1_MX = [  # earlier rounds: BLOCK_K 128 (3-4 stages) 3.4-3.9 ms, BLOCK_N 256 2.5-3.7 ms, 4 warps 2.5-2.7 ms
    Gemm1Config(BLOCK_N=128, BLOCK_K=256, num_stages=2, programs_per_cu=1),
    Gemm1Config(BLOCK_N=128, BLOCK_K=256, num_stages=2, programs_per_cu=1, SWIZZLE_SCALE=True),
    Gemm1Config(BLOCK_N=128, BLOCK_K=256, num_stages=2, programs_per_cu=1, matrix_instr_nonkdim=32, SWIZZLE_SCALE=True),
    Gemm1Config(BLOCK_N=128, BLOCK_K=256, num_stages=2, programs_per_cu=1, SWIZZLE_SCALE=True, GROUP_M=4),
    Gemm1Config(BLOCK_N=128, BLOCK_K=256, num_stages=2, programs_per_cu=1, SWIZZLE_SCALE=True, GROUP_M=16),
    Gemm1Config(BLOCK_N=128, BLOCK_K=256, num_stages=2, programs_per_cu=1, SWIZZLE_SCALE=True, waves_per_eu=2),
]
G1_SWEEP["w4"] = _G1_MX
G1_SWEEP["a8w4"] = [
    g1mod.DEFAULT_A8W4,  # + PRESHUF (B without LDS) and FAST_EPI 3
    replace(g1mod.DEFAULT_A8W4, FAST_EPI=0),
    Gemm1Config(BLOCK_N=128, BLOCK_K=256, num_stages=2, programs_per_cu=1, num_warps=4, SWIZZLE_SCALE=True),
    Gemm1Config(
        BLOCK_N=128,
        BLOCK_K=256,
        num_stages=2,
        programs_per_cu=1,
        num_warps=4,
        matrix_instr_nonkdim=32,
        SWIZZLE_SCALE=True,
    ),
    Gemm1Config(BLOCK_N=128, BLOCK_K=256, num_stages=2, programs_per_cu=1, matrix_instr_nonkdim=32, SWIZZLE_SCALE=True),
    Gemm1Config(BLOCK_N=128, BLOCK_K=256, num_stages=2, programs_per_cu=1, SWIZZLE_SCALE=True),
    Gemm1Config(BLOCK_N=128, BLOCK_K=256, num_stages=2, programs_per_cu=1, matrix_instr_nonkdim=32),
    Gemm1Config(BLOCK_N=128, BLOCK_K=256, num_stages=2, programs_per_cu=1, num_warps=4, SWIZZLE_SCALE=True, GROUP_M=4),
]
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
_G2_MX = [
    Gemm2Config(BLOCK_N=256, BLOCK_K=256, num_stages=2, programs_per_cu=1, matrix_instr_nonkdim=32),
    Gemm2Config(BLOCK_N=256, BLOCK_K=256, num_stages=2, programs_per_cu=1, matrix_instr_nonkdim=32, SWIZZLE_SCALE=True),
    Gemm2Config(BLOCK_N=256, BLOCK_K=256, num_stages=2, programs_per_cu=1, SWIZZLE_SCALE=True),
    Gemm2Config(BLOCK_N=512, BLOCK_K=128, num_stages=3, programs_per_cu=1),
    Gemm2Config(BLOCK_N=512, BLOCK_K=128, num_stages=3, programs_per_cu=1, matrix_instr_nonkdim=32),
    Gemm2Config(BLOCK_N=512, BLOCK_K=128, num_stages=2, programs_per_cu=1, matrix_instr_nonkdim=32),
    Gemm2Config(BLOCK_N=256, BLOCK_K=256, num_stages=2, programs_per_cu=1, num_warps=4),
    Gemm2Config(
        BLOCK_N=256,
        BLOCK_K=256,
        num_stages=2,
        programs_per_cu=1,
        num_warps=4,
        matrix_instr_nonkdim=32,
        SWIZZLE_SCALE=True,
    ),
]
G2_SWEEP["w4"] = _G2_MX
G2_SWEEP["a8w4"] = [  # BLOCK_K 256: the GEMM1 epilogue writes h's scales preshuffled at I % 256 == 0
    Gemm2Config(BLOCK_N=256, BLOCK_K=256, num_stages=2, programs_per_cu=1, matrix_instr_nonkdim=32, SWIZZLE_SCALE=True),
    Gemm2Config(BLOCK_N=256, BLOCK_K=256, num_stages=2, programs_per_cu=1, SWIZZLE_SCALE=True),
    Gemm2Config(BLOCK_N=256, BLOCK_K=256, num_stages=2, programs_per_cu=1, num_warps=4, SWIZZLE_SCALE=True),
    Gemm2Config(
        BLOCK_N=256,
        BLOCK_K=256,
        num_stages=2,
        programs_per_cu=1,
        num_warps=4,
        matrix_instr_nonkdim=32,
        SWIZZLE_SCALE=True,
    ),
    Gemm2Config(
        BLOCK_N=256,
        BLOCK_K=256,
        num_stages=2,
        programs_per_cu=1,
        matrix_instr_nonkdim=32,
        SWIZZLE_SCALE=True,
        GROUP_M=16,
    ),
    Gemm2Config(BLOCK_N=256, BLOCK_K=256, num_stages=2, programs_per_cu=1, matrix_instr_nonkdim=32),
]


def mxfp4_weights(w):
    """Per-expert aiter per_1x32 MXFP4 (bounded temporaries)."""
    qs = [quant_mxfp4(w[i]) for i in range(w.shape[0])]
    return torch.stack([q for q, _ in qs]), torch.stack([s for _, s in qs])


def expert_counts(dist: str, gen) -> list[int]:
    if dist == "uniform":
        return [ROWS // E_LOC] * E_LOC
    # skew: one hot expert with 1/8 of the rows, the rest spread unevenly (not multiples of BM)
    hot = ROWS // 8
    p = torch.rand(E_LOC - 1, generator=gen) ** 2 + 0.05
    rest = torch.multinomial(p / p.sum(), ROWS - hot, replacement=True, generator=gen)
    counts = torch.bincount(rest, minlength=E_LOC - 1).tolist()
    return [hot] + counts


def qm_of(numerics: str) -> int:
    return {"bf16": g1mod.QM_BF16, "fp8": g1mod.QM_FP8, "w4": g1mod.QM_W4, "a8w4": g1mod.QM_A8W4}[numerics]


def kernel_info(k):
    import re

    k._init_handles()
    mfma = sorted(set(re.findall(r"v_mfma\w*", k.asm["amdgcn"])))
    return f"regs={k.n_regs} spills={k.n_spills} lds={k.metadata.shared // 1024}KiB mfma={','.join(mfma)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--numerics", nargs="+", default=["bf16", "fp8"], help="bf16 fp8 w4 a8w4")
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
            elif numerics in ("w4", "a8w4"):
                x, xs = quant_act(x_bf, numerics, f8)
                w1, w1s = mxfp4_weights(w1_bf)
                w2, w2s = mxfp4_weights(w2_bf)
                swz = {id(w1s): swizzle_mx_scale(w1s), id(w2s): swizzle_mx_scale(w2s)}
            else:
                x, xs, w1, w1s, w2, w2s = x_bf, None, w1_bf, None, w2_bf, None
            h_ref = None

            def wscale(t, cfg):  # preshuffled MXFP4 scales for SWIZZLE_SCALE configs
                return swz[id(t)] if cfg is not None and cfg.SWIZZLE_SCALE else t

            for gemm in args.gemm:
                ceil = CEIL[(gemm, numerics)]
                flops = 2 * ROWS * (2 * I if gemm == "gemm1" else H) * (H if gemm == "gemm1" else I)
                if gemm == "gemm1":
                    cfgs = G1_SWEEP[numerics] if args.sweep else [g1mod.default_config(qm_of(numerics))]
                else:
                    cfgs = G2_SWEEP[numerics] if args.sweep else [g2mod.default_config(qm_of(numerics))]
                best = None
                for cfg in cfgs:
                    try:
                        if gemm == "gemm1":
                            qm = g1mod.quant_mode(x.dtype, w1.dtype, xs)
                            bn = (cfg or g1mod.default_config(qm)).BLOCK_N
                            ws = Gemm1Workspace(max_rows, I, bn, dev) if numerics in ("fp8", "w4") else None
                            h = torch.empty((max_rows, I), dtype=x.dtype, device=dev)
                            if numerics == "a8w4":
                                hs_shape = (max_rows // 32, I) if g1mod.h_scale_swizzled(I) else (max_rows, I // 32)
                                hs = torch.empty(hs_shape, dtype=torch.uint8, device=dev)
                            else:
                                hs = torch.empty((max_rows,), dtype=torch.float32, device=dev)

                            w1c = g1mod.preshuffle_w4(w1) if cfg is not None and cfg.PRESHUF else w1

                            def fn(cfg=cfg, ws=ws, h=h, hs=hs, w1c=w1c):
                                gemm1(x, xs, w1c, wscale(w1s, cfg), tile_expert, num_tiles, 10.0, h=h, h_scale=hs,
                                      workspace=ws, config=cfg)  # fmt: skip

                            fn()
                            kinfo = kernel_info(g1mod.LAST["kernel"])
                            h_ref = (h, hs if numerics != "bf16" else None)
                        else:
                            if h_ref is None:
                                h_ref = gemm1(x, xs, w1, w1s, tile_expert, num_tiles, 10.0)
                            out = torch.empty((max_rows, H), dtype=torch.bfloat16, device=dev)

                            def fn(cfg=cfg, out=out):
                                gemm2(h_ref[0], h_ref[1], w2, wscale(w2s, cfg), tile_expert, num_tiles, weight,
                                      out=out, config=cfg)  # fmt: skip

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
                if gemm == "gemm1" and numerics in ("fp8", "w4"):
                    # share of the second (requant) pass, alone
                    ws = Gemm1Workspace(
                        max_rows, I, g1mod.default_config(g1mod.quant_mode(x.dtype, w1.dtype)).BLOCK_N, dev
                    )
                    gemm1(x, xs, w1, w1s, tile_expert, num_tiles, 10.0, workspace=ws)
                    h = torch.empty((max_rows, I), dtype=x.dtype, device=dev)
                    hs = torch.empty((max_rows,), dtype=torch.float32, device=dev)
                    graph = capture_graph(lambda: quant_h(ws, num_tiles, h, hs))
                    print(f"  quant_h alone {time_graph(graph, iters=args.iters, back_to_back=True)['mean_ms']:.3f} ms")
                    del graph
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
