# MegaMoE-style expert-parallel MoE layer in Triton + Iris

Work in progress. An EP MoE layer (dispatch → GEMM1 + SwiGLU → GEMM2 → combine) built from Iris device
primitives, following the structure of aiter's FlyDSL MegaMoEV2. Target: MI355X (gfx950), fp8 (OCP e4m3fn)
activations and weights, DeepSeek-V4-like shape (hidden 7168, inter 3072, 384 experts, top-6).

| Step | Status |
|---|---|
| M0 harness (`common/`): seeded routing modes matching aiter's bench, torch reference (bf16 / fp8 per-token × per-channel), graph timing | done |
| M1 primitive probes (`probes/`, results in `probes/RESULTS.md`) | done |
| A1 multi-kernel layer (`a1.py`, `kernels/`): prepare → dispatch → GEMM1 → GEMM2 + scatter → combine | done |
| A2 dispatch ‖ GEMM1 in one persistent kernel (`a1.py --stage1 fused`, `kernels/stage1_fused.py`) | done |
| MXFP4 weights: `--numerics w4` (fp8 per-token x) and `a8w4` (FlyDSL's a8w4: fp8 x + 1x32 E8M0), `tl.dot_scaled` | done |
| Variant B single kernel | planned |

`CONTRACT.md` fixes the buffer layout shared by the kernels.

## Running

```bash
# A1 layer, checked against the reference and timed (8 GPUs, 8192 tokens per rank, fp8)
cd examples/36_mega_moe
torchrun --nproc_per_node=8 a1.py --shape dsv4 --tokens 8192 --route all --numerics fp8 --gemm triton \
    --ref local --heap 16 --replays 1,2,1000

# tests (2 or 4 ranks)
python tests/run_tests_distributed.py tests/examples/test_mega_moe_a1.py --num_ranks 2
```

`--stage1 fused` runs A2 (needs `--gemm triton`; `--producers P`, `--chunk`, `--s1-head`, `--claim`, `--s1-role`;
`A1_STAGE1_STAMPS=1` adds per-program s_memrealtime stamps, per-unit times and per-XCD counts to the JSON;
`A1_STAGE1_COPY_CM=<load>,<store>` sets the copies' cache modifiers; `A1_G1_CFG="PRESHUF=0,FAST_EPI=0"` overrides
GEMM1 config fields; `A1_STAGE1_TIMING_ONLY=<bits>` disables parts for attribution). `--gemm torch` swaps in a torch stand-in for the GEMMs; `A1_DEBUG_SYNC=1` syncs and prints between stages.

## Results so far (MI355X, A1, fp8 GEMMs, 8192 tokens per rank, EP8, uniform routing)

| combine payload | full-layer graph replay | dispatch | GEMM1 | GEMM2 + scatter | combine |
|---|---|---|---|---|---|
| bf16 (default) | 6.11 ms | 0.95 | 2.67 | 2.02 | 0.36 |
| fp8, 1 scale / 128 cols (`--payload fp8`) | 5.91 ms | 0.95 | 2.69 | 1.87 | 0.37 |

FlyDSL MegaMoEV2 on the same node type: ~4.5 ms (four launches), ~4.2 ms (single kernel). Stage times are the
slowest rank's. Rows inside an expert segment are interleaved by source (`CONTRACT.md`); source-major rows made
GEMM2 + scatter 2.8-6.6 ms. All five routing modes pass at EP2/4/8 with 0 row errors; 1000 graph replays
without a stale flag.

## A2: fused stage1 (MI355X, EP8, 8192 tokens per rank, fp8, P = 64 producers, chunk 64)

One persistent kernel, grid 256 (1 program per CU: 147 KiB LDS, 195 VGPRs, asserted from the compiled kernel).
The first P arrival tickets copy rows (static chunk round-robin) and publish per-m-tile row counts
(`TILE_READY`); every program then claims GEMM1 tiles m-tile-major from one counter and waits per m-tile.
Stage time = slowest rank, ms; A1 = dispatch + wait_dispatch + gemm1.

| route | A1 | fused stage1 |
|---|---|---|
| uniform | 3.63 | 3.27 |
| hot-rank0 | 11.66 | 8.24 |
| rank-balanced-hot | 3.67 | 3.37 |
| rank-balanced-last | 3.35 | 2.98 |
| rank-mixed-skew | 3.68 | 3.29 |

Full-layer graph replay, uniform: 5.83 ms (bf16 payload; A1 6.09) and 5.53 ms (fp8 payload; A1 5.86). EP4: stage1
4.0-4.2 ms vs 5.5 ms; replay 8.23 / 6.86 ms vs 9.52 / 8.14 ms. All routes pass at EP2/4/8, 1000 replays clean.

Where the time goes (uniform, stamps and `A1_STAGE1_TIMING_ONLY` runs): GEMM1 alone in this kernel takes 2.2-2.5 ms;
the copies take ~1.3 ms of 64 programs and slow the GEMM programs running beside them (~35% per tile while copies
run); consumers wait ~0.17 ms on average, mostly for the first tiles. Fences in all waves (`--fence all`) cost
another 0.34 ms, see below. P = 48-64 is best (96: 3.44, 128: 3.55; P = 32 starves the copy: 4.56 vs 3.68 at
P = 64, both with all-wave fences); chunk 32-128 within 0.1 ms;
per-XCD work counters left a 1.5 ms tail (no stealing between XCDs), so the claim is global.

## MXFP4 weights (`--numerics w4 | a8w4`, MI355X)

Formats (`CONTRACT.md`, `common/reference.py`): weights MXFP4 = packed e2m1 + one E8M0 per 32 along K, from aiter's
torch `per_1x32` fp4 quantizer (`ceil_pow2(amax / 6)`, RNE; `reference.quant_mxfp4` is bit-identical to it).
`w4` keeps the fp8 F1 activations (per-token scale, h requantized per row). `a8w4` matches FlyDSL MegaMoEV2: x in fp8
with 1x32 E8M0 scales (FlyDSL prepare rounding, `ceil_pow2(amax * fp32(1/448))`; 7,168 + 224 B per dispatched row),
h requantized per 1x32 inside the GEMM1 epilogue with FlyDSL's GEMM1 rounding (no `quant_h`, no bf16 scratch), GEMM2
takes h's scales (written preshuffled, FlyDSL's `_s1_osd` layout). Both GEMMs use `tl.dot_scaled(..., "e4m3", w,
w_scale, "e2m1")`, which compiles to `v_mfma_scale_f32_16x16x128_f8f6f4` / `32x32x64` (checked in the ISA; no
dequant path). Weight scales are preshuffled into aiter's gfx950 layout (`gemm1.swizzle_mx_scale`) where the config
uses BLOCK_K 256: vectorized scale reads, the largest single step (w4 GEMM1 2.74 -> 2.19 ms). a8w4 uses 4 warps so
the 1 KiB activation-scale tile per K step takes the async LDS path (2 B per thread with 8 warps does not).

Single GPU, DSV4 shape, 49,152 rows over 48 experts, uniform (`bench/bench_grouped_gemm.py`, ms; GEMM1 includes
`quant_h` for fp8/w4):

| | fp8 | w4 | a8w4 | aiter a8w4 Triton (`moe_gemm_a8w4`) |
|---|---|---|---|---|
| GEMM1 + SwiGLU + requant | 2.38 | 2.18 | 2.23 | 2.08-2.12 |
| GEMM2 + weight | 1.27 | 1.09 | 1.17 | 1.31-1.36 |

Configs (all 1 program per CU, no spills): GEMM1 w4 BN 128 / BK 256 / 2 stages / 8 warps / 16x16x128, 228 VGPRs,
132 KiB LDS; GEMM1 a8w4 the same with 4 warps, 393 VGPRs, 134 KiB; GEMM2 w4 BN 512 / BK 128 / 3 stages / 8 warps /
32x32x64, 244 VGPRs, 150 KiB; GEMM2 a8w4 BN 256 / BK 256 / 2 stages / 4 warps / 16x16x128, 332 VGPRs, 134 KiB.
Accuracy: MXFP4 weights cost ~0.23-0.25 rel-L2 vs the fp32 golden output with these random weights (0.116 per
weight tensor); the kernels add <= 2.5e-2 (w4, mostly the fp8 payload) and <= 4e-3 (a8w4) on top of the same-numerics
reference.

EP8, 8192 tokens per rank, uniform, `--stage1 fused --payload fp8` (slowest rank, ms; all five routes pass, 1000
graph replays clean for w4 and a8w4):

| | quant + prepare | stage1 (dispatch ‖ GEMM1) | GEMM2 + scatter | combine | full-layer replay |
|---|---|---|---|---|---|
| fp8 | 0.42 | 3.33 | 1.77 | 0.28 | 5.54 |
| w4 | 0.39 | 2.95 | 1.92 | 0.30 | 5.33 |
| a8w4 | 0.37 | 3.56 | 1.62 | 0.27 | 5.46 |
| FlyDSL MegaMoEV2 a8w4 | ~0.155 | 2.25-2.30 | ~2.2 (incl. combine) | | ~4.5 |

Prepare as three Triton kernels (`kernels/prepare.py`: block histograms; count exchange + scan of the block
histograms; stable counting sort + plan, bit-identical to the torch version `prepare_torch`): prepare stage
0.05-0.06 ms instead of 0.31-0.33 (quant separate, ~0.04), a8w4 uniform full-layer replay 4.91 ms instead of 5.28
(same HEAD, all five routes pass, 1000 replays clean).

### Stage1 tuning (a8w4, MI355X, EP8, 8192 tokens per rank, `--payload fp8`)

Slowest-rank stage1 / full-layer graph replay, ms, same node (mi355x-thor-2):

| route | before | after |
|---|---|---|
| uniform | 3.37 / 4.92 | 2.96 / 4.55-4.62 |
| hot-rank0 | 7.83 / 11.82 | 7.15 / 11.19 |
| rank-balanced-hot | 3.41 / 4.97 | 2.98-3.01 / 4.62-4.65 |
| rank-balanced-last | 3.09 / 4.63 | 2.72-2.77 / 4.25-4.29 |
| rank-mixed-skew | 3.32 / 4.96 | 2.95 / 4.57-4.62 |

w4 / fp8 unchanged (uniform stage1 2.87 / 3.21, replay 4.92 / 5.05). What changed:

* GEMM1 a8w4 (`gemm1.DEFAULT_A8W4`): `PRESHUF` (w1 in `preshuffle_w4` layout: one 16-byte load per lane is a
  16x16x128 B operand, so Triton's LDS bypass loads B straight into registers; LDS 134 -> 70 KiB, the A ds_reads get
  batched instead of one 2-read / 4-MFMA bubble per A operand) and `FAST_EPI = 3` (SwiGLU with native exp / rcp
  instead of an IEEE division; no software e4m3 rounding: gfx950's fp32 -> e4m3fn cast is
  `v_cvt_scalef32_pk_fp8_f32`, RNE, bit-identical on 150 M values). Standalone (49,152 rows): 2.29 -> 2.06 ms; the
  per-tile fixed cost (prologue + epilogue, from K = 1024 vs 2048 runs) 0.29 -> 0.16 ms.
* Copies: 16-byte remote stores (`iris.store(..., hint=(1, 16))`; they were one dword each), non-temporal loads /
  stores (`copy_cm=".cg,.cs"`), first producer round with 32-entry units (`head=32`): mean consumer start wait
  200 -> 115 us.

Where the time goes (uniform, slowest rank, `A1_STAGE1_STAMPS=1`, kernel 2.86 ms x 256 CUs = 732 CU-ms): GEMM
units 605-615 CU-ms (9,900 units of 128 x 256 x 7168: 58 us each with no copies running, 64-68 us while the copies run,
vs 53.6 us standalone), copies ~64 programs x ~1.1 ms = 70 CU-ms (done at 1.1-1.8 ms), start wait 192 x 0.115 =
22 CU-ms, claim + tile wait + acquire 1.4 us per unit (14 CU-ms), end spread ~55 us.

Measured and not kept: BLOCK_N 256 / 8 warps (B in registers needs 64+ VGPRs per stage: 150-240 spilled VGPRs,
3-5x slower); 8 warps at BLOCK_N 128 (2.56 ms); 32x32x64 MFMA (+4%); 3 stages (+6%); GROUP_M 4/16/24 (+-1%);
`waves_per_eu`; per-XCD work counters (units 5-8% faster but the XCDs finish up to 1.5 ms apart, also with a shared
global tail of 2-8 rounds, `--claim xcd-tail`); producers by pid spread over all XCDs (`--s1-role pid`: units next to
the copies 93 us instead of 64-68: the interference is per XCD) or packed onto whole XCDs (`--s1-role packed`: units
unaffected, but 64 producers on 2 XCDs copy in 2.1-2.4 ms; 96 on 3 XCDs: 1.4-1.7 ms, stage1 3.07); P 32 / 48 / 96
(48 within noise of 64); 16 rows per copy block.

MFMA ceiling: `v_mfma_scale_f32_16x16x128_f8f6f4` with an fp8 operand runs at the fp8 rate (8 passes = 32 cycles,
65,536 FLOP): 2,048 FLOP/clk/SIMD, 5.03 PFLOP/s at 2.4 GHz; a register-only loop of these MFMAs sustains
3.9-4.1 PFLOP/s on MI355X (clock under load). GEMM1 alone at 2.06 ms is 2.10 PFLOP/s: 42% of 5.03 / 52% of the
sustained rate; its K loop alone (per 256 of K, all tiles) runs at ~55% of the sustained rate.

Open: the gap to FlyDSL's 2.25-2.30 ms stage1 is mostly the GEMM tile (58-68 us per 128 x 256 unit in the kernel vs
~53 us for half of FlyDSL's 128 x 512 unit; Triton holds the 128 fp32 accumulators per lane in arch VGPRs at 1 wave
per SIMD, so the A operands from LDS are single-buffered) and the copies (~2x FlyDSL's 32 producers' CU time, and
they slow the GEMM programs on their XCDs by 10-15%). GEMM2 + scatter does not get faster with w4 (scatter bound).

## Compiler issues found (worked around here)

- In-kernel system-scope release flags can publish stale data (`probes/RESULTS.md`, "P2 finding"): use
  `kernels/flags.cta_release_fence` / `cta_acquire_fence` around every flag that publishes data.
- The LLVM AMDGPU backend can drop `x & 0xFFFFFF` before a multiply (`kernels/GEMM2_ISSUE.md`): decode
  `recv_src` with `kernels/src_code.slot_of`.
- A loop whose trip depends on a scalar `tl.atomic_add` result (one lane does the atomic, LDS broadcast) can be
  compiled into an irreducible, exec-masked loop (`%irr.guard`) in which lane 0 and the other lanes run the body's
  `s_barrier`s on different paths: the CTA hangs. Seen in the fused stage1's producer claim loop (even with the
  result moved to an SGPR with `v_readfirstlane`); producers use a static round-robin instead. Check the ISA for
  `irr.guard` after changing a claim loop.
- `cta_release_fence` / `cta_acquire_fence` run `buffer_wbl2` / `buffer_inv` in every wave; one wave is enough
  (the caches are per CU / per XCD). `kernels/flags.cta_release_fence_1w` / `cta_acquire_fence_1w`: 0 stale in the
  P2 detector (`probes/p1_p2_flag_handoff.py --fix prod1w|both1w`, 4 ranks, 4 and 8 warps); 0.34 ms less in A2.
