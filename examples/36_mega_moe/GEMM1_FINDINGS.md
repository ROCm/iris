# GEMM1 (a8w4) on MI355X: what limits it, and whether it is the Triton version

Status 2026-12-08, branch `dev/dasidler/mega-moe` at `7eb9a00d`. MI355X (gfx950, 256 CUs), DSV4 shape
(hidden 7168, inter 3072 → GEMM1 N = 6144 gate+up, 48 experts/rank). Numerics a8w4 (FlyDSL MegaMoEV2's):
fp8 e4m3 activations with E8M0 per 32 columns, MXFP4 weights with E8M0 per 32 along K, SwiGLU, h requantized
per 1x32 in the epilogue.

## 1. Where we are

| | ours (Triton) | FlyDSL MegaMoEV2 four-launch |
|---|---|---|
| Fused stage1 (dispatch ‖ GEMM1), EP8, 8192 tok/rank, slowest rank | 2.99 ms | 2.25–2.30 ms |
| Full layer, graph replay | 4.53 ms | ~4.5 ms |
| GEMM1 tile | 128 rows × 256 w1 rows (128 h cols) × K 256, 4 warps, 1 program/CU | 128 × 512 w1 rows × K 256, 8 waves, 1 CTA/CU |
| Standalone GEMM1, 49,152 rows / 48 experts | 2.06–2.08 ms | (K loop ≈ 95% of hipBLASLt dense fp8, per `~/sdma-run/deepdive/gemm1.md`) |

Current config `gemm1.DEFAULT_A8W4`: `BLOCK_N=128, BLOCK_K=256, num_warps=4, num_stages=2, nonkdim=16,
PRESHUF=True, FAST_EPI=3`; 385 registers (256 VGPR + 129 AGPR), 0 spills, 70 KiB LDS, occupancy 1.
`tl.dot_scaled` lowers to `v_mfma_scale_f32_16x16x128_f8f6f4` only (no dequantize fallback).

Inside the fused kernel (stamps, uniform): ~9,900 GEMM units take 605–615 of 732 CU-ms; 58 µs per unit
without concurrent copies, 64–68 µs next to copies, 53.6 µs standalone.

## 2. What limits the tile

**MFMA ceiling.** The scaled MFMA with an fp8 operand runs at the fp8 rate (32 cycles per 16x16x128):
5.03 PF/s at 2.4 GHz rated; a register-only loop of these MFMAs sustains 3.9–4.1 PF/s. Our GEMM1 does
~2.1 PF/s (42% of rated, ~52% of sustained). The K loop alone runs at about 55% of sustained; the fixed
per-tile cost (prologue + epilogue, from K = 1024 vs 2048 runs) is ~0.16 ms of the 2.06 ms.

**The K loop is not MFMA-bound: the A operand reads from LDS are not overlapped with the MFMAs.**
With B (MXFP4 weights) preshuffled so each lane loads one 16x16x128 operand straight into registers,
A is the only operand still staged through LDS, and Triton/LLVM issue its `ds_read`s and the MFMAs that
consume them back to back (2 LDS reads, wait, 4 MFMAs) instead of prefetching the next A slice.

**Register file.** The fp32 accumulator tile is 128 rows × 256 w1 rows (gate + up) = 32,768 values over
256 lanes (4 warps), i.e. 128 accumulator registers per lane.
In the compiled kernel:
- all 128 MFMAs accumulate in **VGPRs** (`v_mfma_scale... v[124:127], ...`);
- the 129 AGPRs are used only to park MFMA **input operands** (`a[8:15]` as B, `a[0:3]` as A), moved with
  43 `v_accvgpr_*` copies;
- 256 + 129 = 385 registers, occupancy 1 (512 is the per-lane limit).

Why the accumulators are in VGPRs: the LLVM IR Triton emits carries `"amdgpu-agpr-alloc"="0"` on the
kernel. LLVM's AMDGPU attributor adds it when a function has no inline asm touching AGPRs, and instruction
selection then picks the VGPR form of every MFMA (`AMDGPU Prepare AGPR Alloc` / `Rewrite AGPR-Copy-MFMA`
are in this LLVM's pipeline but only use AGPRs as overflow). Triton itself never sets the attribute.

**Experiment: accumulators in AGPRs does not help by itself.** Removing the attribute from Triton's LLVM IR
(`TRITON_KERNEL_OVERRIDE` with the edited `.llir`) puts all 128 accumulators in AGPRs (256 VGPR + 256 AGPR,
no spills, 384 `v_accvgpr` moves):

| GEMM1 a8w4, single GPU, 49,152 rows | ms |
|---|---|
| as compiled (`amdgpu-agpr-alloc=0`, accumulators in VGPRs) | 2.080 / 2.078 (two cold-cache runs) |
| accumulators forced into AGPRs | **2.308** (11% slower) |

So freeing VGPRs does not make the compiler double-buffer A; the missing overlap is an *instruction
scheduling / software pipelining* problem (Triton's AMD stream pipeliner and LLVM's machine scheduler),
not only a register-class one. Script and outputs: `~/sdma-run/agpr_exp/` (run.sh, dump/, dump2/);
offline llc comparison: `~/a2scratch/tune/asm/agpr_test_*.s`.

**Bigger tiles spill.** FlyDSL's 128 × 512 tile (8 waves) halves A traffic and fixed cost per FLOP. In
Triton, BLOCK_N 256 (512 w1 rows) with 8 warps spills 150–240 VGPRs and runs 6.8–11.8 ms.

## 3. Things that did help (already in the code)

| change | GEMM1 standalone | note |
|---|---|---|
| A tile from the >2 GB iris heap: 64-bit scalar base + int32 offsets (`82e9b0d1`) | fused stage1 3.46 → 3.29 ms | heap views get no `pointer_range=32`, so no buffer loads; see memory `triton-heap-no-buffer-ops` |
| preshuffled weight scales | 2.74 → 2.19 ms (w4) | vectorized scale reads |
| `PRESHUF`: MXFP4 weights in MFMA-operand order, loaded straight to registers | 2.29 → 2.16 ms | LDS 134 → 70 KiB |
| `FAST_EPI=3`: native exp/rcp in SwiGLU, plain fp32→fp8 cast (RNE on gfx950, bit-identical to torch on 33.5M values incl. all midpoints) | 2.29 → 2.15 ms | epilogue ~2,180 → ~1,150 instructions |
| both | 2.29 → 2.06 ms | |

Tried without gain: 32x32x64 MFMA (2.14), 3 stages (2.18, 448 regs), 8 warps (2.56), GROUP_M 4/16/24 and
waves_per_eu (±1%), BLOCK_K 128.

## 4. Is it the Triton version? Partly, probably.

Our build: **Triton 3.6.0 at upstream `bcbcabdd` (2026-01-28)**, bundled **LLVM 22.0.0git at `0729a74e`
(2025-12-16)**. Upstream Triton `main` (checked 2026-12-08, `third_party/amd/backend/compiler.py`) has
AMD features our build lacks, several aimed exactly at this problem:

| upstream feature | relevance | in our build |
|---|---|---|
| `schedule_hint="mfma-schedule"` (gfx942/gfx950): an MFMA scheduler on the optimized LLVM IR that interleaves each hot loop's MFMAs with independent memory ops and pins the order with `sched.barrier` | directly targets "LDS reads not overlapped with MFMAs" | no (`schedule_hint` only knows the attention variants) |
| `add_mfma_valu_schedule_pass` on gfx950 by default | epilogue/VALU interleaving | no |
| `cd_regclass` pinning of MFMA accumulators (mentioned with `mfma-schedule`) | choose VGPR/AGPR for accumulators from the kernel | no (only the IR-override hack above) |
| `llvm_cl_opts` compile option ("name=value,…") | pass LLVM scheduler/regalloc options per kernel | no (no LLVM option passthrough) |
| AMD warp specialization lowering (`add_warp_specialize_to_llvm`) | producer/consumer waves inside a CTA, as FlyDSL does | no |

None of these has been tried here; whether they close the ~0.4–0.5 ms GEMM gap is unknown. The AGPR
experiment above says register class alone is not enough, which makes the scheduler work
(`mfma-schedule`) the most promising item.

## 5. Suggested next steps

1. Build upstream Triton `main` in a **separate venv** (keep `iris/env` on 3.6.0) and re-run
   `bench/bench_grouped_gemm.py --numerics a8w4 --gemm gemm1` with `schedule_hint="mfma-schedule"`, with and
   without accumulator pinning; then the EP8 stage1. Check that Iris and the example still work there.
2. If Triton cannot get there: write GEMM1's tile in Gluon (explicit layouts, LDS prefetch and
   register double-buffering under our control; Iris already ships Gluon kernels), 128 × 512 with 8 warps
   like FlyDSL.
3. Separately (~0.2–0.3 ms): the copies take ~2× FlyDSL's CU time and slow GEMM tiles on their XCD by
   10–15%.

## Reproduce

- Standalone GEMM1: `python bench/bench_grouped_gemm.py --numerics a8w4 --dist uniform --gemm gemm1`
  (from `examples/36_mega_moe`, one GPU).
- ISA / register use: `TRITON_KERNEL_DUMP=1 TRITON_DUMP_DIR=<dir>` then read `_gemm1_kernel.amdgcn`
  (`NumVgprs`, `NumAgprs`, `v_mfma... a[` vs `v[`).
- AGPR experiment: `~/sdma-run/agpr_exp/run.sh` (dumps the IR, strips `"amdgpu-agpr-alloc"="0"`, reruns with
  `TRITON_KERNEL_OVERRIDE=1 TRITON_OVERRIDE_DIR=…`).
- Fused-stage1 attribution: `a1.py ... --stage1 fused` with `A1_STAGE1_STAMPS=1` / `A1_STAGE1_TIMING_ONLY`.
