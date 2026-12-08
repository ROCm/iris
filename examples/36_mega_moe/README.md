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

`--stage1 fused` runs A2 (needs `--gemm triton`; `--producers P`, `--chunk`, `--claim`; `A1_STAGE1_STAMPS=1` adds
per-program s_memrealtime stamps to the JSON). `--gemm torch` swaps in a torch stand-in for the GEMMs; `A1_DEBUG_SYNC=1` syncs and prints between stages.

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
