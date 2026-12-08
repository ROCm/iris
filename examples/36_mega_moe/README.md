# MegaMoE-style expert-parallel MoE layer in Triton + Iris

Work in progress. An EP MoE layer (dispatch → GEMM1 + SwiGLU → GEMM2 → combine) built from Iris device
primitives, following the structure of aiter's FlyDSL MegaMoEV2. Target: MI355X (gfx950), fp8 (OCP e4m3fn)
activations and weights, DeepSeek-V4-like shape (hidden 7168, inter 3072, 384 experts, top-6).

| Step | Status |
|---|---|
| M0 harness (`common/`): seeded routing modes matching aiter's bench, torch reference (bf16 / fp8 per-token × per-channel), graph timing | done |
| M1 primitive probes (`probes/`, results in `probes/RESULTS.md`) | done |
| A1 multi-kernel layer (`a1.py`, `kernels/`): prepare → dispatch → GEMM1 → GEMM2 + scatter → combine | done |
| A2 dispatch ‖ GEMM1 in one persistent kernel; Variant B single kernel | planned |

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

`--gemm torch` swaps in a torch stand-in for the GEMMs; `A1_DEBUG_SYNC=1` syncs and prints between stages.

## Results so far (MI355X, A1, fp8, 8192 tokens per rank, EP8, uniform routing)

Graph replay of the full layer: 6.71 ms (FlyDSL MegaMoEV2: ~4.5 ms four-launch, ~4.2 ms single kernel).
Stages (slowest rank): prepare 0.25, dispatch 0.90, GEMM1 2.65, GEMM2 + scatter 2.78, combine 0.53 ms.
All five routing modes pass at EP2/4/8 with 0 row errors; 1000 graph replays without a stale flag.

## Compiler issues found (worked around here)

- In-kernel system-scope release flags can publish stale data (`probes/RESULTS.md`, "P2 finding"): use
  `kernels/flags.cta_release_fence` / `cta_acquire_fence` around every flag that publishes data.
- The LLVM AMDGPU backend can drop `x & 0xFFFFFF` before a multiply (`kernels/GEMM2_ISSUE.md`): decode
  `recv_src` with `kernels/src_code.slot_of`.
