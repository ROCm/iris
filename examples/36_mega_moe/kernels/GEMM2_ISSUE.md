# GEMM2 scatter fault at hidden 7168 (resolved 2026-12-08)

## Symptom
`a1.py --gemm triton` at the DSV4 shape faulted (`hipErrorIllegalAddress`) or hung in the GEMM2 stage; hidden
<= 4096 passed. Single GPU, `gemm2` scatter mode faulted for `cur_rank != 0` when Triton used global (not buffer)
loads, which is the path A1 gets because its inputs live in the 8 GiB iris heap (not "within 2 GB").

## Cause 1: LLVM AMDGPU drops a 24-bit mask (compiler bug)
`j = where(src >= 0, src & 0xFFFFFF, 0)` then `out + j * H` (H = 7168): Triton's LLVM IR is correct, but for the
row whose store is in its own branch the backend emits `v_mad_u64_u32` on the raw `src`, without the
`v_and_b32 0xffffff`. With rank r > 0 in bits 24+, the address is off by `r * 2**24 * 14336` bytes.
Reproduces with plain `llc` (Triton LLVM 0729a74e) on gfx90a/gfx942/gfx950 from an 18-line IR file:
`~/sdma-run/mad24_repro/mad24_div.ll`; Triton-level repro `~/sdma-run/a1scratch/epi_repro.py`.
Hidden 256 hid it (the multiply becomes a shift); rank 0 hid it (no high bits).

Workaround: `kernels/src_code.py::slot_of` does the mask in inline asm. Use it for every per-lane decode of
`recv_src`. Uniform (scalar) decodes compile to `s_and` and are not affected.

## Cause 2: `_work_to_tile` partial last group (our bug)
`kernels/gemm1.py::_work_to_tile` did not shrink the last `GROUP_M` group, so with more than one n-tile some
work ids mapped past `num_tiles` (reading `tile_expert = -1` and `recv_src` past the end) and some tiles were
skipped. Fixed (group size `min(num_tiles - first_m, GROUP_M)`); A1's `GROUP_M=1` override removed.

## Verified after the fix
- `tests/examples/test_mega_moe_{reference,gemm,a1,probes}.py` pass at 2 and 4 ranks (gemm scatter test now
  also runs at hidden 7168 / inter 3072).
- A1 DSV4 EP4, 1024 tok/rank, all routes, fp8 and bf16, triton GEMMs: PASS; 1000 graph replays, 0 failures.
