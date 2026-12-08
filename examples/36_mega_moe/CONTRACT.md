# A1 data contract (shared by kernels/; change only by agreement)

Notation: `world` ranks, `E` experts total, `E_loc = E // world` (expert `e` lives on rank `e // E_loc`,
local id `e % E_loc`), `H` hidden, `I` inter, `K` topk, `T_r` tokens on rank r, `BM = 128` m-tile rows.
Numerics (`common/reference.py`): `bf16`; `fp8` F1 (per-token act scale, per-output-channel weight scale, GEMM1
output requantized per row); `w4` (as fp8 F1 but MXFP4 weights); `a8w4` (FlyDSL MegaMoEV2's a8w4: fp8 activations
with one E8M0 scale per 32 columns, MXFP4 weights, GEMM1 output requantized per 1x32 in the GEMM1 epilogue).
MXFP4 = e2m1 values packed two per byte along K (element 2i in the low nibble) + one E8M0 byte per 32 K elements,
quantized like aiter's `per_1x32` fp4 quantizer (`ceil_pow2(amax / 6)`). E8M0 byte `e` = `2**(e - 127)`.
All cross-rank buffers live on the iris symmetric heap.

## Receive side (destination rank d), written by dispatch, read by GEMM1/GEMM2

Rows are grouped by local expert; each expert's segment starts at a multiple of `BM` (padded).
Inside a segment, each source's rows are in (token, k) order, and sources are interleaved round-robin: round i
holds the i-th row of every source that has one, in source order (`prepare(..., interleave=True)`, the default).
With source-major order instead (`interleave=False`), the GEMM2 tiles in flight all send to one source over one
link; at EP8, 8192 tokens/rank, fp8 that made GEMM2 + scatter 2.8-6.6 ms instead of 1.9-2.0 ms.

| buffer | shape / dtype | meaning |
|---|---|---|
| `recv_x` | `[MAX_ROWS, H]` bf16 or fp8 | token rows |
| `recv_scale` | `[MAX_ROWS]` fp32 | per-row act scale (fp8, w4; 1.0 for bf16) |
| `recv_scale` (a8w4) | `[MAX_ROWS, H/32]` uint8 (copied as int32 `[MAX_ROWS, H/128]`) | E8M0 act scales of the row, row-major, natural k order (`prepare.quant_mxfp8`) |
| `recv_src` | `[MAX_ROWS]` int32 | `src_rank * 2**24 + token * K + k`, `-1` on pad rows; decode per lane with `kernels/src_code.slot_of` (GEMM2_ISSUE.md) |
| `recv_weight` | `[MAX_ROWS]` fp32 | routing weight of (token, k); 0 on pad rows |
| `tile_expert` | `[MAX_TILES]` int32 | local expert of m-tile `t` (rows `t*BM .. t*BM+BM-1`); `-1` past the last tile |
| `num_tiles` | `[1]` int32 | valid m-tiles (device scalar; kernels launch on `MAX_TILES` and exit early) |

`MAX_ROWS = world * max(T) * K + E_loc * (BM - 1)`, rounded up to `BM`; `MAX_TILES = MAX_ROWS // BM`.
Bytes per dispatched row at H = 7168: bf16 14,336; fp8 / w4 7,168 + 4; a8w4 7,168 + 224 (FlyDSL: 7,168 + 224).

## GEMM1 (local): `h = swiglu(recv_x @ w1[e].T)`
- `w1`: `[E_loc, 2I, H]` in kernel layout `interleave_gate_up(group=16)` (16 gate rows, 16 up rows, ...),
  fp8 with `w1_scale [E_loc, 2I]` (same interleave) or bf16. MXFP4 (w4, a8w4): packed uint8 `[E_loc, 2I, H/2]` +
  E8M0 `w1_scale [E_loc, 2I, H/32]` (same row interleave), or with `Gemm1Config.SWIZZLE_SCALE` (the tuned default)
  preshuffled `[E_loc, 2I/32, H]` (`gemm1.swizzle_mx_scale`, aiter's gfx950 `shuffle_scale_moe` layout).
- out `h`: `[MAX_ROWS, I]` bf16, or fp8 + `h_scale`: `[MAX_ROWS]` fp32 (fp8, w4) or E8M0 uint8 (a8w4) in the
  preshuffled `[MAX_ROWS/32, I]` layout when `I % 256 == 0` (`gemm1.swizzled_scale_offset`, the layout of FlyDSL's
  `_s1_osd`), else row-major `[MAX_ROWS, I/32]`. Pad rows: anything (never sent).
- fp8 and w4 need scratch `Gemm1Workspace` (bf16 `h_tmp [MAX_ROWS, I]`, `amax [MAX_ROWS, I/BLOCK_N]`); pre-allocate it
  for graph capture. a8w4 needs none (the 1x32 requant is tile-local).

## GEMM2 + scatter: `y = recv_weight * (h @ w2[e].T)`, sent to its source
- `w2`: `[E_loc, H, I]`, fp8 with `w2_scale [E_loc, H]` or bf16; MXFP4: packed `[E_loc, H, I/2]` + E8M0
  `w2_scale [E_loc, H, I/32]` or preshuffled `[E_loc, H/32, I]` (`Gemm2Config.SWIZZLE_SCALE`). a8w4 reads `h_scale` in
  the layout GEMM1 wrote.
- Row with `recv_src = s*2**24 + j` is stored with `iris.store` into `combine_buf[j, :]` on rank `s`.
- `combine_buf`: symmetric, `[MAX_T * K, H]` bf16 (slot `token*K + k`).
- fp8 payload (`--payload fp8`): `combine_buf` is fp8 e4m3fn and `combine_scale` `[MAX_T * K, H // 128]` fp32 (one
  scale per 128 columns, `scale = amax / 448`), both symmetric; 7,392 B per row at H = 7168 instead of 14,336.

## Combine (rank r)
`out[t] = sum_k combine_buf[t*K + k]` (dequantized for an fp8 payload) in fp32 over `k` with `ids[t, k] != -1`, stored bf16 `[T_r, H]`.

## Sync in A1
Kernel boundaries order local work only. Cross-rank points: counts → plan; plan ready → dispatch writes;
dispatch done → GEMM1; GEMM2 scatter done → combine. Every in-kernel flag that publishes data uses
`cta_release_fence` / `cta_acquire_fence` (probes/RESULTS.md, "P2 finding"); flags carry an epoch and are
compared by equality, so graph replays need no memset.

## Sync in A2 (`--stage1 fused`, `kernels/stage1_fused.py`)
dispatch ‖ GEMM1 in one persistent kernel; the dispatch-done barrier is replaced by per-m-tile counters.

| buffer | shape / dtype | meaning |
|---|---|---|
| `tile_rows` (plan) | `[MAX_TILES]` int32, local | valid (non-pad) rows of m-tile `t` on this rank; 0 past the last tile |
| `TILE_READY` | `[2, MAX_TILES]` int32, symmetric | rows of m-tile `t` that have landed; slot `epoch & 1` is this call's |

A source adds its rows of tile `t` to `TILE_READY[epoch & 1][t]` on the destination (release, system scope, after
`cta_release_fence`, one add per chunk of rows and tile). GEMM1 of tile `t` starts when the counter equals
`tile_rows[t]` (then `cta_acquire_fence`). Each call zeroes the other parity's slot locally; see the module
docstring for why no peer can write it until the next call.

