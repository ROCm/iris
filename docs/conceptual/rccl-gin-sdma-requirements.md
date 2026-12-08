# RCCL GIN anvil SDMA: what Iris's copy-engine ops need

Iris's fused copy-engine ops (`all_gather_matmul_copy_engine`,
`matmul_all_gather_copy_engine`) let the SDMA engines move tiles while the
compute units run a persistent tritonBLAS GEMM. Their device-initiated form
can submit transfers through either of two backends:

- **xio**, with `iris.iris(..., engines=("sdma",))`. Iris writes SDMA packets
  itself into queues that rocm-xio opens.
- **rccl_gin**, with `iris.iris(..., engines=("rdma",))` and
  `NCCL_GIN_TYPE=7`. RCCL's anvil SDMA GIN backend owns the queues, and
  kernels call the GIN device API through Iris's shim
  (`iris/csrc/rccl_gin/iris_gin_device.hip`).

This page lists what the GIN API needs to provide for these ops, and what
Iris does until it does. Both ops take
`copy_engine_backend="xio" | "rccl_gin"`. By default they use the backend the
context was set up for.

## What the ops need

| Op | xio submission | GIN submission |
|---|---|---|
| all-gather + GEMM | One `SUB_WINDOW_COPY` + `ATOMIC` per (batch, peer), from a submit kernel that enqueues and exits before the GEMM starts. The `ATOMIC` raises the batch's int32 flag in the Iris heap, which the GEMM prologue polls (tritonBLAS `PrologueConfig`). | Same structure: one `putTileSignal` per (batch, peer). |
| GEMM + all-gather | One `POLL_REGMEM` + N `SUB_WINDOW_COPY` per (launch wave, peer), and one doorbell. The engine waits on the GEMM epilogue's per-wave counter. The last wave adds an `ATOMIC` on the peer's completion flag. | The submit kernel waits for each wave's counter on the GPU, then issues `putTile` per transfer. The last transfer is a `putTileSignal`. It runs on a side stream, concurrently with the GEMM. |

These ops do not need an SDMA-side wait-then-put (`POLL_REGMEM`). Where the
submitter has to wait for the producer, it does so on the GPU.

## Requirements

### R1. `putTile` and `putTileSignal`

```c++
// 2D strided put: `height` rows of `widthBytes`, `srcPitch` bytes apart at the source,
// `dstPitch` bytes apart at the destination.
template <typename RemoteAction = ncclGin_None, typename LocalAction = ncclGin_None, typename Coop = ncclCoopThread>
void ncclGin::putTile(ncclTeam team, int peer,
                      ncclWindow_t dstWin, size_t dstOffset, size_t dstPitch,
                      ncclWindow_t srcWin, size_t srcOffset, size_t srcPitch,
                      size_t widthBytes, size_t height,
                      RemoteAction remoteAction = {}, LocalAction localAction = {}, Coop coop = {}) const;

// putTile, then `signal` on `peer`, queued behind the tile.
template <typename SignalAction, typename LocalAction = ncclGin_None, typename Coop = ncclCoopThread>
void ncclGin::putTileSignal(ncclTeam team, int peer,
                            ncclWindow_t dstWin, size_t dstOffset, size_t dstPitch,
                            ncclWindow_t srcWin, size_t srcOffset, size_t srcPitch,
                            size_t widthBytes, size_t height,
                            SignalAction signal, LocalAction localAction = {}, Coop coop = {}) const;
```

- **`putTile`.** On anvil SDMA it is one `COPY_LINEAR_SUB_WINDOW` packet. The
  backend splits it where a field would overflow (rectangle width and height,
  pitch, and the 128 MiB cap that `kGinPutSegBytes` already applies to linear
  copies). It also picks the packet's element size from the alignment of the
  addresses, pitches and width.
- **`putTileSignal`.** The same copy, followed by the signal as an SDMA
  `ATOMIC` packet in the same queue. The queue is in order, so the signal
  lands after the tile, and after every earlier put to that peer on that
  queue. This needs no `quiet`.
- **Signal type.** Iris calls `putTileSignal` with `ncclGin_WeakVASignalAdd`,
  a signal at a window offset; see R2.

The shim detects exactly these signatures (`HasPutTile`,
`HasPutTileSignal` in `iris_gin_device.hip`). If the final API differs, adjust
them there.

**Until RCCL has them, Iris lowers both to linear puts.** A tile becomes one
`put` per row, or a single put when both pitches equal the width. The signal
rides on the put of the last row. This is correct on anvil, because a peer's
puts share one in-order queue. It costs `height` packets and doorbells per
tile, though: one batch of the all-gather GEMM, for example 256 rows of
2 KiB, becomes 256 copies instead of one.

### R2. VA signals on anvil, with a 32-bit add

The consumers poll **int32 flags in the Iris heap**. tritonBLAS's
`PrologueConfig.wait_buffer` and `EpilogueConfig.counter_buffer` must be
int32. The prologue polls with plain loads against expected values that
accumulate across iterations. GIN's indexed signals cannot serve here: they
are uint64 counters in RCCL's own signal array.

The GIN API already defines VA signals (`ncclGin_WeakVASignalAdd`,
`NCCL_GIN_SIGNAL_TYPE_VA`), but the anvil backend ignores the descriptor type
and always uses `signal.indexedSignal.signalId`.

Request: support VA signals on anvil, with a **32-bit** add. Flags sit 4 bytes
apart, one per batch or per source. A 64-bit atomic on such a flag is
misaligned for every odd index, and it adds into the neighbouring flag. The
operand width could come from a signal action variant, or from a `bits`
field in the descriptor.

`test_rdma_put_tile_signal` uses adjacent int32 flags so that it catches this.

### R3. The signal as an SDMA packet on every SDMA generation

Today `put` with a signal uses the fused `COPY_LINEAR_WAIT_SIGNAL` packet only
on OSS7 (`SDMA_IS_OSS7`, MI355X), and only when
`NCCL_GIN_ANVIL_SDMA_FUSED_SIGNAL=1`. In every other case, MI300X included,
it runs `quiet` on the queue (the issuing thread spins until the engine
drains) and then a shader atomic.

`putTileSignal` should queue an `ATOMIC` packet behind the copy instead. xio
does this on MI300X today. Then a signal never stalls the issuing workgroup,
and the all-gather submitter queues every batch and exits.
`ncclGinAnvilSdmaGPUContext::ipcSignalPeer` already describes this mode
("0=SDMA ATOMIC packet (default)").

### R4. One doorbell for many puts

xio's `wait_then_put_tile_batch` reserves queue space once, writes N
`SUB_WINDOW_COPY` packets and rings the doorbell once. GIN rings the doorbell
on every `put`, which means one atomic reservation and one MMIO write each.
GEMM + all-gather puts a whole launch wave of tiles at a time.

Request either of these:

- An option flag that defers the doorbell, plus a `commit(team, peer)` that
  rings it once. For example, an `ncclGinOptFlags` bit.
- A batch form of `putTile` that takes arrays of offsets, widths and heights,
  matching the per-wave transfer lists Iris already builds.

### R5. Packaging and build switches

- ROCm 10.2's RCCL (2.32.3) brings up type 7 on the host. It does not ship the
  `librccl-gin` plugin, though, or the device header that
  `gin_anvil_sdma.h` includes (`sdma/anvil_device.hpp`). Please ship both with
  RCCL's headers and library.
- `NCCL_GIN_ANVIL_SDMA_ENABLE` defaults to 1 only when `ENABLE_ROCSHMEM_GIN`
  is defined. Anvil SDMA does not depend on rocSHMEM. Please give it its own
  default, or turn it on whenever the header is present. Iris's `build.sh`
  works around this with `ANVIL_SDMA=auto|on|off`
  (`IRIS_RCCL_GIN_ANVIL_SDMA`). `auto` defines the macro when it finds
  `sdma/anvil_device.hpp`.

### R6. Linkable into a Triton module

Iris links the shim's bitcode into each Triton kernel's module, which is
loaded on its own:

- **No device globals or `__constant__` state** in the anvil device code.
  Nothing would initialise them. `build.sh` warns if the bitcode has any.
- **No intrinsics that exist only in AMD's LLVM fork.** Triton uses upstream
  LLVM. The proxy backend's `__builtin_amdgcn_global_store_b128` was the
  previous case (see "Building the shim" in [RCCL GIN](rccl-gin.md)).

### R7. Nice to have

- **SDMA to self.** Iris copies the local shard with a device copy. A queue to
  the own rank would keep every transfer of the op on the copy engines.
- **Engine and channel choice per put.** The backend forces one channel per
  peer and picks it from the block and warp id. xio lets the caller pick the
  channel. Spreading peers or batches over the several SDMA engines per link
  is a bandwidth lever.

## Running it

```bash
NCCL_GIN_TYPE=7 NCCL_CUMEM_ENABLE=1 RCCL_HOME=/path/to/rccl-with-anvil-sdma \
  python tests/run_tests_distributed.py tests/ops/test_all_gather_matmul_copy_engine.py --num_ranks 2 -v
```

- `IRIS_TEST_COPY_ENGINE_BACKEND=rccl_gin` restricts the op tests to the GIN
  backend.
- `test_rdma_put_tile_signal` in `tests/unittests/test_rccl_gin_provider.py`
  checks the device primitive.
- Benchmarks: `--engines rdma` selects the GIN backend, `--engines sdma` the
  xio one. The `rccl_gin` counter tells the two apart.

The tests and benchmarks skip on the GIN backend when RCCL brings up a GIN
type other than `anvil_sdma`, or when some peer is outside RCCL's load/store
team.
