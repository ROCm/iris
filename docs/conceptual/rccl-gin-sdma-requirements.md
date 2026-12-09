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

This page lists what Iris needs from the GIN API, measured against the
`ncclGin::putTile` prototype (rocm-systems branch
`users/dsidler/gin-tile-api`). Both ops take
`copy_engine_backend="xio" | "rccl_gin"`. By default they use the backend the
context was set up for.

## What the ops do

| Op | xio submission | GIN submission |
|---|---|---|
| all-gather + GEMM | One `SUB_WINDOW_COPY` + `ATOMIC` per (batch, peer). A submit kernel enqueues them and exits before the GEMM starts. The `ATOMIC` raises the batch's int32 flag in the Iris heap, which the GEMM prologue polls (tritonBLAS `PrologueConfig`). | One `putTile` per (batch, peer), with a VA signal on the batch flag. Same structure. |
| GEMM + all-gather | One `POLL_REGMEM` + N `SUB_WINDOW_COPY` per (launch wave, peer), and one doorbell. The engine waits on the GEMM epilogue's per-wave counter. The last wave adds an `ATOMIC` on the peer's completion flag. | The submit kernel waits for each wave's counter on the GPU, then issues one `putTile` per transfer. The last one carries the VA signal. It runs on a side stream, concurrently with the GEMM. |

Neither op needs an SDMA-side wait-then-put (`POLL_REGMEM`), nor `getTile`.
Both are push-based, and where a submitter has to wait for the producer, it
waits on the GPU.

## How Iris calls `putTile`

The shim detects the prototype's signature (`HasPutTile`) and sends each 2-D
tile as:

```c++
const size_t extents[2]     = {height, widthBytes / elem};
const size_t dstStrides[2]  = {dstPitch / elem, 1};
const size_t srcStrides[2]  = {srcPitch / elem, 1};
gin.putTile(team, peer, dstWin, dstOff, dstStrides, srcWin, srcOff, srcStrides, extents, 2, elem,
            ncclGin_WeakVASignalInc{heapWin, flagOff},      // or ncclGin_None
            ncclGin_CounterInc{counter},                    // or ncclGin_None
            ncclCoopCta{});
```

- **Remote action:** a VA signal that increments an int32 flag in the Iris
  heap. It is always an increment (`SignalInc`), because that is the only op
  the anvil backend fuses into the copy's queue reservation.
  The consumers poll int32 flags: tritonBLAS's `PrologueConfig.wait_buffer`
  and `EpilogueConfig.counter_buffer` must be int32. GIN's indexed signals are
  uint64 counters in RCCL's own array, so the GEMM cannot poll them.
- **Local action:** a counter. Its increment means the source tile has been
  read. Iris waits on it with `waitCounter` before rewriting the source, so the
  device comm is created with `ginCounterCount` >= 1. The counter is why no
  separate "signal count" API is needed. One `putTile` carries both the remote
  flag and local completion.
- **Without `putTile`** (RCCL 2.30, 2.32), the shim sends one `put` per row,
  with both actions on the last row. That is correct on anvil, because a
  peer's puts share one in-order queue. It is slow: one packet and doorbell
  per row.

Checked so far:

- The shim compiles against the prototype with anvil enabled, and
  `HasPutTile<ncclGin>` holds there.
- The bitcode has no device globals.
- `test_rdma_put_tile_signal` covers the tile layout, the int32 flag and the
  counter. It has not run yet, because nothing here runs type 7.

## Requirements

### R1. Tile completion in the queue, not by draining it

For a tile sent over SDMA, the prototype's `ncclGinApi_PutTile` finishes with
`emitPutCompletion`. That calls `maybeFenceBeforeSignal`, then
`fenceBeforeSignal`, which runs `::sdma_anvil::quiet(*handle)`. Then it
issues the signal as a shader `ipcFlatAtomicAddSys64` and the counter as a
shader `atomicAdd`. The issuing workgroup therefore blocks until the peer's
queue drains, once per signalled or counted tile. That is true on MI355X as
well, because the fused `COPY_LINEAR_WAIT_SIGNAL` path is only taken for
contiguous puts without a counter.

For Iris that serialises the submitter:

- all-gather + GEMM: the submitter runs ahead of the GEMM on the same stream.
  With a quiet per (batch, peer), the GEMM does not start until every transfer
  has landed, so nothing overlaps.
- GEMM + all-gather: the submitter stalls once per wave.

ROCm/rocm-systems#17893 does this for linear `put` on gfx942/gfx950, behind
`NCCL_GIN_ANVIL_SDMA_FUSED_SIGNAL=1`. `useSdmaFusedSignal` no longer depends
on OSS7. A `SignalInc` and/or a local counter go out as `COPY_LINEAR` followed
by `ATOMIC` packets in the copy's reservation (`putSignal`, `putCounter`,
`putSignalCounter`). Iris needs it, plus the same for tiles. A non-contiguous
`putTile` still finishes through `emitPutCompletion` and `quiet`, and Iris's
tiles are non-contiguous. Only a dense tile becomes a `put` and benefits.

Request: when a tile's packets went to SDMA, emit its completion as SDMA
packets queued behind them, in the same in-order queue, with no `quiet`:

```
LINEAR_LARGE_SUB_WINDOW ...  →  ATOMIC (remote VA signal)  →  ATOMIC (local counter)
```

This is the #17893 sequence with `LINEAR_LARGE_SUB_WINDOW` packets in place
of `COPY_LINEAR`. It is implemented on rocm-systems branch
`users/dsidler/gin-tile-fused-completion` (the tile API with #17893 merged).
There, thread 0 posts `sdma_anvil::signalCounter` / `signal` on the tile's
queue after the boxes. RCCL's anvil template tests cover it. When the coop threads post the boxes in parallel,
`coop.sync()` already orders them before thread 0 posts the completion
packets. #17893 has the same conditions as `put`: the op must be `SignalInc`,
the device comm needs indexed-signal resources (Iris creates it with
`signal_count=1` for this reason), and the fused path is all-or-nothing.

### R2. A 32-bit VA signal add

`signalPeer` adds 64 bits (`ipcFlatAtomicAddSys64` on a `uint64_t*`), and so
does the engine `ATOMIC` of the fused path in #17893 (`remoteSig` is a
`uint64_t*`). Iris's
flags are adjacent int32s, one per batch or per source. A 64-bit add is
misaligned on every odd flag, and it adds into the neighbouring flag.

Request: a 32-bit operand for VA signals, as a signal action variant or a
width field in the descriptor. With R1 that becomes the width of the `ATOMIC`
packet. `test_rdma_put_tile_signal` uses adjacent int32 flags so that it
catches this.

### R3. One doorbell for many tiles

The submitter for GEMM + all-gather puts a whole launch wave of tiles to a
peer at once. Each `putTile` reserves queue space and rings the doorbell by
itself. xio's `wait_then_put_tile_batch` reserves once, writes N packets and
rings once.

Request either of these:

- An option flag that defers the doorbell, plus a `commit(team, peer)` that
  rings it once. For example, an `ncclGinOptFlags` bit.
- A batch form of `putTile` that takes arrays of offsets and extents, matching
  the per-wave transfer lists Iris already builds.

### R4. Packaging

- **The enable switch.** The prototype's `rccl_gin_config.h` exports
  `NCCL_GIN_ANVIL_SDMA_AVAILABLE`, so consumers enable the backend from the
  install. Iris's `build.sh` follows that file when it is present
  (`ANVIL_SDMA=auto`). For older RCCLs it falls back to looking for
  `sdma/anvil_device.hpp`.
- **The device header.** The anvil device header lives in rocSHMEM
  (`projects/rocshmem/src/sdma/anvil_device.hpp`). It has to be installed with
  RCCL's headers whenever the backend is available. ROCm 10.2 ships neither
  the header nor the `librccl-gin` plugin.

### R5. Linkable into a Triton module

Iris links the shim's bitcode into each Triton kernel's module, which is
loaded on its own:

- **No device globals or `__constant__` state** in the anvil device code.
  Nothing would initialise them. The prototype meets this today, and
  `build.sh` warns if that changes.
- **No intrinsics that exist only in AMD's LLVM fork.** Triton uses upstream
  LLVM.

### R6. Nice to have

- **SDMA to self.** Iris copies the local shard with a device copy.
- **Engine and channel choice per put.** The backend forces one channel per
  peer. Spreading peers or batches over the several SDMA engines per link is
  a bandwidth lever.

## Running it

```bash
NCCL_GIN_TYPE=7 NCCL_CUMEM_ENABLE=1 NCCL_GIN_ANVIL_SDMA_FUSED_SIGNAL=1 RCCL_HOME=/path/to/rccl-with-anvil-sdma \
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
