// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

/*
 * extern "C" __device__ entry points over RCCL's GIN device API, for Triton.
 *
 * RCCL already ships an IR binding layer (librccl_device.bc, -DEMIT_LLVM_IR=ON)
 * meant for JIT consumers, but its thunks take ncclTeam and ncclCoopAny by value
 * and ncclGin_C by pointer-to-struct. Triton's extern_elementwise types every
 * argument as a scalar or a pointer, so it cannot call those. This file is the
 * scalar-ABI equivalent: it includes the same device headers and instantiates
 * the templates itself, so the result is the same device code with a signature
 * Triton can express.
 *
 * Calling convention, which every function here relies on:
 *
 *   - Every thread of the Triton program makes the call. A scalar
 *     extern_elementwise call is emitted once per thread, not once per program,
 *     so the functions use ncclCoopCta and let RCCL pick the issuing thread.
 *     ncclCoopCta synchronises the whole workgroup, so the call must sit in
 *     program-uniform control flow (branching on tl.program_id is fine,
 *     branching on a per-lane value is not).
 *   - Pointers and RCCL handles travel as int64. ncclWindow_t is a device
 *     pointer, and the ncclDevComm is copied into device memory by the host
 *     helper and passed by address.
 *   - Functions that are void in RCCL return int32 0, because Triton cannot
 *     type a void extern result.
 *
 * No device globals: the IB-proxy GIN backend (NCCL_GIN_TYPE=2) keeps all of
 * its state behind pointers in ncclDevComm, so linking this into a Triton module
 * needs no module-level initialisation. The rocSHMEM GDA backend
 * (NCCL_GIN_TYPE=6) works through the same functions once RCCL is built with
 * -DENABLE_ROCSHMEM_GIN=ON and includes ROCm/rocm-systems#14034, which removed
 * the __constant__ state a separately loaded Triton module would not have.
 *
 * Must be compiled against the headers of the librccl it runs with:
 * sizeof(ncclDevComm) and its field offsets come from them.
 */
#include <cstdint>
#include <type_traits>
#include <utility>

#include "nccl.h"
#include "nccl_device.h"

namespace {

// RCCL 2.31 split signal actions into Weak* and Strong*; 2.30 has only the
// unqualified ones, which are weak there. Kernels here only need weak.
#if NCCL_VERSION_CODE >= 23100
using SignalAdd = ncclGin_WeakSignalAdd;
#else
using SignalAdd = ncclGin_SignalAdd;
#endif

__device__ inline ncclDevComm const& as_comm(int64_t p) { return *reinterpret_cast<ncclDevComm const*>(p); }

__device__ inline ncclWindow_t as_win(int64_t w) { return reinterpret_cast<ncclWindow_t>(w); }

// Whether this RCCL has gin.flush(coop, order, descriptor, cycles), the timed
// overload (present in 2.32, absent in 2.30.x). Detected rather than keyed on a
// version number, since the exact release that added it is not pinned down.
template <typename G, typename = void>
struct HasTimedFlush : std::false_type {};
template <typename G>
struct HasTimedFlush<G, std::void_t<decltype(std::declval<G const&>().flush(
                            ncclCoopCta{}, cuda::memory_order_acquire, ncclGin_None{}, uint64_t{}))>>
    : std::true_type {};

// A template, so that the branch a RCCL lacks is discarded rather than checked.
template <typename G>
__device__ int32_t flush_bounded(G const& gin, uint64_t cycles) {
  if constexpr (HasTimedFlush<G>::value) {
    int r = static_cast<int>(gin.flush(ncclCoopCta{}, cuda::memory_order_acquire, ncclGin_None{}, cycles));
    return __syncthreads_or(r != ncclSuccess) ? 1 : 0;
  } else {
    (void)cycles;
    gin.flush(ncclCoopCta{});
    return 0;
  }
}

// Make a put's queue descriptor visible to RCCL's CPU proxy now, not at kernel
// end. RCCL normally writes the descriptor with system-scope 128-bit stores,
// which need nothing more. build.sh selects RCCL's fallback by default instead
// (DWORDX4_INTRINSICS_FORCE_OFF), because older RCCLs write those stores with
// an intrinsic only AMD's LLVM fork has, which Triton's upstream LLVM cannot
// lower. RCCL with ROCm/rocm-systems#15594 uses the upstream intrinsic, and with
// Triton >= 3.8 the fallback (and this fence) can be dropped: build.sh
// STORE_B128=native. The fallback's non-temporal stores can stay in this XCD's
// L2 until the kernel exits. Until then the proxy cannot see the put, so anything
// in the same kernel that waits on it -- flush, or a reply the put triggers --
// never returns. Measured: flush after a put timed out every time without this
// fence and completed every time with it.
//
// It is the same hazard, and the same remedy, as the producer side of
// Iris's triggered plans (docs/conceptual/triggered-plans.md, "Memory
// ordering"): an agent outside the shader reads memory behind L2, so the
// writer releases at system scope, which writes back L2 first. Every thread
// fences, including the one that wrote the descriptor, so no barrier is needed.
#ifdef DWORDX4_INTRINSICS_FORCE_OFF
__device__ inline void publish_descriptor() { __threadfence_system(); }
#else
__device__ inline void publish_descriptor() {}
#endif


// Whether this RCCL's ncclGin has putTile: a 2D strided put the backend issues
// as one copy (anvil SDMA: one SUB_WINDOW_COPY packet). Proposed in
// docs/conceptual/rccl-gin-sdma-requirements.md, so the signature below is the
// proposed one; detected rather than keyed on a version, like the timed flush.
template <typename G, typename = void>
struct HasPutTile : std::false_type {};
template <typename G>
struct HasPutTile<G, std::void_t<decltype(std::declval<G const&>().putTile(
                         std::declval<ncclTeam>(), int{}, ncclWindow_t{}, size_t{}, size_t{}, ncclWindow_t{}, size_t{},
                         size_t{}, size_t{}, size_t{}, ncclGin_None{}, ncclGin_None{}, ncclCoopCta{}))>>
    : std::true_type {};

// Whether this RCCL's ncclGin has putTileSignal: putTile plus a signal the backend
// queues behind the copy (anvil SDMA: in the same in-order queue, so the signal
// lands after the tile). Same proposed signature as putTile, with the signal
// action in place of the remote action.
template <typename G, typename = void>
struct HasPutTileSignal : std::false_type {};
template <typename G>
struct HasPutTileSignal<G, std::void_t<decltype(std::declval<G const&>().putTileSignal(
                               std::declval<ncclTeam>(), int{}, ncclWindow_t{}, size_t{}, size_t{}, ncclWindow_t{},
                               size_t{}, size_t{}, size_t{}, size_t{}, ncclGin_WeakVASignalAdd{}, ncclGin_None{},
                               ncclCoopCta{}))>> : std::true_type {};

template <typename G>
__device__ void put_tile_impl(G const& gin, ncclTeam team, int peer, ncclWindow_t dst_win, size_t dst_off,
                              size_t dst_pitch, ncclWindow_t src_win, size_t src_off, size_t src_pitch, size_t width,
                              size_t height) {
  if (width == src_pitch && width == dst_pitch) {
    // Both sides dense: the tile is one contiguous range.
    gin.put(team, peer, dst_win, dst_off, src_win, src_off, width * height, ncclGin_None{}, ncclGin_None{},
            ncclCoopCta{});
  } else if constexpr (HasPutTile<G>::value) {
    gin.putTile(team, peer, dst_win, dst_off, dst_pitch, src_win, src_off, src_pitch, width, height, ncclGin_None{},
                ncclGin_None{}, ncclCoopCta{});
  } else {
    // No 2D put in this RCCL: one linear put per row. Correct, but one copy
    // (on anvil SDMA, one packet and doorbell) per row.
    for (size_t r = 0; r < height; ++r) {
      gin.put(team, peer, dst_win, dst_off + r * dst_pitch, src_win, src_off + r * src_pitch, width, ncclGin_None{},
              ncclGin_None{}, ncclCoopCta{});
    }
  }
}

// putTile + a VA signal: add `signal.value` at (signal.signalWindow,
// signal.signalOffset) on `peer` once the tile has landed.
template <typename G>
__device__ void put_tile_signal_impl(G const& gin, ncclTeam team, int peer, ncclWindow_t dst_win, size_t dst_off,
                                     size_t dst_pitch, ncclWindow_t src_win, size_t src_off, size_t src_pitch,
                                     size_t width, size_t height, ncclGin_WeakVASignalAdd signal) {
  if constexpr (HasPutTileSignal<G>::value) {
    gin.putTileSignal(team, peer, dst_win, dst_off, dst_pitch, src_win, src_off, src_pitch, width, height, signal,
                      ncclGin_None{}, ncclCoopCta{});
  } else if (width == src_pitch && width == dst_pitch) {
    gin.put(team, peer, dst_win, dst_off, src_win, src_off, width * height, signal, ncclGin_None{}, ncclCoopCta{});
  } else {
    // No putTileSignal in this RCCL: the tile without its last row, then the last
    // row carrying the signal. On anvil SDMA one in-order queue per peer carries
    // both, so the signal still follows every row.
    if (height > 1) put_tile_impl(gin, team, peer, dst_win, dst_off, dst_pitch, src_win, src_off, src_pitch, width,
                                  height - 1);
    size_t last = height == 0 ? 0 : height - 1;
    gin.put(team, peer, dst_win, dst_off + last * dst_pitch, src_win, src_off + last * src_pitch,
            height == 0 ? 0 : width, signal, ncclGin_None{}, ncclCoopCta{});
  }
}

}  // namespace

extern "C" {

__device__ int32_t iris_gin_rank(int64_t comm) { return as_comm(comm).rank; }

__device__ int32_t iris_gin_nranks(int64_t comm) { return as_comm(comm).nRanks; }

__device__ int32_t iris_gin_lsa_rank(int64_t comm) { return as_comm(comm).lsaRank; }

__device__ int32_t iris_gin_lsa_size(int64_t comm) { return as_comm(comm).lsaSize; }

// Address of `offset` within window `win` as mapped on LSA (same-node) peer
// `lsa_peer`. Used once at setup to build the Iris peer_bases table.
__device__ int64_t iris_gin_lsa_ptr(int64_t win, int64_t offset, int32_t lsa_peer) {
  return reinterpret_cast<int64_t>(ncclGetLsaPointer(as_win(win), static_cast<size_t>(offset), lsa_peer));
}

__device__ int64_t iris_gin_local_ptr(int64_t win, int64_t offset) {
  return reinterpret_cast<int64_t>(ncclGetLocalPointer(as_win(win), static_cast<size_t>(offset)));
}

// One-sided write of `bytes` from (src_win, src_off) on this rank to
// (dst_win, dst_off) on world rank `peer`, with no completion signal.
__device__ int32_t iris_gin_put(int64_t comm, int32_t context, int32_t peer, int64_t dst_win, int64_t dst_off,
                                int64_t src_win, int64_t src_off, int64_t bytes) {
  ncclDevComm const& dc = as_comm(comm);
  ncclGin gin{dc, context};
  gin.put(ncclTeamWorld(dc), peer, as_win(dst_win), static_cast<size_t>(dst_off), as_win(src_win),
          static_cast<size_t>(src_off), static_cast<size_t>(bytes), ncclGin_None{}, ncclGin_None{}, ncclCoopCta{});
  publish_descriptor();
  return 0;
}

// Write the 8-byte `value` to (dst_win, dst_off) on world rank `peer`, with no
// signal: an inline put, which RCCL's proxy posts as a plain RDMA write. A
// flag written this way after a put on the same context lands after that
// put's data, as long as the window is registered without relaxed ordering
// (NCCL_IB_PCI_RELAXED_ORDERING=0). For platforms where the RDMA atomic that
// carries a GIN signal cannot target GPU memory.
__device__ int32_t iris_gin_put_value(int64_t comm, int32_t context, int32_t peer, int64_t dst_win, int64_t dst_off,
                                      int64_t value) {
  ncclDevComm const& dc = as_comm(comm);
  ncclGin gin{dc, context};
  gin.putValue(ncclTeamWorld(dc), peer, as_win(dst_win), static_cast<size_t>(dst_off), static_cast<uint64_t>(value),
               ncclGin_None{}, ncclCoopCta{});
  publish_descriptor();
  return 0;
}

// As iris_gin_put, then add `value` to signal `signal` on `peer`. The weak
// signal guarantees the peer observes this put's data once it observes the
// increment -- and nothing about any other put, which is why callers send
// each payload as a single put.
__device__ int32_t iris_gin_put_signal(int64_t comm, int32_t context, int32_t peer, int64_t dst_win, int64_t dst_off,
                                       int64_t src_win, int64_t src_off, int64_t bytes, int32_t signal,
                                       int64_t value) {
  ncclDevComm const& dc = as_comm(comm);
  ncclGin gin{dc, context};
  gin.put(ncclTeamWorld(dc), peer, as_win(dst_win), static_cast<size_t>(dst_off), as_win(src_win),
          static_cast<size_t>(src_off), static_cast<size_t>(bytes),
          SignalAdd{static_cast<ncclGinSignal_t>(signal), static_cast<uint64_t>(value)}, ncclGin_None{},
          ncclCoopCta{});
  publish_descriptor();
  return 0;
}

// 2D strided write: `height` rows of `width` bytes, `src_pitch` bytes apart at
// (src_win, src_off) here and `dst_pitch` bytes apart at (dst_win, dst_off) on
// world rank `peer`. No signal.
__device__ int32_t iris_gin_put_tile(int64_t comm, int32_t context, int32_t peer, int64_t dst_win, int64_t dst_off,
                                     int64_t dst_pitch, int64_t src_win, int64_t src_off, int64_t src_pitch,
                                     int64_t width, int64_t height) {
  ncclDevComm const& dc = as_comm(comm);
  ncclGin gin{dc, context};
  put_tile_impl(gin, ncclTeamWorld(dc), peer, as_win(dst_win), static_cast<size_t>(dst_off),
                static_cast<size_t>(dst_pitch), as_win(src_win), static_cast<size_t>(src_off),
                static_cast<size_t>(src_pitch), static_cast<size_t>(width), static_cast<size_t>(height));
  publish_descriptor();
  return 0;
}

// iris_gin_put_tile, then add `value` at (sig_win, sig_off) on `peer` (a VA
// signal: a flag in a registered window, such as the Iris heap) after the tile
// has landed.
__device__ int32_t iris_gin_put_tile_signal(int64_t comm, int32_t context, int32_t peer, int64_t dst_win,
                                            int64_t dst_off, int64_t dst_pitch, int64_t src_win, int64_t src_off,
                                            int64_t src_pitch, int64_t width, int64_t height, int64_t sig_win,
                                            int64_t sig_off, int64_t value) {
  ncclDevComm const& dc = as_comm(comm);
  ncclGin gin{dc, context};
  put_tile_signal_impl(gin, ncclTeamWorld(dc), peer, as_win(dst_win), static_cast<size_t>(dst_off),
                       static_cast<size_t>(dst_pitch), as_win(src_win), static_cast<size_t>(src_off),
                       static_cast<size_t>(src_pitch), static_cast<size_t>(width), static_cast<size_t>(height),
                       ncclGin_WeakVASignalAdd{as_win(sig_win), static_cast<size_t>(sig_off),
                                               static_cast<uint64_t>(value)});
  publish_descriptor();
  return 0;
}

// Wait until every put issued on `context` has been consumed by RCCL's proxy,
// i.e. its source buffer may be reused. Says nothing about remote visibility;
// that is what signals are for. Relies on publish_descriptor() in the puts.
__device__ int32_t iris_gin_flush(int64_t comm, int32_t context) {
  ncclGin gin{as_comm(comm), context};
  gin.flush(ncclCoopCta{});
  return 0;
}

// flush, giving up after `cycles` clock cycles: returns 0 once every put has
// been consumed, 1 on timeout. RCCL reports per thread; reduce so that one
// thread timing out is never hidden by another that did not. RCCL releases
// without the timed overload (2.30.x) wait without bound instead.
__device__ int32_t iris_gin_flush_timeout(int64_t comm, int32_t context, int64_t cycles) {
  ncclGin gin{as_comm(comm), context};
  return flush_bounded(gin, static_cast<uint64_t>(cycles));
}

__device__ int64_t iris_gin_read_signal(int64_t comm, int32_t context, int32_t signal) {
  ncclGin gin{as_comm(comm), context};
  return static_cast<int64_t>(gin.readSignal(static_cast<ncclGinSignal_t>(signal)));
}

// Block the program until signal `signal` on this rank reaches at least `least`,
// with acquire ordering: data carried by the puts that raised it is visible to
// every thread of the program afterwards.
__device__ int32_t iris_gin_wait_signal(int64_t comm, int32_t context, int32_t signal, int64_t least) {
  ncclGin gin{as_comm(comm), context};
  gin.waitSignal(ncclCoopCta{}, static_cast<ncclGinSignal_t>(signal), static_cast<uint64_t>(least));
  return 0;
}

}  // extern "C"
