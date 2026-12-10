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


// Whether this RCCL's ncclGin has putTile (an N-D strided put; RCCL's anvil SDMA
// backend issues each 2-D/3-D box as one SUB_WINDOW packet). Detected on its
// signature rather than keyed on a version, like the timed flush.
template <typename G, typename = void>
struct HasPutTile : std::false_type {};
template <typename G>
struct HasPutTile<G, std::void_t<decltype(std::declval<G const&>().putTile(
                         std::declval<ncclTeam>(), int{}, ncclWindow_t{}, size_t{}, std::declval<size_t const*>(),
                         ncclWindow_t{}, size_t{}, std::declval<size_t const*>(), std::declval<size_t const*>(), int{},
                         size_t{}, ncclGin_None{}, ncclGin_None{}, ncclCoopCta{}))>> : std::true_type {};

// A 2-D tile: `height` rows of `width` bytes, rows `src_pitch` / `dst_pitch`
// bytes apart; `elem` divides all three. `remote` (a signal) is delivered once
// the whole tile has landed on `peer`, `local` (a counter) once the whole
// source tile has been read.
template <typename G, typename Remote, typename Local>
__device__ void put_tile_impl(G const& gin, ncclTeam team, int peer, ncclWindow_t dst_win, size_t dst_off,
                              size_t dst_pitch, ncclWindow_t src_win, size_t src_off, size_t src_pitch, size_t width,
                              size_t height, size_t elem, Remote remote, Local local) {
  if constexpr (HasPutTile<G>::value) {
    const size_t extents[2] = {height, width / elem};
    const size_t dst_strides[2] = {dst_pitch / elem, 1};
    const size_t src_strides[2] = {src_pitch / elem, 1};
    gin.putTile(team, peer, dst_win, dst_off, dst_strides, src_win, src_off, src_strides, extents, 2, elem, remote,
                local, ncclCoopCta{});
  } else if ((width == src_pitch && width == dst_pitch) || height <= 1) {
    // Dense on both sides: one contiguous range.
    gin.put(team, peer, dst_win, dst_off, src_win, src_off, width * height, remote, local, ncclCoopCta{});
  } else {
    // No putTile in this RCCL: one put per row, the actions on the last. On
    // anvil SDMA a peer's puts share one in-order queue, so they follow every row.
    for (size_t r = 0; r + 1 < height; ++r) {
      gin.put(team, peer, dst_win, dst_off + r * dst_pitch, src_win, src_off + r * src_pitch, width, ncclGin_None{},
              ncclGin_None{}, ncclCoopCta{});
    }
    const size_t last = height - 1;
    gin.put(team, peer, dst_win, dst_off + last * dst_pitch, src_win, src_off + last * src_pitch, width, remote, local,
            ncclCoopCta{});
  }
}

// put_tile_impl with the local counter `counter`, or none if it is negative.
// `counter` must be the same on every thread (it is a kernel-uniform argument).
template <typename G, typename Remote>
__device__ void put_tile_counted(G const& gin, ncclTeam team, int peer, ncclWindow_t dst_win, size_t dst_off,
                                 size_t dst_pitch, ncclWindow_t src_win, size_t src_off, size_t src_pitch, size_t width,
                                 size_t height, size_t elem, Remote remote, int32_t counter) {
  if (counter < 0) {
    put_tile_impl(gin, team, peer, dst_win, dst_off, dst_pitch, src_win, src_off, src_pitch, width, height, elem,
                  remote, ncclGin_None{});
  } else {
    put_tile_impl(gin, team, peer, dst_win, dst_off, dst_pitch, src_win, src_off, src_pitch, width, height, elem,
                  remote, ncclGin_CounterInc{static_cast<ncclGinCounter_t>(counter)});
  }
}

// Whether this RCCL's ncclGin has putTileLanes: a wave-level batch in which every lane of an ncclCoopLanes puts
// its own tile, submitted at once (anvil SDMA: one queue reservation and one doorbell for all lanes).
template <typename G, typename = void>
struct HasPutTileLanes : std::false_type {};
template <typename G>
struct HasPutTileLanes<G, std::void_t<decltype(std::declval<G const&>().putTileLanes(
                              std::declval<ncclCoopLanes>(), std::declval<ncclTeam>(), int{}, ncclWindow_t{}, size_t{},
                              std::declval<size_t const*>(), ncclWindow_t{}, size_t{}, std::declval<size_t const*>(),
                              std::declval<size_t const*>(), int{}, size_t{}, ncclGin_None{}, ncclGin_None{}))>>
    : std::true_type {};

// One lane's tile of a putTileLanes batch, with the batch's remote and local actions.
template <typename G, typename Remote, typename Local>
__device__ void put_tile_lane(G const& gin, ncclCoopLanes lanes, ncclTeam team, int peer, ncclWindow_t dst_win,
                              size_t dst_off, size_t dst_pitch, ncclWindow_t src_win, size_t src_off,
                              size_t src_pitch, size_t width, size_t height, size_t elem, Remote remote,
                              Local local) {
  const size_t extents[2] = {height, width / elem};
  const size_t dst_strides[2] = {dst_pitch / elem, 1};
  const size_t src_strides[2] = {src_pitch / elem, 1};
  gin.putTileLanes(lanes, team, peer, dst_win, dst_off, dst_strides, src_win, src_off, src_strides, extents, 2, elem,
                   remote, local);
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

// 2-D strided write: `height` rows of `width` bytes, `src_pitch` bytes apart at
// (src_win, src_off) here and `dst_pitch` bytes apart at (dst_win, dst_off) on
// world rank `peer`, in elements of `elem` bytes (which divides width and both
// pitches). No signal. If `counter` >= 0, local counter `counter` is
// incremented once the source tile has been read.
__device__ int32_t iris_gin_put_tile(int64_t comm, int32_t context, int32_t peer, int64_t dst_win, int64_t dst_off,
                                     int64_t dst_pitch, int64_t src_win, int64_t src_off, int64_t src_pitch,
                                     int64_t width, int64_t height, int64_t elem, int32_t counter) {
  ncclDevComm const& dc = as_comm(comm);
  ncclGin gin{dc, context};
  put_tile_counted(gin, ncclTeamWorld(dc), peer, as_win(dst_win), static_cast<size_t>(dst_off),
                   static_cast<size_t>(dst_pitch), as_win(src_win), static_cast<size_t>(src_off),
                   static_cast<size_t>(src_pitch), static_cast<size_t>(width), static_cast<size_t>(height),
                   static_cast<size_t>(elem), ncclGin_None{}, counter);
  publish_descriptor();
  return 0;
}

// iris_gin_put_tile, then add 1 at (sig_win, sig_off) on `peer` -- a VA
// signal: a flag in a registered window, such as the Iris heap -- once the
// tile has landed there. Always an increment (ncclGin_WeakVASignalInc): it is
// the signal op RCCL's anvil SDMA backend can fuse into the copy's queue
// reservation (NCCL_GIN_ANVIL_SDMA_FUSED_SIGNAL=1) instead of draining the queue.
__device__ int32_t iris_gin_put_tile_signal(int64_t comm, int32_t context, int32_t peer, int64_t dst_win,
                                            int64_t dst_off, int64_t dst_pitch, int64_t src_win, int64_t src_off,
                                            int64_t src_pitch, int64_t width, int64_t height, int64_t elem,
                                            int64_t sig_win, int64_t sig_off, int32_t counter) {
  ncclDevComm const& dc = as_comm(comm);
  ncclGin gin{dc, context};
  put_tile_counted(gin, ncclTeamWorld(dc), peer, as_win(dst_win), static_cast<size_t>(dst_off),
                   static_cast<size_t>(dst_pitch), as_win(src_win), static_cast<size_t>(src_off),
                   static_cast<size_t>(src_pitch), static_cast<size_t>(width), static_cast<size_t>(height),
                   static_cast<size_t>(elem),
                   ncclGin_WeakVASignalInc{as_win(sig_win), static_cast<size_t>(sig_off)}, counter);
  publish_descriptor();
  return 0;
}

// Rectangles start .. start+count-1 of a transfer plan, from (src_win, src_off) here to (dst_win, dst_off) on
// world rank `peer`: rectangle i has rows[i] x cols[i] origin (byte offset rows[i]*src_pitch + cols[i]*stride_n,
// the same on both sides), widths[i] bytes per row and heights[i] rows; rows are src_pitch / dst_pitch bytes
// apart and `elem` divides every width and both pitches. If has_signal, add 1 at (sig_win, sig_off) on `peer`
// once every rectangle has landed; if counter >= 0, increment local counter `counter` once every rectangle's
// source has been read. The int32 metadata arrays are passed as addresses. Program-wide, like every function
// here: call it with the same arguments from every thread of the program.
//
// With ncclGin::putTileLanes the first wave posts the rectangles, lane i taking rectangle start+i, 64 at a
// time: one batch, and on anvil SDMA one queue reservation and one doorbell, per 64 rectangles, the actions on
// the last batch. Without it, one putTile per rectangle.
__device__ int32_t iris_gin_put_rects(int64_t comm, int32_t context, int32_t peer, int64_t dst_win, int64_t dst_off,
                                      int64_t src_win, int64_t src_off, int64_t rows, int64_t cols, int64_t widths,
                                      int64_t heights, int64_t start, int64_t count, int64_t stride_n,
                                      int64_t src_pitch, int64_t dst_pitch, int64_t elem, int32_t has_signal,
                                      int64_t sig_win, int64_t sig_off, int32_t counter) {
  ncclDevComm const& dc = as_comm(comm);
  ncclGin gin{dc, context};
  const ncclTeam team = ncclTeamWorld(dc);
  const int32_t* row_p = reinterpret_cast<const int32_t*>(rows) + start;
  const int32_t* col_p = reinterpret_cast<const int32_t*>(cols) + start;
  const int32_t* width_p = reinterpret_cast<const int32_t*>(widths) + start;
  const int32_t* height_p = reinterpret_cast<const int32_t*>(heights) + start;
  const ncclGin_WeakVASignalInc signal{as_win(sig_win), static_cast<size_t>(sig_off)};

  if constexpr (HasPutTileLanes<ncclGin>::value) {
    if (threadIdx.x >= warpSize) return 0;  // the first wave posts the whole plan
    const int lane = static_cast<int>(threadIdx.x);
    for (int64_t chunk = 0; chunk < count; chunk += warpSize) {
      const int64_t i = chunk + lane;
      const bool active = i < count;
      const ncclCoopLanes lanes(static_cast<ncclCoopMask_t>(__ballot(active)));
      if (active) {
        const bool last = chunk + warpSize >= count;
        const size_t off = static_cast<size_t>(row_p[i]) * src_pitch + static_cast<size_t>(col_p[i]) * stride_n;
        const size_t d = static_cast<size_t>(dst_off) + off, s = static_cast<size_t>(src_off) + off;
        const size_t w = static_cast<size_t>(width_p[i]), h = static_cast<size_t>(height_p[i]);
        const bool sig = last && has_signal, cnt = last && counter >= 0;
        const ncclGin_CounterInc ctr{static_cast<ncclGinCounter_t>(counter < 0 ? 0 : counter)};
        if (sig && cnt) {
          put_tile_lane(gin, lanes, team, peer, as_win(dst_win), d, dst_pitch, as_win(src_win), s, src_pitch, w, h,
                        elem, signal, ctr);
        } else if (sig) {
          put_tile_lane(gin, lanes, team, peer, as_win(dst_win), d, dst_pitch, as_win(src_win), s, src_pitch, w, h,
                        elem, signal, ncclGin_None{});
        } else if (cnt) {
          put_tile_lane(gin, lanes, team, peer, as_win(dst_win), d, dst_pitch, as_win(src_win), s, src_pitch, w, h,
                        elem, ncclGin_None{}, ctr);
        } else {
          put_tile_lane(gin, lanes, team, peer, as_win(dst_win), d, dst_pitch, as_win(src_win), s, src_pitch, w, h,
                        elem, ncclGin_None{}, ncclGin_None{});
        }
      }
    }
  } else {
    for (int64_t i = 0; i < count; ++i) {
      const bool last = i + 1 == count;
      const size_t off = static_cast<size_t>(row_p[i]) * src_pitch + static_cast<size_t>(col_p[i]) * stride_n;
      const size_t d = static_cast<size_t>(dst_off) + off, s = static_cast<size_t>(src_off) + off;
      const size_t w = static_cast<size_t>(width_p[i]), h = static_cast<size_t>(height_p[i]);
      if (last && has_signal) {
        put_tile_counted(gin, team, peer, as_win(dst_win), d, dst_pitch, as_win(src_win), s, src_pitch, w, h, elem,
                         signal, last ? counter : -1);
      } else {
        put_tile_counted(gin, team, peer, as_win(dst_win), d, dst_pitch, as_win(src_win), s, src_pitch, w, h, elem,
                         ncclGin_None{}, last ? counter : -1);
      }
    }
  }
  publish_descriptor();
  return 0;
}

__device__ int64_t iris_gin_read_counter(int64_t comm, int32_t context, int32_t counter) {
  ncclGin gin{as_comm(comm), context};
  return static_cast<int64_t>(gin.readCounter(static_cast<ncclGinCounter_t>(counter)));
}

// Block the program until local counter `counter` reaches at least `least`:
// every put that incremented it has read its source, which may be rewritten.
__device__ int32_t iris_gin_wait_counter(int64_t comm, int32_t context, int32_t counter, int64_t least) {
  ncclGin gin{as_comm(comm), context};
  gin.waitCounter(ncclCoopCta{}, static_cast<ncclGinCounter_t>(counter), static_cast<uint64_t>(least));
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
