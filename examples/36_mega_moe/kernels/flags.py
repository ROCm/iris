# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""
Cross-rank flags for the A1 pipeline: CTA fences, bounded spins with diagnostics, notify/wait kernels.

Rules (probes/RESULTS.md, "P2 finding"):

* A flag that publishes data written by the same kernel goes after :func:`cta_release_fence`: every
  wave runs ``buffer_wbl2 sc0 sc1; s_waitcnt vmcnt(0)``, the CTA syncs, then one lane does the
  release atomic. Triton's own release on a scalar atomic is not enough on gfx950.
* After a one-lane acquire, :func:`cta_acquire_fence` before the CTA reads the payload.
* :func:`cta_release_fence_1w` / :func:`cta_acquire_fence_1w`: same guarantees with the cache operation in one
  wave (validated with the P2 detector); use them where fences are frequent (fused stage1).
* Every spin is bounded (``s_memrealtime``); on timeout it records a diagnostic and gives up, and the
  host raises from :meth:`SyncState.check`. A deadlock never hangs the node.

Epochs: ``epoch[0]`` (local int32) is bumped once per layer call by the first kernel
(``prepare._count_exchange_kernel``); every later kernel reads it. Flags are compared by equality with
``epoch * MULT`` (``MULT`` = writers per flag for counters), so CUDA-graph replays need no memset.
"""

import torch
import triton
import triton.language as tl

import iris
from iris.device.utils import read_realtime

# Diagnostic word layout (int64): [timeouts, site, flag index, last value, expected, epoch].
DIAG_WORDS = 6
SITES = {1: "count_exchange", 2: "dispatch_done", 3: "scatter_done", 4: "stage1_tile_ready"}


@triton.jit
def _all_lanes_asm(ASM: tl.constexpr):
    """Run ``ASM`` in every lane of every wave (a scalar inline asm is not predicated to one thread)."""
    tl.inline_asm_elementwise(ASM + "\n\tv_mov_b32 $0, 0", "=v", [], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def cta_release_fence():
    """Write back L2 and wait in every wave, then sync the CTA: prior stores are visible at system scope."""
    _all_lanes_asm("buffer_wbl2 sc0 sc1\n\ts_waitcnt vmcnt(0)")
    tl.debug_barrier()


@triton.jit
def cta_acquire_fence():
    """Sync the CTA, then invalidate caches in every wave before reading data published by a peer."""
    tl.debug_barrier()
    _all_lanes_asm("buffer_inv sc0 sc1")


@triton.jit
def _one_wave_asm(ASM: tl.constexpr, NUM_THREADS: tl.constexpr):
    """Run ``ASM`` once, in the wave that holds thread 0 (every wave branches over it with a scalar compare)."""
    tid = tl.arange(0, NUM_THREADS)
    tl.inline_asm_elementwise(
        "v_readfirstlane_b32 s0, $1\n\ts_cmp_lg_u32 s0, 0\n\ts_cbranch_scc1 1f\n\t" + ASM + "\n1:\n\tv_mov_b32 $0, 0",
        "=v,v,~{s0},~{scc}",
        [tid],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def cta_release_fence_1w(NUM_THREADS: tl.constexpr):
    """Same guarantee as :func:`cta_release_fence` with one L2 write-back instead of one per wave.

    Every wave waits for its own stores (they are in L2), the CTA syncs, then one wave writes L2 back and waits,
    and the CTA syncs again before the release atomic(s). The L2 write-back covers every dirty line of the XCD,
    whichever wave stored it, so one is enough; doing it in all waves (``cta_release_fence``) costs ~8 serial
    write-backs per publish, which is what made the fused stage1's per-chunk fences expensive.
    """
    _all_lanes_asm("s_waitcnt vmcnt(0)")
    tl.debug_barrier()
    _one_wave_asm("buffer_wbl2 sc0 sc1\n\ts_waitcnt vmcnt(0)", NUM_THREADS)
    tl.debug_barrier()


@triton.jit
def cta_acquire_fence_1w(NUM_THREADS: tl.constexpr):
    """:func:`cta_acquire_fence` with one ``buffer_inv`` per CTA: L1 (per CU) and L2 (per XCD) are shared by all
    of the CTA's waves, so one invalidate after the barrier has the same effect as one per wave."""
    tl.debug_barrier()
    _one_wave_asm("buffer_inv sc0 sc1", NUM_THREADS)
    tl.debug_barrier()


@triton.jit
def spin_eq(ptr, target, diag_ptr, SITE: tl.constexpr, idx, epoch, TIMEOUT_TICKS: tl.constexpr):
    """Spin (acquire, system scope) until ``*ptr == target``. Returns 1 on success, 0 on timeout (diag written)."""
    t0 = read_realtime()
    v = tl.atomic_add(ptr, 0, sem="acquire", scope="sys")
    ok = t0 == t0
    while (v != target) & ok:
        v = tl.atomic_add(ptr, 0, sem="acquire", scope="sys")
        ok = (read_realtime() - t0) <= TIMEOUT_TICKS
    if v != target:
        tl.atomic_add(diag_ptr, 1)
        tl.store(diag_ptr + 1, SITE)
        tl.store(diag_ptr + 2, idx)
        tl.store(diag_ptr + 3, v.to(tl.int64))
        tl.store(diag_ptr + 4, target.to(tl.int64))
        tl.store(diag_ptr + 5, epoch.to(tl.int64))
    return v == target


@triton.jit
def _notify_all_kernel(flag_ptr, epoch_ptr, heap_bases, rank, WORLD: tl.constexpr):
    """Raise ``flag[rank]`` to the current epoch on every rank (after the previous kernels' stores)."""
    cta_release_fence()
    ep = tl.load(epoch_ptr)
    for r in tl.static_range(WORLD):
        iris.atomic_xchg(flag_ptr + rank, ep, rank, r, heap_bases, sem="release", scope="sys")


@triton.jit
def _wait_all_kernel(
    flag_ptr, epoch_ptr, diag_ptr, MULT: tl.constexpr, SITE: tl.constexpr, WORLD: tl.constexpr, TIMEOUT: tl.constexpr
):
    """Wait until ``flag[src] == epoch * MULT`` for every source rank."""
    ep = tl.load(epoch_ptr)
    for src in tl.static_range(WORLD):
        spin_eq(flag_ptr + src, ep * MULT, diag_ptr, SITE, src, ep, TIMEOUT)
    cta_acquire_fence()


class SyncState:
    """Epoch counter, symmetric flags and the diagnostic buffer of one layer instance."""

    def __init__(self, ctx, timeout_us: int = 120_000_000):
        self.ctx = ctx
        self.rank, self.world = ctx.get_rank(), ctx.get_num_ranks()
        self.heap_bases = ctx.get_heap_bases()
        self.timeout = int(timeout_us) * 100  # s_memrealtime ticks (100 MHz)
        dev = ctx.get_device()
        self.epoch = torch.zeros(1, dtype=torch.int32, device=dev)
        self.diag = torch.zeros(DIAG_WORDS, dtype=torch.int64, device=dev)
        self.count_flag = ctx.zeros(self.world, dtype=torch.int32)
        self.dispatch_cnt = ctx.zeros(self.world, dtype=torch.int32)
        self.scatter_flag = ctx.zeros(self.world, dtype=torch.int32)

    def notify_all(self, flag):
        _notify_all_kernel[(1,)](flag, self.epoch, self.heap_bases, self.rank, WORLD=self.world, num_warps=4)

    def wait_all(self, flag, site: int, mult: int = 1):
        _wait_all_kernel[(1,)](
            flag, self.epoch, self.diag, MULT=mult, SITE=site, WORLD=self.world, TIMEOUT=self.timeout, num_warps=1
        )

    def check(self):
        """Raise if any spin of this rank timed out (host sync; call outside the timed/captured region)."""
        d = self.diag.tolist()
        if d[0]:
            raise RuntimeError(
                f"rank {self.rank}: {d[0]} spin timeout(s); last at {SITES.get(d[1], d[1])} "
                f"flag[{d[2]}] = {d[3]}, expected {d[4]} (epoch {d[5]})"
            )
