#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""P1 + P2: peer row store followed by a system-scope release flag; consumer acquires and checks the row.

Ranks form a ring: rank r produces into rank r+1 and consumes what rank r-1 produced. Each of C channels
is a (producer program, consumer program) pair with one row slot, so every epoch overwrites the previous
row: a consumer that sees flag == e but reads row e-1 (or a mix) counts a stale read.

    producer: wait ack[c] >= e-1 (local, acquire)  ->  iris.store(row e) to next rank
              ->  iris.atomic_xchg(flag[c], e, release, sys) on next rank
    consumer: spin flag[c] == e (local, acquire sys)  ->  load row, compare
              ->  iris.atomic_xchg(ack[c], e, release, sys) on previous rank

``--sem relaxed`` drops release/acquire (negative control: shows whether the detector can see staleness).

    torchrun --nproc_per_node=2 p1_p2_flag_handoff.py --iters 65536 --channels 16
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _probe_util as pu  # noqa: E402
from kernels.flags import cta_acquire_fence_1w, cta_release_fence_1w  # noqa: E402

import iris  # noqa: E402

ROW_INT32 = 1792  # 7168 B, one fp8 row of hidden 7168
BLOCK = 2048


@triton.jit
def _spin(ptr, target, ok, t_start, TIMEOUT_TICKS: tl.constexpr, SEM: tl.constexpr, GE: tl.constexpr):
    """Spin until *ptr == target (or >= with GE); ``ok`` goes false after TIMEOUT_TICKS of s_memrealtime."""
    v = tl.atomic_add(ptr, 0, sem=SEM, scope="sys")
    if GE:
        pending = v < target
    else:
        pending = v != target
    while pending & ok:
        v = tl.atomic_add(ptr, 0, sem=SEM, scope="sys")
        if GE:
            pending = v < target
        else:
            pending = v != target
        ok = ok & (pu.read_realtime() - t_start <= TIMEOUT_TICKS)
    return v, ok & ~pending


@triton.jit
def handoff_kernel(
    slot_ptr,  # [C, ROW_INT32] int32, written by the previous rank
    flag_ptr,  # [C] int32, raised by the previous rank's producer
    ack_ptr,  # [C] int32, raised by the next rank's consumer
    stats_ptr,  # [2*C, 6] int64: errors, epochs done, timed out, last flag, last bad epoch, its data epoch
    heap_bases,
    cur_rank,
    next_rank,
    prev_rank,
    n_iters,
    C: tl.constexpr,
    ROW: tl.constexpr,
    BLOCK: tl.constexpr,
    TIMEOUT_TICKS: tl.constexpr,
    ACQ: tl.constexpr,
    REL: tl.constexpr,
    PROD_FENCE: tl.constexpr,  # 0 none, 1 all-wave "buffer_wbl2 + s_waitcnt vmcnt(0)", 2 all-wave vmcnt(0) only,
    # 3 kernels.flags.cta_release_fence_1w (all-wave vmcnt(0), barrier, one-wave wbl2 + vmcnt(0), barrier)
    CONS_FENCE: tl.constexpr,  # 0 none, 1 cta_acquire_fence, 2 kernels.flags.cta_acquire_fence_1w
    NUM_THREADS: tl.constexpr,
    DELAY: tl.constexpr,  # control: s_sleep instead of a fence, producer side
    STORE_CM: tl.constexpr,  # cache modifier of the payload stores (None or ".wt")
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < ROW

    ok = pid >= 0  # tensor-typed True (loop-carried)
    errors = tl.zeros((), dtype=tl.int64)
    last = tl.zeros((), dtype=tl.int32)
    seen_epoch = tl.zeros((), dtype=tl.int32)
    bad_epoch = tl.zeros((), dtype=tl.int32)
    e = pid * 0 + 1
    if pid < C:
        c = pid
        while (e <= n_iters) & ok:
            t0 = pu.read_realtime()
            last, ok = _spin(ack_ptr + c, e - 1, ok, t0, TIMEOUT_TICKS, ACQ, True)
            if ok:
                vals = (e << 11) | offs
                iris.store(
                    slot_ptr + c * ROW + offs, vals, cur_rank, next_rank, heap_bases, mask=mask, cache_modifier=STORE_CM
                )
                if PROD_FENCE == 1:
                    pu.cta_release_fence()
                if PROD_FENCE == 3:
                    cta_release_fence_1w(NUM_THREADS)
                if PROD_FENCE == 2:
                    pu._all_lanes_asm("s_waitcnt vmcnt(0)")
                    tl.debug_barrier()
                if DELAY:
                    pu._all_lanes_asm("s_sleep 127\n\ts_sleep 127")
                iris.atomic_xchg(flag_ptr + c, e, cur_rank, next_rank, heap_bases, sem=REL, scope="sys")
                e += 1
    else:
        c = pid - C
        while (e <= n_iters) & ok:
            t0 = pu.read_realtime()
            last, ok = _spin(flag_ptr + c, e, ok, t0, TIMEOUT_TICKS, ACQ, False)
            if ok:
                if CONS_FENCE == 1:
                    pu.cta_acquire_fence()
                if CONS_FENCE == 2:
                    cta_acquire_fence_1w(NUM_THREADS)
                vals = tl.load(slot_ptr + c * ROW + offs, mask=mask, other=0)
                expected = (e << 11) | offs
                bad = (vals != expected) & mask
                n_bad = tl.sum(bad.to(tl.int64))
                errors += n_bad
                # epoch the stale data belongs to (max over the bad lanes), for the last bad handoff
                seen_epoch = tl.where(n_bad > 0, tl.max(tl.where(bad, vals >> 11, -1), axis=0), seen_epoch)
                bad_epoch = tl.where(n_bad > 0, e, bad_epoch)
                iris.atomic_xchg(ack_ptr + c, e, cur_rank, prev_rank, heap_bases, sem=REL, scope="sys")
                e += 1
    tl.store(stats_ptr + pid * 6 + 0, errors)
    tl.store(stats_ptr + pid * 6 + 1, (e - 1).to(tl.int64))
    tl.store(stats_ptr + pid * 6 + 2, (~ok).to(tl.int64))
    tl.store(stats_ptr + pid * 6 + 3, last.to(tl.int64))
    tl.store(stats_ptr + pid * 6 + 4, bad_epoch.to(tl.int64))
    tl.store(stats_ptr + pid * 6 + 5, seen_epoch.to(tl.int64))


def run(
    ctx, iters=4096, channels=8, sem="release_acquire", timeout_us=2_000_000, num_warps=4, fix="both", dump_isa=None
):
    rank, world = ctx.get_rank(), ctx.get_num_ranks()
    assert world >= 2, "needs >= 2 ranks"
    C = channels
    slot = ctx.zeros((C, ROW_INT32), dtype=torch.int32)
    flag = ctx.zeros((C,), dtype=torch.int32)
    ack = ctx.zeros((C,), dtype=torch.int32)
    stats = torch.zeros((2 * C, 6), dtype=torch.int64, device="cuda")

    def launch(n):
        slot.zero_()
        flag.zero_()
        ack.zero_()
        stats.zero_()
        torch.cuda.synchronize()
        ctx.barrier()
        t = time.perf_counter()
        k = handoff_kernel[(2 * C,)](
            slot,
            flag,
            ack,
            stats,
            ctx.get_heap_bases(),
            rank,
            (rank + 1) % world,
            (rank - 1) % world,
            n,
            C=C,
            ROW=ROW_INT32,
            BLOCK=BLOCK,
            TIMEOUT_TICKS=timeout_us * pu.TICKS_PER_US,
            ACQ="relaxed" if sem == "relaxed" else "acquire",
            REL="relaxed" if sem == "relaxed" else "release",
            PROD_FENCE={"prod": 1, "both": 1, "prod_wait": 2, "wt": 2, "prod1w": 3, "both1w": 3}.get(fix, 0),
            CONS_FENCE={"cons": 1, "both": 1, "both1w": 2}.get(fix, 0),
            NUM_THREADS=64 * num_warps,
            DELAY=fix == "delay",
            STORE_CM=".wt" if fix == "wt" else None,
            num_warps=num_warps,
        )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t
        ctx.barrier()
        return k, elapsed

    launch(2)  # compile + warm up
    k, elapsed = launch(iters)

    s = stats.cpu()
    cons = s[C:]
    result = {
        "rank": rank,
        "world": world,
        "sem": sem,
        "fix": fix,
        "num_warps": num_warps,
        "channels": C,
        "iters_per_channel": iters,
        "handoffs_checked": int(cons[:, 1].sum()),
        "stale_elements": int(cons[:, 0].sum()),
        "timeouts": int(s[:, 2].sum()),
        "stale_handoff_examples": [(int(a), int(b)) for a, b in cons[:, 4:6].tolist() if a > 0][:4],
        "elapsed_s": round(elapsed, 3),
        "us_per_handoff_per_channel": round(elapsed / max(iters, 1) * 1e6, 2),
        "isa": pu.isa_summary(k.asm["amdgcn"]),
        "resources": pu.kernel_resources(k),
    }
    if dump_isa and rank == 0:
        Path(dump_isa).write_text(k.asm["amdgcn"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--iters", type=int, default=65536)
    p.add_argument("--channels", type=int, default=16)
    p.add_argument("--sem", choices=["release_acquire", "relaxed", "both"], default="both")
    p.add_argument("--timeout_us", type=int, default=5_000_000)
    p.add_argument(
        "--fix",
        choices=["none", "prod", "prod_wait", "cons", "both", "delay", "wt", "prod1w", "both1w"],
        default="both",
    )
    p.add_argument("--num_warps", type=int, default=4)
    p.add_argument("--dump_isa", type=str, default=None, help="write rank 0's AMDGCN to this path")
    a = p.parse_args()
    ctx = pu.setup()
    sems = ["release_acquire", "relaxed"] if a.sem == "both" else [a.sem]
    for sem in sems:
        r = run(
            ctx,
            a.iters,
            a.channels,
            sem,
            a.timeout_us,
            a.num_warps,
            a.fix,
            dump_isa=a.dump_isa if sem != "relaxed" else None,
        )
        print(json.dumps(r if r["rank"] == 0 else {k: r[k] for k in r if k not in ("isa", "resources")}), flush=True)
    pu.teardown(ctx)


if __name__ == "__main__":
    main()
