#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""P3: forward progress of a persistent kernel whose programs spin on flags set by other programs.

Single GPU (every rank runs it independently; the probe needs no peers).

1. Capacity: launch ``2 x`` the formula capacity; every program takes an arrival ticket and spins until all
   programs have arrived. Programs that are resident together see the count stall at the residency limit and
   time out; the smallest count they saw is the measured capacity. Compared with ``resident_capacity()``
   computed from the compiled kernel (n_regs/VGPR occupancy, LDS, num_warps).
2. Producer/consumer at ``grid = capacity``: roles by arrival ticket, producers are the *last* tickets, so
   consumers that arrive first spin on items no producer has written yet. Must finish with zero timeouts
   and correct payloads. The same run at ``grid > capacity`` shows the consumers time out (deadlock without
   the bound), which is why every persistent launch in the plan asserts ``grid <= capacity``.

    torchrun --nproc_per_node=1 p3_persistent_progress.py
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _probe_util as pu  # noqa: E402

BLOCK = 1024


@triton.jit
def arrive_kernel(counter_ptr, seen_ptr, grid, TIMEOUT_TICKS: tl.constexpr, BLOCK: tl.constexpr):
    """All-arrive barrier with a timeout; seen[t] = arrivals observed by ticket t (== grid if it completed)."""
    t = tl.atomic_add(counter_ptr, 1, sem="relaxed", scope="gpu")
    t0 = pu.read_realtime()
    v = tl.atomic_add(counter_ptr, 0, sem="acquire", scope="gpu")
    ok = v >= 0
    while (v < grid) & ok:
        v = tl.atomic_add(counter_ptr, 0, sem="acquire", scope="gpu")
        ok = ok & (pu.read_realtime() - t0 <= TIMEOUT_TICKS)
    # keep some vector work so the kernel's register use resembles a real one a little
    x = tl.arange(0, BLOCK).to(tl.float32) * v.to(tl.float32)
    tl.store(seen_ptr + t, v + (tl.sum(x, axis=0) * 0.0).to(tl.int32))


@triton.jit
def prodcons_kernel(
    ticket_ptr,
    work_head_ptr,
    ready_ptr,  # [N_ITEMS] int32
    payload_ptr,  # [N_ITEMS, BLOCK] int32
    result_ptr,  # [N_ITEMS] int32: 1 if the consumer saw the right payload
    diag_ptr,  # [grid, 4] int32: role, items done, timed out, item it timed out on
    grid,
    n_items,
    n_prod,
    epoch,
    TIMEOUT_TICKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    t = tl.atomic_add(ticket_ptr, 1, sem="relaxed", scope="gpu")
    offs = tl.arange(0, BLOCK)
    done = t * 0
    ok = t >= 0
    stuck = t * 0 - 1
    first_prod = grid - n_prod
    if t >= first_prod:
        p = t - first_prod
        i = p
        while i < n_items:
            tl.store(payload_ptr + i * BLOCK + offs, i * BLOCK + offs + epoch)
            pu.cta_release_fence()
            tl.atomic_xchg(ready_ptr + i, epoch, sem="release", scope="gpu")
            done += 1
            i += n_prod
    else:
        i = tl.atomic_add(work_head_ptr, 1, sem="relaxed", scope="gpu")
        while (i < n_items) & ok:
            t0 = pu.read_realtime()
            v = tl.atomic_add(ready_ptr + i, 0, sem="acquire", scope="gpu")
            while (v != epoch) & ok:
                v = tl.atomic_add(ready_ptr + i, 0, sem="acquire", scope="gpu")
                ok = ok & (pu.read_realtime() - t0 <= TIMEOUT_TICKS)
            if ok:
                vals = tl.load(payload_ptr + i * BLOCK + offs)
                good = tl.sum((vals != i * BLOCK + offs + epoch).to(tl.int32), axis=0) == 0
                tl.store(result_ptr + i, good.to(tl.int32))
                done += 1
                i = tl.atomic_add(work_head_ptr, 1, sem="relaxed", scope="gpu")
            else:
                stuck = i
    tl.store(diag_ptr + t * 4 + 0, (t >= first_prod).to(tl.int32))
    tl.store(diag_ptr + t * 4 + 1, done)
    tl.store(diag_ptr + t * 4 + 2, (~ok).to(tl.int32))
    tl.store(diag_ptr + t * 4 + 3, stuck)


def measure_capacity(num_warps, timeout_us=20_000):
    dev = "cuda"
    cus = pu.num_cus()
    counter = torch.zeros(1, dtype=torch.int32, device=dev)
    # compile with a tiny grid first to read the resources
    seen = torch.zeros(1, dtype=torch.int32, device=dev)
    k = arrive_kernel[(1,)](
        counter, seen, 1, TIMEOUT_TICKS=timeout_us * pu.TICKS_PER_US, BLOCK=BLOCK, num_warps=num_warps
    )
    res = pu.kernel_resources(k)
    cap = pu.resident_capacity(res, cus)
    grid = 2 * cap["total"]
    counter.zero_()
    seen = torch.zeros(grid, dtype=torch.int32, device=dev)
    arrive_kernel[(grid,)](
        counter, seen, grid, TIMEOUT_TICKS=timeout_us * pu.TICKS_PER_US, BLOCK=BLOCK, num_warps=num_warps
    )
    torch.cuda.synchronize()
    s = seen.cpu()
    timed_out = s[s < grid]
    measured = int(timed_out.min()) if len(timed_out) else None
    # and the formula capacity itself must complete with no timeouts
    counter.zero_()
    seen = torch.zeros(cap["total"], dtype=torch.int32, device=dev)
    arrive_kernel[(cap["total"],)](
        counter, seen, cap["total"], TIMEOUT_TICKS=timeout_us * pu.TICKS_PER_US, BLOCK=BLOCK, num_warps=num_warps
    )
    torch.cuda.synchronize()
    at_formula_ok = bool((seen == cap["total"]).all())
    return {
        "num_warps": num_warps,
        "resources": res,
        "formula": cap,
        "measured_capacity": measured,
        "formula_grid_completes": at_formula_ok,
        "loop_isa": pu.isa_summary(k.asm["amdgcn"]),
    }


def run_prodcons(grid, n_items=8192, n_prod=16, num_warps=4, timeout_us=200_000, epoch=1):
    dev = "cuda"
    ticket = torch.zeros(1, dtype=torch.int32, device=dev)
    head = torch.zeros(1, dtype=torch.int32, device=dev)
    ready = torch.zeros(n_items, dtype=torch.int32, device=dev)
    payload = torch.zeros(n_items, BLOCK, dtype=torch.int32, device=dev)
    result = torch.zeros(n_items, dtype=torch.int32, device=dev)
    diag = torch.zeros(grid, 4, dtype=torch.int32, device=dev)
    t = time.perf_counter()
    k = prodcons_kernel[(grid,)](
        ticket,
        head,
        ready,
        payload,
        result,
        diag,
        grid,
        n_items,
        n_prod,
        epoch,
        TIMEOUT_TICKS=timeout_us * pu.TICKS_PER_US,
        BLOCK=BLOCK,
        num_warps=num_warps,
    )
    torch.cuda.synchronize()
    el = time.perf_counter() - t
    d = diag.cpu()
    return {
        "grid": grid,
        "n_items": n_items,
        "n_prod": n_prod,
        "items_correct": int(result.sum()),
        "consumer_timeouts": int(d[:, 2].sum()),
        "elapsed_s": round(el, 3),
        "resources": pu.kernel_resources(k),
    }


def run(num_warps_list=(4, 8), n_items=8192, n_prod=16):
    out = {"cus": pu.num_cus(), "capacity": [], "prodcons": []}
    for w in num_warps_list:
        cap = measure_capacity(w)
        out["capacity"].append(cap)
        total = cap["formula"]["total"]
        out["prodcons"].append({"num_warps": w, **run_prodcons(total, n_items, n_prod, w)})
        out["prodcons"].append({"num_warps": w, **run_prodcons(total + 2 * n_prod, n_items, n_prod, w, 20_000)})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--num_warps", type=int, nargs="+", default=[4, 8])
    p.add_argument("--n_items", type=int, default=8192)
    p.add_argument("--n_prod", type=int, default=16)
    a = p.parse_args()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    r = run(tuple(a.num_warps), a.n_items, a.n_prod)
    print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
