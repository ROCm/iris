#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""P4: CU-driven peer store bandwidth with 7168-B rows (one fp8 row of hidden 7168).

Every rank sends ``rows`` rows to each of its ``world - 1`` peers at once (an all-to-all, like dispatch),
with ``k`` programs per destination; each program copies rows ``p, p + k, ...`` one row at a time through
``iris.store``. Reports GB/s per link (bytes to one peer / time) and per rank (all peers). With 4 GPUs a
rank has 3 peers, so per-rank numbers are 3/7 of an 8-GPU all-to-all's link count.

    torchrun --nproc_per_node=4 p4_peer_bandwidth.py --k 1 2 4 8 16 32
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _probe_util as pu  # noqa: E402

import iris  # noqa: E402

ROW_INT32 = 1792
BLOCK = 2048


@triton.jit
def peer_copy_kernel(
    src_ptr,  # [world-1, rows, ROW] int32 local: row block for each peer
    dst_ptr,  # [world, rows, ROW] int32 symmetric: slot per source rank
    heap_bases,
    cur_rank,
    world,
    rows,
    ROW: tl.constexpr,
    BLOCK: tl.constexpr,
    K: tl.constexpr,
    CM: tl.constexpr,
):
    p = tl.program_id(0)
    d = tl.program_id(1)
    to_rank = (cur_rank + 1 + d) % world
    offs = tl.arange(0, BLOCK)
    mask = offs < ROW
    src = src_ptr + tl.cast(d, tl.int64) * rows * ROW
    dst = dst_ptr + tl.cast(cur_rank, tl.int64) * rows * ROW
    for r in range(p, rows, K):
        v = tl.load(src + r.to(tl.int64) * ROW + offs, mask=mask)
        iris.store(dst + r.to(tl.int64) * ROW + offs, v, cur_rank, to_rank, heap_bases, mask=mask, cache_modifier=CM)


def run(ctx, ks=(1, 2, 4, 8, 16, 32), rows=8192, reps=5, num_warps=4, cm=None, check=True):
    rank, world = ctx.get_rank(), ctx.get_num_ranks()
    assert world >= 2
    src = (
        torch.arange(rows * ROW_INT32, dtype=torch.int32, device="cuda")
        .repeat(world - 1, 1)
        .view(world - 1, rows, ROW_INT32)
    )
    src += (rank * 16 + torch.arange(world - 1, device="cuda", dtype=torch.int32)).view(-1, 1, 1) << 20
    src = src.contiguous()
    dst = ctx.zeros((world, rows, ROW_INT32), dtype=torch.int32)
    hb = ctx.get_heap_bases()
    results = []
    for k in ks:
        times = []
        for rep in range(reps + 1):
            ctx.barrier()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            peer_copy_kernel[(k, world - 1)](
                src, dst, hb, rank, world, rows, ROW=ROW_INT32, BLOCK=BLOCK, K=k, CM=cm, num_warps=num_warps
            )
            end.record()
            torch.cuda.synchronize()
            if rep:
                times.append(start.elapsed_time(end) * 1e-3)
        ctx.barrier()
        t = sorted(times)[len(times) // 2]
        link_bytes = rows * ROW_INT32 * 4
        results.append(
            {
                "k": k,
                "programs": k * (world - 1),
                "ms": round(t * 1e3, 3),
                "GBps_per_link": round(link_bytes / t / 1e9, 1),
                "GBps_per_rank": round(link_bytes * (world - 1) / t / 1e9, 1),
            }
        )
    ok = None
    if check:
        ctx.barrier()
        ok = True
        base = torch.arange(rows * ROW_INT32, dtype=torch.int32, device="cuda").view(rows, ROW_INT32)
        for s in range(world):
            if s == rank:
                continue
            d = (rank - s - 1) % world  # this rank is peer index d of source s
            exp = base + ((s * 16 + d) << 20)
            ok &= bool(torch.equal(dst[s], exp))
    return {
        "rank": rank,
        "world": world,
        "rows_per_peer": rows,
        "cm": cm,
        "num_warps": num_warps,
        "ok": ok,
        "bw": results,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--k", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    p.add_argument("--rows", type=int, default=8192)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--num_warps", type=int, default=4)
    p.add_argument("--cm", type=str, default=None, help="store cache modifier, e.g. .wt")
    a = p.parse_args()
    ctx = pu.setup(heap_size=1 << 31)
    r = run(ctx, tuple(a.k), a.rows, a.reps, a.num_warps, a.cm)
    print(json.dumps(r), flush=True)
    pu.teardown(ctx)


if __name__ == "__main__":
    main()
