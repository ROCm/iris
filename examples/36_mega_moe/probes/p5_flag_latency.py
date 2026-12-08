#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""P5: one-way flag latency between two GPUs (ping-pong through system-scope release/acquire flags).

Rank 0 raises ``ping`` on rank 1 to i, rank 1 waits for it and raises ``pong`` on rank 0 to i, repeated
``iters`` times. One-way latency = round-trip / 2, timed in-kernel with s_memrealtime on rank 0.
``--payload`` also sends one 7168-B row before each flag (with the CTA-wide release fence of P2), which is
what a per-chunk readiness flag costs in dispatch. Other ranks idle.

    torchrun --nproc_per_node=2 p5_flag_latency.py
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
def pingpong_kernel(
    ping_ptr,
    pong_ptr,
    row_ptr,
    time_ptr,  # [2] int64 on rank 0: start, end ticks; [2] = timed out
    heap_bases,
    cur_rank,
    iters,
    PAYLOAD: tl.constexpr,
    ROW: tl.constexpr,
    BLOCK: tl.constexpr,
    TIMEOUT_TICKS: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    mask = offs < ROW
    other = 1 - cur_rank
    ok = cur_rank >= 0
    t_start = pu.read_realtime()
    i = cur_rank * 0 + 1
    if cur_rank == 0:
        my_flag = pong_ptr
        peer_flag = ping_ptr
    else:
        my_flag = ping_ptr
        peer_flag = pong_ptr
    while (i <= iters) & ok:
        if cur_rank == 1:
            v = tl.atomic_add(my_flag, 0, sem="acquire", scope="sys")
            while (v != i) & ok:
                v = tl.atomic_add(my_flag, 0, sem="acquire", scope="sys")
                ok = ok & (pu.read_realtime() - t_start <= TIMEOUT_TICKS)
        if PAYLOAD:
            iris.store(row_ptr + offs, offs + i, cur_rank, other, heap_bases, mask=mask)
            pu.cta_release_fence()
        iris.atomic_xchg(peer_flag, i, cur_rank, other, heap_bases, sem="release", scope="sys")
        if cur_rank == 0:
            v = tl.atomic_add(my_flag, 0, sem="acquire", scope="sys")
            while (v != i) & ok:
                v = tl.atomic_add(my_flag, 0, sem="acquire", scope="sys")
                ok = ok & (pu.read_realtime() - t_start <= TIMEOUT_TICKS)
        i += 1
    t_end = pu.read_realtime()
    tl.store(time_ptr + 0, t_start)
    tl.store(time_ptr + 1, t_end)
    tl.store(time_ptr + 2, (~ok).to(tl.int64))


def run(ctx, iters=20000, payload=False, num_warps=4, timeout_us=5_000_000):
    rank, world = ctx.get_rank(), ctx.get_num_ranks()
    assert world >= 2
    ping = ctx.zeros((1,), dtype=torch.int32)
    pong = ctx.zeros((1,), dtype=torch.int32)
    row = ctx.zeros((ROW_INT32,), dtype=torch.int32)
    times = torch.zeros(3, dtype=torch.int64, device="cuda")
    out = None
    for n in (16, iters):  # first launch compiles and warms up
        ping.zero_()
        pong.zero_()
        torch.cuda.synchronize()
        ctx.barrier()
        if rank < 2:
            pingpong_kernel[(1,)](
                ping,
                pong,
                row,
                times,
                ctx.get_heap_bases(),
                rank,
                n,
                PAYLOAD=payload,
                ROW=ROW_INT32,
                BLOCK=BLOCK,
                TIMEOUT_TICKS=timeout_us * pu.TICKS_PER_US,
                num_warps=num_warps,
            )
            torch.cuda.synchronize()
        ctx.barrier()
        t = times.cpu().tolist()
        rtt_us = (t[1] - t[0]) / pu.TICKS_PER_US / n
        out = {
            "rank": rank,
            "payload": payload,
            "iters": n,
            "timed_out": bool(t[2]),
            "rtt_us": round(rtt_us, 3),
            "one_way_us": round(rtt_us / 2, 3),
        }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--iters", type=int, default=20000)
    p.add_argument("--num_warps", type=int, default=4)
    a = p.parse_args()
    ctx = pu.setup()
    for payload in (False, True):
        r = run(ctx, a.iters, payload, a.num_warps)
        if r["rank"] == 0:
            print(json.dumps(r), flush=True)
    pu.teardown(ctx)


if __name__ == "__main__":
    main()
