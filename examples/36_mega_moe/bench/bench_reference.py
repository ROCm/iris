#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""
Torch EP reference at a real shape: checks reference_distributed against reference_local
and times the distributed one (plan baseline A0: all_to_all + per-expert matmuls, eager).

    torchrun --nproc_per_node 4 examples/36_mega_moe/bench/bench_reference.py --tokens 1024 --route uniform
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import reference as ref  # noqa: E402
from common.routing import DSV4, ROUTES, SMALL, make_inputs  # noqa: E402
from common.timing import time_eager  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shape", choices=("dsv4", "small"), default="dsv4")
    p.add_argument("--tokens", type=int, default=1024)
    p.add_argument("--route", choices=ROUTES, default="uniform")
    p.add_argument("--numerics", default="bf16,fp8")
    p.add_argument("--iters", type=int, default=3)
    p.add_argument("--no-check", action="store_true", help="skip the per-rank reference_local comparison")
    args = p.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{local_rank}"))
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device(f"cuda:{local_rank}")
    shape = DSV4 if args.shape == "dsv4" else SMALL

    x, w, ids = make_inputs(args.tokens, rank, world, shape, args.route, device=device)
    for numerics in args.numerics.split(","):
        fp8 = ref.fp8_dtype(device) if numerics == "fp8" else None
        rank_w = ref.make_rank_weights(rank, world, shape, device=device, fp8=fp8)
        dist.barrier()
        res = ref.reference_distributed(x, w, ids, shape, rank_w, numerics)
        err = -1.0
        if not args.no_check:
            err = ref.rel_l2(res.out, ref.reference_local(x, w, ids, shape, numerics).out)
        t = time_eager(
            lambda rw=rank_w, n=numerics: ref.reference_distributed(x, w, ids, shape, rw, n), iters=args.iters
        )
        errs = [None] * world
        dist.all_gather_object(errs, (err, t["median_ms"], sum(res.stats["recv_counts"])))
        if rank == 0:
            for r, (e, ms, rows) in enumerate(errs):
                print(f"{numerics:5} rank {r}: recv rows {rows:6d}  dist-vs-local rel-L2 {e:.2e}  A0 {ms:8.2f} ms")
        del rank_w
        torch.cuda.empty_cache()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
