# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""
Timing helpers: CUDA-graph replay with events, eager event timing, and in-kernel stamps.

In-kernel stamps use Iris's ``read_realtime`` (``s_memrealtime`` + ``s_waitcnt lgkmcnt(0)`` on
CDNA3/4, a 100 MHz constant clock) and ``get_cu_id``. :func:`stamp` writes one int64 per call
into a debug buffer; ``python -m common.timing`` (from the example directory) checks that the
clock compiles and advances on the current GPU.
"""

import statistics

import torch
import triton
import triton.language as tl

from iris.device.utils import get_cu_id, read_realtime

REALTIME_HZ = 100_000_000


@triton.jit
def stamp(buf_ptr, slot):
    """Store the 100 MHz wall clock into ``buf_ptr[slot]`` (int64). Call from one program per slot."""
    tl.store(buf_ptr + slot, read_realtime())


@triton.jit
def stamp_cu(buf_ptr, slot):
    """Store the CU id of the calling program into ``buf_ptr[slot]`` (int64)."""
    tl.store(buf_ptr + slot, get_cu_id().to(tl.int64))


def ticks_to_us(ticks) -> float:
    return float(ticks) * 1e6 / REALTIME_HZ


def capture_graph(fn, warmup: int = 2, stream=None) -> torch.cuda.CUDAGraph:
    """Run ``fn`` ``warmup`` times on a side stream, then capture one call into a CUDA graph."""
    stream = stream or torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()
    return graph


def _summary(times):
    return {
        "median_ms": statistics.median(times),
        "min_ms": min(times),
        "mean_ms": statistics.fmean(times),
        "iters": len(times),
    }


def time_graph(graph: torch.cuda.CUDAGraph, iters: int = 20, back_to_back: bool = False, barrier=None):
    """Per-replay times of a captured graph.

    ``back_to_back=False``: one event pair per replay (isolated; ``barrier`` (e.g. a cross-rank
    barrier) runs before each). ``True``: ``iters`` replays between one event pair, reported as the
    mean per replay.
    """
    graph.replay()
    torch.cuda.synchronize()
    if back_to_back:
        if barrier is not None:
            barrier()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            graph.replay()
        end.record()
        end.synchronize()
        per = start.elapsed_time(end) / iters
        return {"median_ms": per, "min_ms": per, "mean_ms": per, "iters": iters}
    times = []
    for _ in range(iters):
        if barrier is not None:
            barrier()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return _summary(times)


def time_eager(fn, iters: int = 20, warmup: int = 3, barrier=None):
    """Per-call event times of ``fn`` without graphs (for code that cannot be captured)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        if barrier is not None:
            barrier()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return _summary(times)


@triton.jit
def _clock_probe_kernel(buf_ptr, cu_ptr, SPIN: tl.constexpr):
    pid = tl.program_id(0)
    t0 = read_realtime()
    acc = pid.to(tl.float32)
    for _ in range(SPIN):
        acc = acc * 1.0000001 + 1.0
    t1 = read_realtime()
    tl.store(buf_ptr + 2 * pid, t0)
    tl.store(buf_ptr + 2 * pid + 1, t1 + (acc < 0).to(tl.int64))  # keep the loop alive
    tl.store(cu_ptr + pid, get_cu_id().to(tl.int64))


def check_clock(programs: int = 64, spin: int = 20000):
    """Run a probe kernel; return (per-program elapsed us, CU ids) after checking t1 > t0."""
    buf = torch.zeros(2 * programs, dtype=torch.int64, device="cuda")
    cu = torch.zeros(programs, dtype=torch.int64, device="cuda")
    _clock_probe_kernel[(programs,)](buf, cu, SPIN=spin)
    torch.cuda.synchronize()
    t = buf.view(programs, 2).cpu()
    if not bool((t[:, 1] > t[:, 0]).all()) or not bool((t[:, 0] > 0).all()):
        raise AssertionError(f"s_memrealtime did not advance: {t[:4].tolist()}")
    return [(int(b) - int(a)) * 1e6 / REALTIME_HZ for a, b in t.tolist()], cu.cpu().tolist()


if __name__ == "__main__":
    us, cus = check_clock()
    print(f"clock ok: elapsed per program {min(us):.2f}..{max(us):.2f} us, {len(set(cus))} distinct CUs")
