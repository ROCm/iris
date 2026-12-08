#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""
MegaMoE Variant A1: the EP MoE layer as separate kernels with device-side flags (plan §6.1).

    fill/quant -> prepare (histogram, count exchange, plan) -> dispatch -> wait_dispatch
    -> gemm1 (+SwiGLU) -> gemm2 + scatter to the source rank -> notify -> combine (wait + reduce)

No host sync in the steady state (with ``--gemm triton`` or ``--gemm torch --capturable``), so a call
can be captured in a CUDA graph and replayed with new routing in the same input buffers. Data layout:
CONTRACT.md. Flag protocol: kernels/flags.py, kernels/prepare.py.

    torchrun --nproc_per_node=4 a1.py --shape small --tokens 256 --route all --numerics bf16 --replays 1,2,1000
    torchrun --nproc_per_node=4 a1.py --shape dsv4 --tokens 1024 --route uniform --numerics fp8 --gemm triton

Numerics (common/reference.py): bf16, fp8 (per-token fp8 x, per-channel fp8 weights), w4 (per-token fp8 x, MXFP4
weights), a8w4 (fp8 x with 1x32 E8M0 scales, MXFP4 weights, hidden requantized per 1x32: FlyDSL MegaMoEV2's a8w4).
w4 and a8w4 need ``--gemm triton``.

``--stage1 fused`` (Variant A2, needs ``--gemm triton``) replaces dispatch -> wait_dispatch -> gemm1 with one
persistent kernel (kernels/stage1_fused.py): producer programs copy rows and raise per-m-tile flags, consumer
programs run GEMM1 tiles as soon as their m-tile is complete.
"""

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parent))

import iris  # noqa: E402

from common import reference as ref  # noqa: E402
from common.routing import DSV4, ROUTES, SMALL, MoEShape, make_inputs, routing_histogram, tokens_per_rank  # noqa: E402
from common.timing import capture_graph  # noqa: E402
from kernels.combine import combine, notify_scatter_done  # noqa: E402
from kernels.dispatch import dispatch, wait_dispatch  # noqa: E402
from kernels.flags import SyncState  # noqa: E402
from kernels.gemm_torch import TorchGemm  # noqa: E402
from kernels.prepare import Plan, prepare, quant_fp8, quant_mxfp8  # noqa: E402

BM = 128
DEBUG_SYNC = os.environ.get("A1_DEBUG_SYNC") == "1"  # sync + print between stages
SHAPES = {"small": SMALL, "dsv4": DSV4}
STAGES = ("fill_quant", "prepare", "dispatch", "wait_dispatch", "gemm1", "gemm2_scatter", "combine")
STAGES_FUSED = ("fill_quant", "prepare", "stage1", "gemm2_scatter", "combine")
STAGE1_STAMPS = os.environ.get("A1_STAGE1_STAMPS") == "1"  # per-program s_memrealtime stamps of the fused kernel


class Recv:
    """Receive buffers of CONTRACT.md on the symmetric heap. ``x`` is an int32 view of the rows.

    ``scale``: fp32 [MAX_ROWS] (one scale per row), or for ``block_scale`` (a8w4) an int32 [MAX_ROWS, H / 128] view
    of the H / 32 E8M0 bytes of each row (``scale_rows``: the uint8 view GEMM1 reads).
    """

    def __init__(self, ctx, max_rows, hidden, fp8, block_scale: bool = False):
        elt = 1 if fp8 is not None else 2
        self.x = ctx.zeros((max_rows, hidden * elt // 4), dtype=torch.int32)
        if block_scale:
            assert hidden % 128 == 0
            self.scale = ctx.zeros((max_rows, hidden // 128), dtype=torch.int32)  # E8M0 0 = 2**-127, never NaN
            self.scale_rows = self.scale.view(torch.uint8)
        else:
            self.scale = ctx.zeros(max_rows, dtype=torch.float32)
            self.scale.fill_(1.0)
            self.scale_rows = self.scale
        self.src = ctx.zeros(max_rows, dtype=torch.int32)
        self.src.fill_(-1)
        self.weight = ctx.zeros(max_rows, dtype=torch.float32)
        self.x_fp8 = self.x.view(fp8) if fp8 is not None else None
        self.x_bf16 = self.x.view(torch.bfloat16) if fp8 is None else None

    @property
    def x_rows(self):
        return self.x_fp8 if self.x_fp8 is not None else self.x_bf16


class TritonGemm:
    """Adapter to kernels.gemm1 / kernels.gemm2 (the GEMM fork's kernels)."""

    def __init__(self, weights, shape, numerics, max_rows, device, sync):
        from kernels import gemm1 as g1
        from kernels import gemm2 as g2

        self.g1, self.g2, self.shape, self.sync = g1, g2, shape, sync
        self.qm = {"bf16": g1.QM_BF16, "fp8": g1.QM_FP8, "w4": g1.QM_W4, "a8w4": g1.QM_A8W4}[numerics]
        H, inter = shape.hidden, shape.inter
        self.cfg1 = g1.fit_config(g1.default_config(self.qm), H, inter)
        if os.environ.get("A1_G1_CFG"):  # experiments: GEMM1 config overrides, e.g. "PRESHUF=0,GROUP_M=4"
            kv = (f.split("=") for f in os.environ["A1_G1_CFG"].split(","))
            self.cfg1 = g1.fit_config(replace(self.cfg1, **{k: int(v) for k, v in kv}), H, inter)
        self.cfg2 = g2.fit_config(g2.default_config(self.qm), H, inter)
        if self.qm == g1.QM_BF16:
            self.w1, self.w1_scale = ref.interleave_gate_up(weights.w1), None
            self.w2, self.w2_scale = weights.w2.contiguous(), None
        elif self.qm == g1.QM_FP8:
            self.w1 = ref.interleave_gate_up(weights.w1_q)
            self.w1_scale = ref.interleave_gate_up(weights.w1_scale[..., None]).squeeze(-1).contiguous()
            self.w2, self.w2_scale = weights.w2_q.contiguous(), weights.w2_scale.contiguous()
        else:  # MXFP4: packed e2m1 + E8M0 (interleaved like the rows; preshuffled if the config asks for it)
            assert weights.mx
            self.w1 = ref.interleave_gate_up(weights.w1_q)
            if self.cfg1.PRESHUF:
                self.w1 = g1.preshuffle_w4(self.w1)
            w1s = ref.interleave_gate_up(weights.w1_scale)
            self.w1_scale = g1.swizzle_mx_scale(w1s) if self.cfg1.SWIZZLE_SCALE else w1s
            self.w2 = weights.w2_q.contiguous()
            w2s = weights.w2_scale.contiguous()
            self.w2_scale = g1.swizzle_mx_scale(w2s) if self.cfg2.SWIZZLE_SCALE else w2s
        self.g2_local = os.environ.get("A1_G2_LOCAL") == "1"  # experiment: no scatter (timing only, output wrong)
        two_pass = self.qm in (g1.QM_FP8, g1.QM_W4)
        self.ws = g1.Gemm1Workspace(max_rows, inter, self.cfg1.BLOCK_N, device) if two_pass else None

    def gemm1(self, recv, plan, h, h_scale):
        self.g1.gemm1(
            recv.x_rows,
            recv.scale_rows,
            self.w1,
            self.w1_scale,
            plan.tile_expert,
            plan.num_tiles,
            self.shape.swiglu_limit,
            h=h,
            h_scale=h_scale,
            workspace=self.ws,
            config=self.cfg1,
        )

    def gemm2_scatter(self, sync, recv, plan, h, h_scale, combine_buf, combine_scale=None):
        if self.g2_local:
            if not hasattr(self, "_g2_out"):
                self._g2_out = torch.empty(h.shape[0], combine_buf.shape[1], dtype=torch.bfloat16, device=h.device)
            self.g2.gemm2(
                h,
                h_scale,
                self.w2,
                self.w2_scale,
                plan.tile_expert,
                plan.num_tiles,
                recv.weight,
                out=self._g2_out,
                config=self.cfg2,
            )
            return
        self.g2.gemm2(
            h,
            h_scale,
            self.w2,
            self.w2_scale,
            plan.tile_expert,
            plan.num_tiles,
            recv.weight,
            recv_src=recv.src,
            combine_buf=combine_buf,
            combine_scale=combine_scale,
            heap_bases=sync.heap_bases,
            rank=sync.rank,
            config=self.cfg2,
        )


class A1Layer:
    def __init__(
        self,
        ctx,
        shape,
        max_tokens: int,
        numerics: str = "bf16",
        gemm: str = "torch",
        capturable: bool = False,
        dispatch_programs: int = 16,
        timeout_us: int = 120_000_000,
        weights=None,
        interleave: bool = True,
        payload: str = "bf16",
        stage1: str = "separate",
        stage1_opts: dict | None = None,
    ):
        self.interleave = interleave
        if stage1 not in ("separate", "fused"):
            raise ValueError(stage1)
        if stage1 == "fused" and gemm != "triton":
            raise NotImplementedError("--stage1 fused needs --gemm triton")
        self.stage1 = stage1
        if payload not in ("bf16", "fp8"):
            raise ValueError(payload)
        if payload == "fp8" and gemm != "triton":
            raise NotImplementedError("fp8 combine payload needs --gemm triton")
        self.payload = payload
        if numerics not in ("bf16", "fp8") + ref.MX_NUMERICS:
            raise ValueError(f"A1 supports bf16, fp8, w4 and a8w4, not {numerics}")
        if numerics in ref.MX_NUMERICS and gemm != "triton":
            raise NotImplementedError(f"{numerics} needs --gemm triton")
        self.ctx, self.shape, self.numerics, self.max_tokens = ctx, shape, numerics, max_tokens
        self.rank, self.world = ctx.get_rank(), ctx.get_num_ranks()
        device = ctx.get_device()
        L, K, H, I = shape.local_experts(self.world), shape.topk, shape.hidden, shape.inter
        self.fp8 = ref.fp8_dtype(device) if numerics != "bf16" else None  # fp8 activations
        self.block_scale = numerics == "a8w4"  # 1x32 E8M0 activation scales
        self.max_rows = -(-(self.world * max_tokens * K + L * (BM - 1)) // BM) * BM
        self.max_tiles = self.max_rows // BM
        self.programs = dispatch_programs

        self.sync = SyncState(ctx, timeout_us)
        self.plan = Plan(self.world, shape, max_tokens, self.max_tiles, BM, device, ctx)
        self.recv = Recv(ctx, self.max_rows, H, self.fp8, block_scale=self.block_scale)
        if payload == "fp8":  # fp8 rows + one fp32 scale per 128 columns (7,392 B/row for H = 7168)
            self.combine_buf = ctx.zeros((max_tokens * K, H), dtype=torch.float8_e4m3fn)
            self.combine_scale = ctx.zeros((max_tokens * K, H // 128), dtype=torch.float32)
        else:
            self.combine_buf = ctx.zeros((max_tokens * K, H), dtype=torch.bfloat16)
            self.combine_scale = None
        if self.block_scale:
            from kernels.gemm1 import h_scale_swizzled

            self.xq = torch.zeros((max_tokens, H), dtype=self.fp8, device=device)
            self.xs = torch.zeros((max_tokens, H // 128), dtype=torch.int32, device=device)  # E8M0 bytes, int32 view
            self.h = torch.zeros((self.max_rows, I), dtype=self.fp8, device=device)
            hs_shape = (self.max_rows // 32, I) if h_scale_swizzled(I) else (self.max_rows, I // 32)
            self.h_scale = torch.zeros(hs_shape, dtype=torch.uint8, device=device)
        elif self.fp8 is not None:
            self.xq = torch.zeros((max_tokens, H), dtype=self.fp8, device=device)
            self.xs = torch.zeros(max_tokens, dtype=torch.float32, device=device)
            self.h = torch.zeros((self.max_rows, I), dtype=self.fp8, device=device)
            self.h_scale = torch.zeros(self.max_rows, dtype=torch.float32, device=device)
        else:
            self.h = torch.zeros((self.max_rows, I), dtype=torch.bfloat16, device=device)
            self.h_scale = None
        self.weights = weights or ref.make_rank_weights(self.rank, self.world, shape, numerics=numerics, device=device)
        if gemm == "torch":
            self.gemm = TorchGemm(self.weights, shape, numerics, BM, self.max_rows, device, capturable=capturable)
        elif gemm == "triton":
            self.gemm = TritonGemm(self.weights, shape, numerics, self.max_rows, device, self.sync)
        else:
            raise ValueError(gemm)
        self.s1 = None
        if stage1 == "fused":
            from kernels.stage1_fused import Stage1Fused

            opts = {"stamps": STAGE1_STAMPS, **(stage1_opts or {})}
            self.s1 = Stage1Fused(ctx, self.sync, self.max_tiles, self.gemm, **opts)
        self.hb_host = self.sync.heap_bases.cpu().clone()
        ctx.barrier()  # every rank's buffers exist before any peer writes into them

    def forward(self, x, weights, ids, out=None, events=None):
        """One layer call. ``events``: optional dict stage -> (start, end) CUDA events to record."""
        T = x.shape[0]
        out = out if out is not None else torch.empty((T, self.shape.hidden), dtype=torch.bfloat16, device=x.device)
        rec = _Recorder(events, self)

        rec.start("fill_quant")
        self.recv.src.fill_(-1)
        self.recv.weight.zero_()
        if self.block_scale:
            quant_mxfp8(x, self.xq[:T], self.xs[:T].view(torch.uint8))
            xw, xs = self.xq[:T].view(torch.int32), self.xs[:T]
        elif self.fp8 is not None:
            quant_fp8(x, self.xq[:T], self.xs[:T])
            xw, xs = self.xq[:T].view(torch.int32), self.xs[:T]
        else:
            xw, xs = x.view(torch.int32), None
        rec.next("prepare")
        prepare(self.sync, self.plan, self.shape, ids, BM, interleave=self.interleave, tile_rows=self.s1 is not None)
        if self.s1 is not None:
            rec.next("stage1")
            self.s1(self.plan, xw, xs, weights, self.recv, self.h, self.h_scale)
        else:
            rec.next("dispatch")
            dispatch(self.sync, self.plan, xw, xs, weights, self.recv, programs=self.programs)
            rec.next("wait_dispatch")
            wait_dispatch(self.sync, self.programs)
            rec.next("gemm1")
            self.gemm.gemm1(self.recv, self.plan, self.h, self.h_scale)
        rec.next("gemm2_scatter")
        if DEBUG_SYNC:
            n = int(self.plan.num_tiles.item())
            src = self.recv.src[: n * BM]
            v = src[src >= 0]
            print(
                f"[rank {self.rank}] num_tiles {n}/{self.max_tiles} valid rows {v.numel()} "
                f"src ranks [{int((v >> 24).min())}, {int((v >> 24).max())}] "
                f"slots max {int((v & 0xFFFFFF).max())} (< {self.combine_buf.shape[0]}) "
                f"tile_expert range [{int(self.plan.tile_expert[:n].min())}, {int(self.plan.tile_expert[:n].max())}]",
                flush=True,
            )
        if self.combine_scale is None:
            self.gemm.gemm2_scatter(self.sync, self.recv, self.plan, self.h, self.h_scale, self.combine_buf)
        else:
            self.gemm.gemm2_scatter(
                self.sync, self.recv, self.plan, self.h, self.h_scale, self.combine_buf, self.combine_scale
            )
        if DEBUG_SYNC:
            rec.next("notify")
        notify_scatter_done(self.sync)
        rec.next("combine")
        combine(self.sync, self.combine_buf, ids, out, self.combine_scale)
        rec.stop()
        return out


_T0 = time.perf_counter()


def log(msg):
    """Timestamped progress line from rank 0 (stderr, unbuffered)."""
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(f"[a1 {time.perf_counter() - _T0:7.1f}s] {msg}", file=sys.stderr, flush=True)


class _Recorder:
    def __init__(self, events, layer=None):
        self.events, self.cur, self.layer = events, None, layer

    def start(self, name):
        if self.events is not None:
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            self.events.setdefault(name, []).append((s, e))
            self.cur = name

    def next(self, name):
        self.stop()
        if DEBUG_SYNC:
            torch.cuda.synchronize()
            hb = self.layer.sync.heap_bases.cpu() if self.layer is not None else None
            hb_ok = hb is None or torch.equal(hb, self.layer.hb_host)
            print(f"[rank {dist.get_rank()}] before {name}: ok, heap_bases intact {hb_ok}", flush=True)
        self.start(name)

    def stop(self):
        if self.events is not None and self.cur is not None:
            self.events[self.cur][-1][1].record()
            self.cur = None


# --------------------------------------------------------------------------- checks


def all_inputs(shape, world, tokens, route, seed, device):
    """Every rank's inputs (regenerated from the seed): list of (x, weights, ids)."""
    return [make_inputs(tokens[s], s, world, shape, route, seed=seed, device=device) for s in range(world)]


@torch.no_grad()
def check_stages(layer, inputs):
    """Plan vs routing histogram; every received row/scale/weight/expert vs its source. Returns a dict."""
    shape, rank, world = layer.shape, layer.rank, layer.world
    L, K = shape.local_experts(world), shape.topk
    res = {}
    hist = torch.stack([routing_histogram(ids, shape, world).reshape(-1) for _, _, ids in inputs])
    res["plan_counts_ok"] = bool(torch.equal(layer.plan.count_mat.long().cpu(), hist.cpu()))

    n_rows = int(layer.plan.num_tiles.item()) * BM
    src = layer.recv.src[:n_rows].long()
    valid = src >= 0
    expect_rows = int(hist[:, rank * L : (rank + 1) * L].sum())
    res["rows_received"] = int(valid.sum())
    res["rows_expected"] = expect_rows
    rows_idx = torch.nonzero(valid).squeeze(1)
    s_of, j_of = src[rows_idx] >> 24, src[rows_idx] & 0xFFFFFF
    tile_e = layer.plan.tile_expert.long().repeat_interleave(BM)[rows_idx]
    bad = 0
    for s in range(world):
        sel = rows_idx[s_of == s]
        j = j_of[s_of == s]
        x, w, ids = inputs[s]
        t, k = j // K, j % K
        g = ids.reshape(-1).long()[j]
        bad += int((g // L != rank).sum()) + int((g % L != tile_e[s_of == s]).sum())
        bad += int((layer.recv.weight[sel] != w.reshape(-1)[j]).sum())
        if not sel.numel():  # nothing from s (A1_STAGE1_TIMING_ONLY runs without copies)
            continue
        if layer.fp8 is not None:  # rows and scale bytes bit-identical to the source quant
            q, sc = ref.quant_act(x, layer.numerics, layer.fp8)
            bad += int((layer.recv.x_rows[sel].view(torch.uint8) != q[t].view(torch.uint8)).any(1).sum())
            got = layer.recv.scale_rows[sel]
            bad += int((got != sc[t]).reshape(got.shape[0], -1).any(1).sum())
        else:
            bad += int((layer.recv.x_rows[sel] != x[t]).any(1).sum())
    # ordering inside each expert segment: per source, (token, k) ascending; source-major unless interleaved
    key = src[rows_idx]
    same_e = tile_e[1:] == tile_e[:-1]
    if layer.interleave:
        order = torch.argsort(tile_e * world + s_of, stable=True)
        ke, ks, kk = tile_e[order], s_of[order], key[order]
        same = (ke[1:] == ke[:-1]) & (ks[1:] == ks[:-1])
        bad += int(((kk[1:] <= kk[:-1]) & same).sum())
    else:
        bad += int(((key[1:] <= key[:-1]) & same_e).sum())
    if layer.s1 is not None:  # fused stage1: per-tile expected counts and the final TILE_READY values
        n_t = n_rows // BM
        per_tile = valid.view(-1, BM).sum(1).int() if n_t else valid.int()
        tr = layer.plan.tile_rows
        ready = layer.s1.tile_ready[int(layer.sync.epoch.item()) & 1]
        res["tile_rows_ok"] = bool(torch.equal(tr[:n_t], per_tile)) and not bool(tr[n_t:].any())
        res["tile_ready_ok"] = bool(torch.equal(ready, tr))
        bad += (not res["tile_rows_ok"]) + (not res["tile_ready_ok"])
    res["row_errors"] = bad
    res["stages_ok"] = res["plan_counts_ok"] and bad == 0 and res["rows_received"] == expect_rows
    # Collective: keep every rank out of its next forward until all ranks have checked. The next call's count
    # exchange writes into peers' count_mat as soon as it starts, so a fast peer could otherwise overwrite the
    # count_mat this rank is still comparing (seen as plan_counts_ok False with row_errors 0, then the peers'
    # next forward timing out on this rank's scatter flag).
    layer.ctx.barrier()
    return res


def compare(layer, out, rr, ids):
    """Output and combine payload vs the reference."""
    T, K = ids.shape
    payload = layer.combine_buf[: T * K].view(T, K, -1)
    if layer.combine_scale is not None:
        payload = ref.dequant_fp8_groups(payload, layer.combine_scale[: T * K].view(T, K, -1))
    m = ids >= 0
    pay_ref = rr.payload.to(payload.dtype)
    return {
        "out_rel_l2": ref.rel_l2(out, rr.out),
        "out_bitexact": bool(torch.equal(out, rr.out.to(out.dtype))),
        "payload_rel_l2": ref.rel_l2(payload[m], pay_ref[m]),
        "payload_bitexact": bool(torch.equal(payload[m], pay_ref[m])),
    }


def reference(layer, x, w, ids, mode, cache):
    if mode == "dist":
        if layer.payload != "bf16":
            raise NotImplementedError("--ref dist models a bf16 payload only; use --ref local")
        return ref.reference_distributed(x, w, ids, layer.shape, layer.weights, layer.numerics)
    return ref.reference_local(x, w, ids, layer.shape, layer.numerics, cache=cache, payload=layer.payload)


# --------------------------------------------------------------------------- driver


def time_stages(layer, x, w, ids, iters):
    events = {}
    for _ in range(iters):
        layer.forward(x, w, ids, events=events)
    torch.cuda.synchronize()
    layer.sync.check()
    out = {}
    for name, ev in events.items():
        ts = sorted(s.elapsed_time(e) for s, e in ev[1:] or ev)
        out[name] = ts[len(ts) // 2]
    return out


def run_graph(layer, shape, tokens, route, numerics_tol, replays, seed, ref_mode, cache):
    """Capture one call, replay with rotating routings; check every replay against the reference."""
    rank, world, device = layer.rank, layer.world, layer.ctx.get_device()
    T = tokens[rank]
    sets = [make_inputs(T, rank, world, shape, route, seed=seed + 101 * i, device=device) for i in range(3)]
    refs = [reference(layer, *s, ref_mode, cache).out for s in sets]
    xs, ws, ids_s = (t.clone() for t in sets[0])
    out = torch.empty((T, shape.hidden), dtype=torch.bfloat16, device=device)
    graph = capture_graph(lambda: layer.forward(xs, ws, ids_s, out=out))
    results = {}
    for n in replays:
        fails, worst = 0, 0.0
        t0 = time.perf_counter()
        for i in range(n):
            j = i % len(sets)
            xs.copy_(sets[j][0])
            ws.copy_(sets[j][1])
            ids_s.copy_(sets[j][2])
            graph.replay()
            torch.cuda.synchronize()
            e = ref.rel_l2(out, refs[j])
            worst = max(worst, e)
            fails += e > numerics_tol
        layer.sync.check()
        results[n] = {"fails": fails, "worst_rel_l2": worst, "s": round(time.perf_counter() - t0, 2)}
    # graph-replay timing, no input changes, no host sync between replays
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(20):
        graph.replay()
    e.record()
    torch.cuda.synchronize()
    layer.sync.check()
    results["replay_ms"] = s.elapsed_time(e) / 20
    return results


# vs the reference with the same numerics. a8w4 requantizes h from fp32 like the reference (fp8/w4 go through a bf16
# scratch h, ~2^-9 apart), so it tracks it closely: measured <= 3e-3 (EP2, SMALL and 1024x256, bf16 or fp8 payload).
TOL = {"bf16": 1e-2, "fp8": 2e-2, "w4": 2e-2, "a8w4": 1e-2}
# fp8 combine payload: the reference models the same quantization, but GEMM2 rows that differ by ~1% (fp8 GEMM1
# path) often round to neighbouring e4m3 steps (6.25% apart), so the payload disagrees by ~2-3% (DSV4 EP8: 2.4e-2).
TOL_FP8_PAYLOAD = 4e-2


def tolerance(numerics: str, payload: str) -> float:
    return TOL_FP8_PAYLOAD if payload == "fp8" and numerics != "a8w4" else TOL[numerics]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shape", default="small", help="small, dsv4, or hidden,inter,experts,topk")
    p.add_argument("--tokens", default="256", help="tokens per rank, or a comma list (one per rank)")
    p.add_argument("--route", default="uniform", help=f"one of {ROUTES} or 'all'")
    p.add_argument("--numerics", default="bf16", help="bf16, fp8, w4, a8w4 (comma list) or 'all'")
    p.add_argument("--gemm", choices=("torch", "triton"), default="torch")
    p.add_argument("--capturable", action="store_true", help="torch GEMM without host sync (small shapes)")
    p.add_argument("--replays", default="", help="comma list of graph replay counts, e.g. 1,2,1000")
    p.add_argument("--iters", type=int, default=5, help="timed eager calls per config")
    p.add_argument("--dispatch-programs", type=int, default=16)
    p.add_argument("--no-interleave", action="store_true", help="source-major rows inside expert segments")
    p.add_argument("--payload", choices=("bf16", "fp8"), default="bf16", help="combine payload (GEMM2 output)")
    p.add_argument("--stage1", choices=("separate", "fused"), default="separate", help="A1 stages or fused A2 stage1")
    p.add_argument("--producers", default="64", help="fused stage1: producer programs P (comma list sweeps)")
    p.add_argument("--chunk", type=int, default=64, help="fused stage1: entries per fence + tile-flag publish")
    p.add_argument(
        "--claim",
        choices=("xcd", "global", "xcd-tail"),
        default="global",
        help="fused stage1: GEMM work counter (per-XCD, global, per-XCD with a shared global tail)",
    )
    p.add_argument(
        "--s1-role", choices=("ticket", "pid", "packed"), default="ticket", help="fused stage1: producer roles"
    )
    p.add_argument("--s1-head", type=int, default=32, help="fused stage1: entries per producer unit in round one")
    p.add_argument("--tail-rounds", type=int, default=2, help="fused stage1, --claim xcd-tail: rounds in the tail")
    p.add_argument("--s1-rows", type=int, default=0, help="fused stage1: rows per copy block (0: auto)")
    p.add_argument("--s1-block-w", type=int, default=0, help="fused stage1: int32 columns per copy block (0: auto)")
    p.add_argument("--fence", choices=("1w", "all"), default="1w", help="fused stage1: fences in one or all waves")
    p.add_argument("--s1-programs", type=int, default=0, help="fused stage1 grid (default: GEMM1 config)")
    p.add_argument("--s1-warps", type=int, default=0, help="fused stage1: num_warps (default: GEMM1 config)")
    p.add_argument("--s1-nonk", type=int, default=0, help="fused stage1: matrix_instr_nonkdim (default: config)")
    p.add_argument("--ref", choices=("local", "dist", "auto"), default="auto")
    p.add_argument("--golden", action="store_true", help="also report rel-L2 vs the fp32 reference (no rounding)")
    p.add_argument("--heap", type=int, default=0, help="heap size in GiB (default: from the shape)")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--timeout-us", type=int, default=120_000_000, help="bound of every device spin")
    p.add_argument("--json", default="", help="write rank 0's results here")
    return p.parse_args()


def main():
    args = parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{local_rank}"))
    if args.shape in SHAPES:
        shape = SHAPES[args.shape]
    else:  # "hidden,inter,experts,topk"
        h_, i_, e_, k_ = (int(v) for v in args.shape.split(","))
        shape = MoEShape(hidden=h_, inter=i_, experts=e_, topk=k_, swiglu_limit=4.0)
    heap = (args.heap or (8 if args.shape == "dsv4" else 1)) << 30
    ctx = iris.iris(heap)
    rank, world, device = ctx.get_rank(), ctx.get_num_ranks(), ctx.get_device()
    tokens = tokens_per_rank(
        world, [int(t) for t in args.tokens.split(",")] if "," in args.tokens else int(args.tokens)
    )
    routes = ROUTES if args.route == "all" else args.route.split(",")
    numerics_list = ("bf16", "fp8", "w4", "a8w4") if args.numerics == "all" else args.numerics.split(",")
    ref_mode = (
        args.ref if args.ref != "auto" else ("dist" if args.shape == "dsv4" and args.payload == "bf16" else "local")
    )
    replays = [int(r) for r in args.replays.split(",") if r]
    report = []
    ok_all = True
    producers = [int(p) for p in args.producers.split(",")] if args.stage1 == "fused" else [0]
    for numerics, n_prod in ((n, p) for n in numerics_list for p in producers):
        log(f"building layer {numerics} stage1 {args.stage1}" + (f" P={n_prod}" if n_prod else ""))
        s1_opts = {
            "producers": n_prod,
            "chunk": args.chunk,
            "claim": {"global": 0, "xcd": 1, "xcd-tail": 2}[args.claim],
            "tail_rounds": args.tail_rounds,
            "head": args.s1_head,
            "role": {"ticket": 0, "pid": 1, "packed": 2}[args.s1_role],
            "programs": args.s1_programs,
            "rows": args.s1_rows,
            "fence_1w": args.fence == "1w",
            "block_w": args.s1_block_w,
            "gemm_overrides": {
                k: v for k, v in (("num_warps", args.s1_warps), ("matrix_instr_nonkdim", args.s1_nonk)) if v
            },
        }
        layer = A1Layer(
            ctx,
            shape,
            max(tokens),
            numerics,
            args.gemm,
            args.capturable,
            args.dispatch_programs,
            interleave=not args.no_interleave,
            payload=args.payload,
            stage1=args.stage1,
            stage1_opts=s1_opts if args.stage1 == "fused" else None,
            timeout_us=args.timeout_us,
        )
        log("layer ready")
        cache = {}
        for route in routes:
            inputs = all_inputs(shape, world, tokens, route, args.seed, device)
            x, w, ids = inputs[rank]
            log(f"{route}: forward")
            out = layer.forward(x, w, ids)
            torch.cuda.synchronize()
            layer.sync.check()
            row = {"numerics": numerics, "route": route, "rank": rank, "stage1": args.stage1}
            if layer.s1 is not None:
                row["P"] = n_prod
                row["claim"], row["chunk"] = args.claim, args.chunk
                row["copy"] = f"{args.s1_rows}x{args.s1_block_w}/{args.fence}"
                if os.environ.get("A1_STAGE1_TIMING_ONLY"):
                    row["s1_dbg"] = int(os.environ["A1_STAGE1_TIMING_ONLY"])
                row["s1_resources"] = layer.s1.resources
                row["s1_cfg"] = f"w{layer.s1.cfg.num_warps}/k{layer.s1.cfg.matrix_instr_nonkdim}"
            log(f"{route}: stage checks")
            row.update(check_stages(layer, inputs))
            log(f"{route}: reference ({ref_mode})")
            rr = reference(layer, x, w, ids, ref_mode, cache)
            log(f"{route}: timing")
            row.update(compare(layer, out, rr, ids))
            if args.golden:
                gold = ref.reference_local(x, w, ids, shape, "fp32", cache={})
                row["golden_rel_l2"] = ref.rel_l2(out, gold.out)
                row["ref_golden_rel_l2"] = ref.rel_l2(rr.out, gold.out)
                del gold
            row["ok"] = row["stages_ok"] and row["out_rel_l2"] <= tolerance(numerics, args.payload)
            if args.iters:
                row["stage_ms"] = time_stages(layer, x, w, ids, args.iters)
                if layer.s1 is not None and layer.s1.stamps is not None:
                    row["s1_stamps"] = layer.s1.stamp_summary()
            if replays:
                log(f"{route}: graph")
                row["graph"] = run_graph(
                    layer, shape, tokens, route, tolerance(numerics, args.payload), replays, args.seed, ref_mode, cache
                )
                row["ok"] = row["ok"] and all(v["fails"] == 0 for k, v in row["graph"].items() if k != "replay_ms")
            gathered = [None] * world
            dist.all_gather_object(gathered, row)
            ok_all &= all(g["ok"] for g in gathered)
            if rank == 0:
                for g in gathered:
                    print(json.dumps(g), flush=True)
            report.extend(gathered)
        del layer
        ctx.barrier()
    if rank == 0:
        print(f"A1 {'PASS' if ok_all else 'FAIL'}", flush=True)
        if args.json:
            Path(args.json).write_text(json.dumps(report, indent=1))
    ctx.barrier()
    dist.destroy_process_group()
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
