# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""
Torch golden reference of the EP MoE layer (dispatch -> GEMM1 + SwiGLU -> GEMM2 -> combine).

Semantics follow aiter's MegaMoEV2 and its test reference
(``op_tests/multigpu_tests/test_mega_moe_v2.py::_reference``):

* ``w1[e]`` is ``[2 * inter, hidden]`` with the gate in rows ``[0, inter)`` and up in
  ``[inter, 2 * inter)`` (the logical layout; the kernels' gate/up interleave is a weight
  shuffle, see :func:`interleave_gate_up`). ``w2[e]`` is ``[hidden, inter]``.
* ``h = silu(min(gate, limit)) * clamp(up, -limit, limit)``; ``limit <= 0`` disables the clamp.
* The routing weight multiplies the GEMM2 output row (stage-2 epilogue), the weighted row is
  sent back as the combine payload, and combine sums the ``topk`` slots of a token in fp32.
* Routing weights are taken as given (the caller softmaxes over the selected scores);
  ids < 0 are skipped (contribute zero).
* Weights are generated per expert from a seed, scaled like the aiter bench (``hidden**-0.25``,
  ``inter**-0.25``), so any rank can build any expert.

Numerics (``numerics=``):

* ``"fp32"``: no rounding anywhere; the golden value.
* ``"bf16"``: bf16 x and weights, fp32 accumulate, hidden rounded to bf16 between the GEMMs,
  weighted payload rounded to bf16, fp32 combine, bf16 output. What a bf16 kernel computes.
* ``"fp8"`` (plan scheme F1): x quantized per token, weights per output channel, fp8 GEMMs with
  fp32 accumulate and scales applied in the epilogue, hidden requantized per row to fp8,
  bf16 payload, fp32 combine, bf16 output.

Two implementations: :func:`reference_local` (each rank applies the experts of its own tokens)
and :func:`reference_distributed` (torch all_to_all dispatch, owner-side expert compute,
all_to_all combine: the unfused EP pipeline, also the plan's baseline A0).
"""

from dataclasses import dataclass, field

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .routing import MoEShape

NUMERICS = ("fp32", "bf16", "fp8")
WEIGHT_SEED = 9000  # aiter bench: make_weights seeds 9000 + rank


# --------------------------------------------------------------------------- fp8 helpers


def fp8_dtype(device=None) -> torch.dtype:
    """OCP e4m3fn on gfx950 (and everything else); e4m3fnuz on gfx942."""
    arch = torch.cuda.get_device_properties(device or torch.cuda.current_device()).gcnArchName
    return torch.float8_e4m3fnuz if arch.startswith("gfx942") else torch.float8_e4m3fn


def quant_fp8_rowwise(x: torch.Tensor, dtype: torch.dtype):
    """Per-row (last dim) symmetric fp8 quantization: ``x ~= q * scale[:, None]``. Scale is fp32."""
    fmax = torch.finfo(dtype).max
    amax = x.float().abs().amax(dim=-1).clamp(min=1e-12)
    scale = amax / fmax
    q = (x.float() / scale[..., None]).clamp(-fmax, fmax).to(dtype)
    return q, scale


def quant_fp8_groups(x: torch.Tensor, dtype: torch.dtype, group: int = 128):
    """fp8 with one fp32 scale per ``group`` columns of the last dim (the combine payload format)."""
    fmax = torch.finfo(dtype).max
    xg = x.float().unflatten(-1, (-1, group))
    scale = xg.abs().amax(dim=-1).clamp(min=1e-12) / fmax
    q = (xg / scale[..., None]).clamp(-fmax, fmax).to(dtype)
    return q.flatten(-2), scale


def dequant_fp8_groups(q: torch.Tensor, scale: torch.Tensor, group: int = 128) -> torch.Tensor:
    return (q.float().unflatten(-1, (-1, group)) * scale[..., None]).flatten(-2)


def dequant_fp8_rowwise(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.float() * scale[..., None]


# --------------------------------------------------------------------------- weights


def interleave_gate_up(w1: torch.Tensor, group: int = 16) -> torch.Tensor:
    """Kernel layout of ``w1``: groups of ``group`` gate rows alternate with ``group`` up rows.

    aiter interleaves at the 16-row MFMA lane granularity (``shuffle_weight(..., is_guinterleave=True,
    gate_up=True)``: ``view(E, 2, N0, NLane, ...).permute(0, 2, 1, ...)``), so an N tile holds the
    gate and up rows of the same output columns and SwiGLU stays tile-local.
    """
    *lead, n2, k = w1.shape
    inter = n2 // 2
    if inter % group:
        raise ValueError(f"inter={inter} not a multiple of group={group}")
    w = w1.reshape(*lead, 2, inter // group, group, k).transpose(-4, -3)
    return w.reshape(*lead, n2, k).contiguous()


@dataclass
class ExpertWeights:
    """One rank's (or one expert's) weights. ``w1``: [E, 2I, H], ``w2``: [E, H, I] in bf16.

    For fp8, ``w1_q``/``w2_q`` hold per-output-channel quantized weights with fp32 scales
    ``w1_scale`` [E, 2I] and ``w2_scale`` [E, H].
    """

    w1: torch.Tensor
    w2: torch.Tensor
    w1_q: torch.Tensor | None = None
    w1_scale: torch.Tensor | None = None
    w2_q: torch.Tensor | None = None
    w2_scale: torch.Tensor | None = None
    first_expert: int = 0

    def quantize(self, dtype: torch.dtype) -> "ExpertWeights":
        self.w1_q, self.w1_scale = quant_fp8_rowwise(self.w1, dtype)
        self.w2_q, self.w2_scale = quant_fp8_rowwise(self.w2, dtype)
        return self


def make_expert_weights(experts, shape: MoEShape, *, seed=WEIGHT_SEED, device=None, fp8=None) -> ExpertWeights:
    """bf16 weights of the given global experts (a range or list), each from its own generator."""
    device = torch.device(device if device is not None else "cuda")
    experts = list(experts)
    w1 = torch.empty((len(experts), 2 * shape.inter, shape.hidden), dtype=torch.bfloat16, device=device)
    w2 = torch.empty((len(experts), shape.hidden, shape.inter), dtype=torch.bfloat16, device=device)
    for i, e in enumerate(experts):
        g = torch.Generator(device=device).manual_seed(seed * 100_003 + e)
        w1[i] = torch.randn(w1.shape[1:], dtype=torch.float32, device=device, generator=g).mul_(shape.hidden**-0.25)
        w2[i] = torch.randn(w2.shape[1:], dtype=torch.float32, device=device, generator=g).mul_(shape.inter**-0.25)
    w = ExpertWeights(w1, w2, first_expert=experts[0] if experts else 0)
    if fp8 is not None:
        w.quantize(fp8)
    return w


def make_rank_weights(rank, world, shape: MoEShape, **kw) -> ExpertWeights:
    """Weights of the experts owned by ``rank`` (contiguous: ``rank * L .. (rank + 1) * L``)."""
    L = shape.local_experts(world)
    return make_expert_weights(range(rank * L, (rank + 1) * L), shape, **kw)


# --------------------------------------------------------------------------- one expert


def swiglu(g1: torch.Tensor, inter: int, limit: float) -> torch.Tensor:
    """``g1``: [rows, 2 * inter] fp32, gate first. Matches test_mega_moe_v2.py::_reference."""
    gate, up = g1[:, :inter], g1[:, inter:]
    if limit > 0:
        gate = gate.clamp(max=limit)
        up = up.clamp(-limit, limit)
    return F.silu(gate) * up


@torch.no_grad()
def expert_forward(rows, w: ExpertWeights, i: int, shape: MoEShape, numerics: str, row_scale=None):
    """GEMM1 -> SwiGLU -> GEMM2 for the rows of local expert ``i``. Returns fp32 [rows, hidden].

    ``rows`` is bf16 for fp32/bf16 numerics; for fp8 it is the fp8 rows with ``row_scale``
    (the dispatched payload), or bf16 rows that get quantized here.
    """
    if numerics == "fp8":
        if row_scale is None:
            rows, row_scale = quant_fp8_rowwise(rows, w.w1_q.dtype)
        a = dequant_fp8_rowwise(rows, row_scale)
        g1 = a @ dequant_fp8_rowwise(w.w1_q[i], w.w1_scale[i]).T
        h = swiglu(g1, shape.inter, shape.swiglu_limit)
        h_q, h_scale = quant_fp8_rowwise(h, w.w1_q.dtype)
        h = dequant_fp8_rowwise(h_q, h_scale)
        return h @ dequant_fp8_rowwise(w.w2_q[i], w.w2_scale[i]).T
    g1 = rows.float() @ w.w1[i].float().T
    h = swiglu(g1, shape.inter, shape.swiglu_limit)
    if numerics == "bf16":
        h = h.to(torch.bfloat16).float()
    return h @ w.w2[i].float().T


def _payload_dtype(numerics):
    return torch.float32 if numerics == "fp32" else torch.bfloat16


def _out_dtype(numerics):
    return torch.float32 if numerics == "fp32" else torch.bfloat16


def combine_payload(payload: torch.Tensor, numerics: str) -> torch.Tensor:
    """[tokens, topk, hidden] payload -> [tokens, hidden]: fp32 sum over slots in slot order."""
    out = torch.zeros(payload.shape[0], payload.shape[2], dtype=torch.float32, device=payload.device)
    for k in range(payload.shape[1]):
        out += payload[:, k].float()
    return out.to(_out_dtype(numerics))


@dataclass
class RefResult:
    out: torch.Tensor  # [tokens, hidden]
    payload: torch.Tensor  # [tokens, topk, hidden] weighted GEMM2 rows (zero for skipped slots)
    stats: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- per-rank reference


@torch.no_grad()
def reference_local(
    x, weights, ids, shape: MoEShape, numerics="bf16", *, seed=WEIGHT_SEED, cache=None, payload="bf16"
) -> RefResult:
    """The layer output of one rank's tokens, with no communication.

    Experts are generated on demand (one at a time, so the full DSV4 shape fits) unless ``cache``
    (a dict expert -> ExpertWeights with one expert) is given; pass the same dict across calls
    to reuse them.

    ``payload="fp8"`` models an fp8 combine payload: each weighted GEMM2 row is quantized with one scale per 128
    columns (:func:`quant_fp8_groups`) and dequantized before the sum; ``RefResult.payload`` is then fp32.
    """
    if numerics not in NUMERICS:
        raise ValueError(numerics)
    if payload not in ("bf16", "fp8"):
        raise ValueError(payload)
    tokens, topk = ids.shape
    pay_fp8 = payload == "fp8"
    pdtype = torch.float32 if pay_fp8 else _payload_dtype(numerics)
    payload = torch.zeros((tokens, topk, shape.hidden), dtype=pdtype, device=x.device)
    fp8 = fp8_dtype(x.device) if numerics == "fp8" else None
    flat = ids.reshape(-1).long()
    for e in torch.unique(flat[flat >= 0]).tolist():
        pos = torch.nonzero(flat == e).squeeze(1)
        t, k = pos // topk, pos % topk
        w = cache.get(e) if cache is not None else None
        if w is None:
            w = make_expert_weights([e], shape, seed=seed, device=x.device, fp8=fp8)
            if cache is not None:
                cache[e] = w
        y = expert_forward(x[t], w, 0, shape, numerics) * weights[t, k, None]
        if pay_fp8:
            y = dequant_fp8_groups(*quant_fp8_groups(y, fp8_dtype(x.device)))
        payload[t, k] = y.to(payload.dtype)
    return RefResult(combine_payload(payload, numerics), payload)


# --------------------------------------------------------------------------- distributed reference


def _a2a(send: torch.Tensor, send_counts, recv_counts, group=None) -> torch.Tensor:
    """Variable-size all_to_all of rows; fp8 and other odd dtypes go through a uint8 view."""
    row_shape = send.shape[1:]
    raw = send.dtype.is_floating_point and send.element_size() == 1
    buf = send.view(torch.uint8) if raw else send
    out = buf.new_empty((sum(recv_counts), *row_shape))
    dist.all_to_all_single(out, buf.contiguous(), recv_counts, send_counts, group=group)
    return out.view(send.dtype) if raw else out


@torch.no_grad()
def reference_distributed(
    x, weights, ids, shape: MoEShape, rank_weights: ExpertWeights, numerics="bf16", group=None
) -> RefResult:
    """Unfused EP layer with torch collectives; every rank calls it with its own tokens.

    1. Sort the (token, slot) pairs by destination rank, exchange counts, all_to_all the rows
       (fp8 rows + per-token scale for ``numerics="fp8"``, quantized once at the source),
       their local expert id and routing weight.
    2. Each rank runs its local experts over the received rows (``rank_weights`` from
       :func:`make_rank_weights`, already quantized for fp8) and weights the outputs.
    3. all_to_all the payload rows back, scatter them to their (token, slot) and sum.
    """
    if numerics not in NUMERICS:
        raise ValueError(numerics)
    world = dist.get_world_size(group)
    L = shape.local_experts(world)
    tokens, topk = ids.shape
    device = x.device
    flat = ids.reshape(-1).long()
    valid = torch.nonzero(flat >= 0).squeeze(1)
    dest = flat[valid] // L
    order = torch.sort(dest, stable=True).indices
    pairs = valid[order]  # (token * topk + slot) of each sent row, destination-major
    send_counts_t = torch.bincount(flat[pairs] // L, minlength=world)
    recv_counts_t = torch.empty_like(send_counts_t)
    dist.all_to_all_single(recv_counts_t, send_counts_t, group=group)
    send_counts, recv_counts = send_counts_t.tolist(), recv_counts_t.tolist()

    t_idx = pairs // topk
    if numerics == "fp8":
        xq, xs = quant_fp8_rowwise(x, fp8_dtype(device))
        recv_rows = _a2a(xq[t_idx], send_counts, recv_counts, group)
        recv_scale = _a2a(xs[t_idx], send_counts, recv_counts, group)
    else:
        recv_rows = _a2a(x[t_idx], send_counts, recv_counts, group)
        recv_scale = None
    recv_expert = _a2a(flat[pairs] % L, send_counts, recv_counts, group)
    recv_weight = _a2a(weights.reshape(-1)[pairs].contiguous(), send_counts, recv_counts, group)

    out_rows = torch.empty((recv_rows.shape[0], shape.hidden), dtype=_payload_dtype(numerics), device=device)
    for e in torch.unique(recv_expert).tolist():
        sel = torch.nonzero(recv_expert == e).squeeze(1)
        scale = recv_scale[sel] if recv_scale is not None else None
        y = expert_forward(recv_rows[sel], rank_weights, e, shape, numerics, row_scale=scale)
        out_rows[sel] = (y * recv_weight[sel, None]).to(out_rows.dtype)

    back = _a2a(out_rows, recv_counts, send_counts, group)
    payload = torch.zeros((tokens * topk, shape.hidden), dtype=out_rows.dtype, device=device)
    payload[pairs] = back
    payload = payload.view(tokens, topk, shape.hidden)
    stats = {"send_counts": send_counts, "recv_counts": recv_counts}
    return RefResult(combine_payload(payload, numerics), payload, stats)


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    den = torch.linalg.vector_norm(b)
    return float(torch.linalg.vector_norm(a - b) / den) if den > 0 else float(torch.linalg.vector_norm(a))
