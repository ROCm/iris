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
* ``"w4"``: as ``"fp8"`` (per-token fp8 x, hidden requantized per row), but both weights are MXFP4: e2m1
  values with one E8M0 scale per 32 elements along K, quantized with aiter's torch ``per_1x32`` fp4
  quantizer (:func:`quant_mxfp4`, the one aiter's MegaMoEV2 bench uses for its weights).
* ``"a8w4"`` (FlyDSL MegaMoEV2's a8w4): MXFP4 weights as in ``"w4"``; x quantized to fp8 with one E8M0 scale
  per 32 columns (:func:`quant_mxfp8_act`, FlyDSL's prepare quant); the hidden row requantized the same way in
  the GEMM1 epilogue but with FlyDSL's GEMM1 rounding (:func:`quant_mxfp8_h`).

Two implementations: :func:`reference_local` (each rank applies the experts of its own tokens)
and :func:`reference_distributed` (torch all_to_all dispatch, owner-side expert compute,
all_to_all combine: the unfused EP pipeline, also the plan's baseline A0).
"""

from dataclasses import dataclass, field

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .routing import MoEShape

NUMERICS = ("fp32", "bf16", "fp8", "w4", "a8w4")
MX_NUMERICS = ("w4", "a8w4")  # MXFP4 weights
MX_GROUP = 32  # elements per E8M0 scale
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


# --------------------------------------------------------------------------- MX (E8M0 block scale) helpers
#
# E8M0 byte e means 2**(e - 127); e = 0 is 2**-127 (aiter's e8m0_to_f32 and the gfx950 MFMA agree).
# fp4 e2m1 values are packed two per byte, element 2i in the low nibble (aiter's pack_uint4 and tl.dot_scaled).

E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def e8m0_to_f32(e: torch.Tensor) -> torch.Tensor:
    bits = e.view(torch.uint8).to(torch.int32) << 23
    bits = torch.where(bits == 0, torch.full_like(bits, 0x00400000), bits)
    return bits.view(torch.float32)


def _ceil_pow2_e8m0(v: torch.Tensor) -> torch.Tensor:
    """E8M0 of ceil_pow2(v) for v >= 0 (aiter ``_f32_to_e8m0_ceil_impl``)."""
    u = v.float().contiguous().view(torch.int32)
    exp = (u >> 23) & 0xFF
    bump = ((u & 0x7FFFFF) != 0) & (exp < 0xFF)
    return (exp + bump.to(torch.int32)).to(torch.uint8)


def _f32_to_e2m1(x: torch.Tensor) -> torch.Tensor:
    """fp32 -> e2m1 code in the low 4 bits, round to nearest even, saturating at 6.

    Port of aiter ``fp4_utils._f32_to_floatx_unpacked(x, ebits=2, mbits=1)`` (torchao custom_fp_utils).
    """
    x = x.float().contiguous().view(torch.int32)
    sign = x & -2147483648
    x = (x ^ sign).view(torch.float32)
    saturate = x >= 6.0
    denormal = (~saturate) & (x < 1.0)
    normal = ~(saturate | denormal)
    denorm_exp = (127 - 1) + (23 - 1) + 1
    denorm_mask_int = denorm_exp << 23
    denorm_mask_float = torch.tensor(denorm_mask_int, dtype=torch.int32).view(torch.float32).item()
    dx = ((x + denorm_mask_float).view(torch.int32) - denorm_mask_int).to(torch.uint8)
    nx = x.view(torch.int32)
    mant_odd = (nx >> 22) & 1
    nx = nx + (((1 - 127) << 23) + ((1 << 21) - 1)) + mant_odd
    nx = (nx >> 22).to(torch.uint8)
    out = torch.full_like(x, 7, dtype=torch.uint8)
    out = torch.where(denormal, dx, out)
    out = torch.where(normal, nx, out)
    sign_lp = ((sign >> 28) & 0x8).to(torch.uint8)
    return out | sign_lp


@torch.no_grad()
def quant_mxfp4(x: torch.Tensor):
    """aiter ``per_1x32_f4_quant`` (``get_torch_quant(QuantType.per_1x32)``, ``quant_dtype=fp4x2``, RoundUp).

    ``scale = ceil_pow2(amax / 6)`` per 32 elements of the last dim (E8M0), ``q = e2m1_rne(x / scale)``.
    Returns ``(q [..., K // 2] uint8, packed; scale [..., K // 32] uint8 E8M0)``.
    """
    *lead, k = x.shape
    xg = x.reshape(-1, MX_GROUP)
    max_abs = torch.amax(torch.abs(xg.float()), 1)
    e = _ceil_pow2_e8m0(max_abs / 6.0)
    y = _f32_to_e2m1(xg.float() / e8m0_to_f32(e).view(-1, 1)).view(-1)
    q = (y[1::2] << 4) | y[::2]
    return q.view(*lead, k // 2), e.view(*lead, k // MX_GROUP)


def dequant_mxfp4(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Packed e2m1 [..., K // 2] + E8M0 [..., K // 32] -> fp32 [..., K]."""
    lut = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=q.device)
    q = q.view(torch.uint8)
    v = torch.stack((lut[(q & 0xF).long()], lut[(q >> 4).long()]), dim=-1).flatten(-2)
    return (v.unflatten(-1, (-1, MX_GROUP)) * e8m0_to_f32(scale)[..., None]).flatten(-2)


def _mxfp8_from_e8m0(x: torch.Tensor, e: torch.Tensor, dtype):
    """q = fp8_rne(x * 2**(127 - e)) per group (a power-of-two multiply, exact), clamped to the fp8 range."""
    fmax = torch.finfo(dtype).max
    qs = ((254 - e.to(torch.int32)) << 23).view(torch.float32)
    xg = x.float().unflatten(-1, (-1, MX_GROUP))
    return (xg * qs[..., None]).clamp(-fmax, fmax).to(dtype).flatten(-2)


@torch.no_grad()
def quant_mxfp8_act(x: torch.Tensor, dtype: torch.dtype):
    """FlyDSL MegaMoEV2 prepare quant (``mega_moe/quant.py::emit_per_1x32_mx_fp8_group``), 1x32 along the last dim.

    ``e8m0 = ceil_pow2(max(amax, 1e-10) * fp32(1/448))`` (RoundUp), ``q = fp8_rne(x * 2**(127 - e8m0))``.
    Returns ``(q fp8 [..., K], scale [..., K // 32] uint8 E8M0)``.
    """
    fmax = torch.finfo(dtype).max
    amax = x.float().unflatten(-1, (-1, MX_GROUP)).abs().amax(-1).clamp(min=1e-10)
    inv = torch.tensor(1.0 / fmax, dtype=torch.float32, device=x.device)
    e = _ceil_pow2_e8m0(amax * inv).clamp(max=254)
    return _mxfp8_from_e8m0(x, e, dtype), e


@torch.no_grad()
def quant_mxfp8_h(h: torch.Tensor, dtype: torch.dtype):
    """FlyDSL MegaMoEV2 GEMM1 epilogue requant (``mega_moe/gemm_util.py::_e8m0_scale``), 1x32 along the last dim.

    ``e8m0 = max(round_pow2(amax) - 8, 0)`` (amax's exponent rounded to nearest, then 2**8 below it), so the
    scaled values stay below 384 (< 448). Returns ``(q fp8 [..., N], scale [..., N // 32] uint8 E8M0)``.
    """
    amax = h.float().unflatten(-1, (-1, MX_GROUP)).abs().amax(-1).contiguous()
    rounded = (amax.view(torch.int32) + 0x400000) & -8388608
    e = ((rounded >> 23) - 8).clamp(min=0, max=254).to(torch.uint8)
    return _mxfp8_from_e8m0(h, e, dtype), e


def dequant_mxfp8(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return (q.float().unflatten(-1, (-1, MX_GROUP)) * e8m0_to_f32(scale)[..., None]).flatten(-2)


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
    ``w1_scale`` [E, 2I] and ``w2_scale`` [E, H]. For MXFP4 (``w4`` / ``a8w4``), ``w1_q``/``w2_q`` are packed
    e2m1 (uint8 [E, 2I, H // 2] / [E, H, I // 2]) and ``w1_scale``/``w2_scale`` E8M0 (uint8 [E, 2I, H // 32] /
    [E, H, I // 32]); ``mx`` is True.
    """

    w1: torch.Tensor
    w2: torch.Tensor
    w1_q: torch.Tensor | None = None
    w1_scale: torch.Tensor | None = None
    w2_q: torch.Tensor | None = None
    w2_scale: torch.Tensor | None = None
    first_expert: int = 0
    mx: bool = False

    def quantize(self, dtype: torch.dtype) -> "ExpertWeights":
        self.w1_q, self.w1_scale = quant_fp8_rowwise(self.w1, dtype)
        self.w2_q, self.w2_scale = quant_fp8_rowwise(self.w2, dtype)
        return self

    def quantize_mxfp4(self) -> "ExpertWeights":
        """Per expert (bounded temporaries at the DSV4 shape)."""
        qs = [quant_mxfp4(w[i]) for w in (self.w1, self.w2) for i in range(w.shape[0])]
        n = self.w1.shape[0]

        def stack(parts, j, like):
            return torch.stack([p[j] for p in parts]) if parts else like.new_empty((0,), dtype=torch.uint8)

        self.w1_q, self.w1_scale = stack(qs[:n], 0, self.w1), stack(qs[:n], 1, self.w1)
        self.w2_q, self.w2_scale = stack(qs[n:], 0, self.w2), stack(qs[n:], 1, self.w2)
        self.mx = True
        return self

    def w1_deq(self, i: int) -> torch.Tensor:
        """fp32 dequantized w1 of local expert ``i`` (the quantized weights the kernels see)."""
        if self.mx:
            return dequant_mxfp4(self.w1_q[i], self.w1_scale[i])
        return dequant_fp8_rowwise(self.w1_q[i], self.w1_scale[i])

    def w2_deq(self, i: int) -> torch.Tensor:
        if self.mx:
            return dequant_mxfp4(self.w2_q[i], self.w2_scale[i])
        return dequant_fp8_rowwise(self.w2_q[i], self.w2_scale[i])


def make_expert_weights(
    experts, shape: MoEShape, *, seed=WEIGHT_SEED, device=None, fp8=None, numerics=None
) -> ExpertWeights:
    """bf16 weights of the given global experts (a range or list), each from its own generator.

    Quantized copies: ``fp8=<dtype>`` (per-channel fp8), or ``numerics=`` one of :data:`NUMERICS` (``"fp8"``:
    per-channel fp8; ``"w4"`` / ``"a8w4"``: MXFP4; others: none).
    """
    device = torch.device(device if device is not None else "cuda")
    experts = list(experts)
    w1 = torch.empty((len(experts), 2 * shape.inter, shape.hidden), dtype=torch.bfloat16, device=device)
    w2 = torch.empty((len(experts), shape.hidden, shape.inter), dtype=torch.bfloat16, device=device)
    for i, e in enumerate(experts):
        g = torch.Generator(device=device).manual_seed(seed * 100_003 + e)
        w1[i] = torch.randn(w1.shape[1:], dtype=torch.float32, device=device, generator=g).mul_(shape.hidden**-0.25)
        w2[i] = torch.randn(w2.shape[1:], dtype=torch.float32, device=device, generator=g).mul_(shape.inter**-0.25)
    w = ExpertWeights(w1, w2, first_expert=experts[0] if experts else 0)
    if numerics == "fp8" and fp8 is None:
        fp8 = fp8_dtype(device)
    if numerics in MX_NUMERICS:
        w.quantize_mxfp4()
    elif fp8 is not None:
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


def quant_act(rows: torch.Tensor, numerics: str, dtype: torch.dtype):
    """Source-side activation quant of ``numerics`` (what prepare sends): ``(q, scale)``; scale is fp32 [rows]
    (per token) or E8M0 uint8 [rows, H // 32] (``a8w4``)."""
    if numerics == "a8w4":
        return quant_mxfp8_act(rows, dtype)
    return quant_fp8_rowwise(rows, dtype)


def dequant_act(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return dequant_mxfp8(q, scale) if scale.dtype == torch.uint8 else dequant_fp8_rowwise(q, scale)


@torch.no_grad()
def expert_forward(rows, w: ExpertWeights, i: int, shape: MoEShape, numerics: str, row_scale=None):
    """GEMM1 -> SwiGLU -> GEMM2 for the rows of local expert ``i``. Returns fp32 [rows, hidden].

    ``rows`` is bf16 for fp32/bf16 numerics; for fp8/w4/a8w4 it is the fp8 rows with ``row_scale``
    (the dispatched payload), or bf16 rows that get quantized here.
    """
    if numerics in ("fp8",) + MX_NUMERICS:
        f8 = fp8_dtype(rows.device)
        if row_scale is None:
            rows, row_scale = quant_act(rows, numerics, f8)
        a = dequant_act(rows, row_scale)
        g1 = a @ w.w1_deq(i).T
        h = swiglu(g1, shape.inter, shape.swiglu_limit)
        if numerics == "a8w4":
            h = dequant_mxfp8(*quant_mxfp8_h(h, f8))
        else:
            h = dequant_fp8_rowwise(*quant_fp8_rowwise(h, f8))
        return h @ w.w2_deq(i).T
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
    flat = ids.reshape(-1).long()
    for e in torch.unique(flat[flat >= 0]).tolist():
        pos = torch.nonzero(flat == e).squeeze(1)
        t, k = pos // topk, pos % topk
        w = cache.get(e) if cache is not None else None
        if w is None:
            w = make_expert_weights([e], shape, seed=seed, device=x.device, numerics=numerics)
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
       (fp8 rows + per-token or per-1x32 scales for fp8 / w4 / a8w4, quantized once at the source),
       their local expert id and routing weight.
    2. Each rank runs its local experts over the received rows (``rank_weights`` from
       :func:`make_rank_weights` with ``numerics=``, already quantized) and weights the outputs.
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
    if numerics in ("fp8",) + MX_NUMERICS:
        xq, xs = quant_act(x, numerics, fp8_dtype(device))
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
