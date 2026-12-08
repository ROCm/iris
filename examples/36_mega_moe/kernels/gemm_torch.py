# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""
Torch stand-in for GEMM1 and GEMM2 + scatter with the CONTRACT.md inputs and outputs.

Same math as ``common.reference.expert_forward`` (bf16: fp32 GEMMs, ``h`` rounded to bf16; fp8 F1:
dequantized fp8 GEMMs, ``h`` requantized per row), applied per m-tile segment of the receive buffer.
The weighted GEMM2 rows go to their source with :func:`scatter_rows` (``iris.store``).

Two modes:

* ``capturable=False``: reads ``tile_expert`` / ``num_tiles`` on the host (one sync per GEMM) and runs one
  GEMM per local expert segment. Scales to the DSV4 shape; not graph-capturable.
* ``capturable=True``: no host sync; every local expert runs over all ``MAX_ROWS`` rows and the rows of
  its tiles are selected with ``torch.where``. Cost ~ ``E_loc`` dense GEMMs: small shapes only.
"""

import torch
import triton
import triton.language as tl

import iris

from common.reference import dequant_fp8_rowwise, quant_fp8_rowwise, swiglu


@triton.jit
def _scatter_rows_kernel(
    y_ptr,  # [MAX_ROWS, W] int32 view of the bf16 payload rows
    recv_src,
    num_tiles_ptr,
    combine_buf,  # [MAX_T * K, W] int32 view, symmetric
    heap_bases,
    rank,
    W: tl.constexpr,
    BM: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    n_rows = tl.load(num_tiles_ptr) * BM
    r0 = tl.program_id(0) * ROWS
    for i in range(ROWS):
        r = r0 + i
        code = tl.load(recv_src + r, mask=r < n_rows, other=-1)
        if code >= 0:
            s = code >> 24
            j = (code & 0xFFFFFF).to(tl.int64)  # uniform scalar: s_and, not affected (kernels/src_code.py)
            for c0 in range(0, W, BLOCK_W):
                cols = c0 + tl.arange(0, BLOCK_W)
                cm = cols < W
                v = tl.load(y_ptr + r.to(tl.int64) * W + cols, mask=cm)
                iris.store(combine_buf + j * W + cols, v, rank, s, heap_bases, mask=cm)


def scatter_rows(sync, y: torch.Tensor, recv, plan, combine_buf: torch.Tensor, bm: int, rows: int = 16):
    """Send row ``r`` of ``y`` [MAX_ROWS, H] bf16 to ``combine_buf[j]`` on rank ``s`` (``recv.src[r] = s<<24|j``)."""
    yw = y.view(torch.int32)
    cw = combine_buf.view(torch.int32)
    W = yw.shape[1]
    grid = (triton.cdiv(y.shape[0], rows),)
    _scatter_rows_kernel[grid](
        yw,
        recv.src,
        plan.num_tiles,
        cw,
        sync.heap_bases,
        sync.rank,
        W=W,
        BM=bm,
        ROWS=rows,
        BLOCK_W=min(512, triton.next_power_of_2(W)),
        num_warps=4,
    )


class TorchGemm:
    """GEMM1 / GEMM2+scatter stand-in. ``weights``: this rank's ``ExpertWeights`` (logical gate|up layout)."""

    def __init__(self, weights, shape, numerics: str, bm: int, max_rows: int, device, capturable: bool = False):
        self.w, self.shape, self.numerics, self.bm, self.capturable = weights, shape, numerics, bm, capturable
        self.y = torch.zeros((max_rows, shape.hidden), dtype=torch.bfloat16, device=device)
        if numerics == "fp8":
            self.w1 = [dequant_fp8_rowwise(weights.w1_q[i], weights.w1_scale[i]) for i in range(weights.w1.shape[0])]
            self.w2 = [dequant_fp8_rowwise(weights.w2_q[i], weights.w2_scale[i]) for i in range(weights.w2.shape[0])]
        else:
            self.w1 = [weights.w1[i].float() for i in range(weights.w1.shape[0])]
            self.w2 = [weights.w2[i].float() for i in range(weights.w2.shape[0])]

    # ------------------------------------------------------------------ segments
    def _segments(self, plan):
        """Host-side list of (local expert, first row, end row) of the valid tiles."""
        n = int(plan.num_tiles.item())
        te = plan.tile_expert[:n].tolist()
        segs, t = [], 0
        while t < n:
            u = t
            while u < n and te[u] == te[t]:
                u += 1
            segs.append((te[t], t * self.bm, u * self.bm))
            t = u
        return segs

    def _apply(self, plan, fn, out_rows, n_rows):
        """``out_rows[a:b] = fn(e, a, b)`` per expert segment (eager) or masked over all rows (capturable)."""
        if not self.capturable:
            for e, a, b in self._segments(plan):
                fn(e, a, b, out_rows)
            return
        row_e = plan.tile_expert.repeat_interleave(self.bm)[:n_rows]
        for e in range(len(self.w1)):
            fn(e, 0, n_rows, out_rows, mask=row_e == e)

    # ------------------------------------------------------------------ GEMM1
    def gemm1(self, recv, plan, h: torch.Tensor, h_scale: torch.Tensor | None):
        I, limit = self.shape.inter, self.shape.swiglu_limit
        fp8 = self.numerics == "fp8"

        def fn(e, a, b, out, mask=None):
            if fp8:
                rows = dequant_fp8_rowwise(recv.x_fp8[a:b], recv.scale[a:b])
            else:
                rows = recv.x_bf16[a:b].float()
            hh = swiglu(rows @ self.w1[e].T, I, limit)
            if fp8:
                q, s = quant_fp8_rowwise(hh, h.dtype)
                if mask is None:
                    h[a:b], h_scale[a:b] = q, s
                else:
                    h[a:b] = torch.where(mask[:, None], q.view(torch.uint8), h[a:b].view(torch.uint8)).view(h.dtype)
                    h_scale[a:b] = torch.where(mask, s, h_scale[a:b])
            else:
                hb = hh.to(torch.bfloat16)
                h[a:b] = hb if mask is None else torch.where(mask[:, None], hb, h[a:b])

        self._apply(plan, fn, h, h.shape[0])

    # ------------------------------------------------------------------ GEMM2 + scatter
    def gemm2_scatter(self, sync, recv, plan, h, h_scale, combine_buf):
        fp8 = self.numerics == "fp8"
        y = self.y

        def fn(e, a, b, out, mask=None):
            hh = dequant_fp8_rowwise(h[a:b], h_scale[a:b]) if fp8 else h[a:b].float()
            yy = ((hh @ self.w2[e].T) * recv.weight[a:b, None]).to(torch.bfloat16)
            y[a:b] = yy if mask is None else torch.where(mask[:, None], yy, y[a:b])

        self._apply(plan, fn, y, y.shape[0])
        scatter_rows(sync, y, recv, plan, combine_buf, self.bm)
