# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""
Combine (plan §5.4): scatter-done barrier, then the K-way fp32 reduce.

* :func:`notify_scatter_done` runs after GEMM2's scatter (a separate kernel, so it covers every program of
  the GEMM2 launch): L2 write-back fence, then ``scatter_flag[rank] = epoch`` on every rank.
* :func:`combine` waits until every peer raised ``scatter_flag`` for this epoch, then
  ``out[t] = sum_k combine_buf[t * K + k]`` over the slots with ``ids[t, k] >= 0``, in fp32 and slot order
  (bit-identical to ``common.reference.combine_payload``), stored bf16.
"""

import torch
import triton
import triton.language as tl

SITE_SCATTER = 3


@triton.jit
def _combine_kernel(
    buf_ptr,
    scale_ptr,
    ids_ptr,
    out_ptr,
    T,
    H,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
    PAYLOAD_FP8: tl.constexpr,
    PGROUP: tl.constexpr,
):
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    tm = t < T
    hm = h < H
    t64 = t.to(tl.int64)
    acc = tl.zeros((BLOCK_T, BLOCK_H), dtype=tl.float32)
    for k in tl.static_range(K):
        valid = tl.load(ids_ptr + t64 * K + k, mask=tm, other=-1) >= 0
        v = tl.load(buf_ptr + (t64 * K + k)[:, None] * H + h[None, :], mask=valid[:, None] & hm[None, :], other=0.0)
        v = v.to(tl.float32)
        if PAYLOAD_FP8:
            sc = tl.load(
                scale_ptr + (t64 * K + k)[:, None] * (H // PGROUP) + (h // PGROUP)[None, :],
                mask=valid[:, None] & hm[None, :],
                other=0.0,
            )
            v = v * sc
        acc += v
    tl.store(out_ptr + t64[:, None] * H + h[None, :], acc.to(out_ptr.dtype.element_ty), mask=tm[:, None] & hm[None, :])


def notify_scatter_done(sync):
    sync.notify_all(sync.scatter_flag)


def combine(
    sync,
    combine_buf: torch.Tensor,
    ids: torch.Tensor,
    out: torch.Tensor,
    combine_scale: torch.Tensor | None = None,
    block_t: int = 8,
    block_h: int = 512,
):
    """Wait for every peer's scatter, then reduce. ``combine_buf``: [MAX_T * K, H] bf16, or fp8 with
    ``combine_scale`` [MAX_T * K, H // 128] fp32 (dequantized before the sum); ``out``: [T, H]."""
    sync.wait_all(sync.scatter_flag, SITE_SCATTER)
    T, K = ids.shape
    H = out.shape[1]
    if T:
        block_h = min(block_h, triton.next_power_of_2(H))
        grid = (triton.cdiv(T, block_t), triton.cdiv(H, block_h))
        fp8 = combine_buf.dtype == torch.float8_e4m3fn
        scale = combine_scale if fp8 else combine_buf
        _combine_kernel[grid](
            combine_buf,
            scale,
            ids,
            out,
            T,
            H,
            K=K,
            BLOCK_T=block_t,
            BLOCK_H=block_h,
            PAYLOAD_FP8=fp8,
            PGROUP=128,
            num_warps=4,
        )
    return out
