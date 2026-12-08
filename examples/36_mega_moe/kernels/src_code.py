# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""``recv_src`` codec: ``code = src_rank * 2**24 + slot`` (``-1`` on pad rows), see CONTRACT.md.

Decode the slot with :func:`slot_of`, never with ``code & 0xFFFFFF`` inline. The LLVM AMDGPU backend
(Triton's LLVM 0729a74e; gfx90a, gfx942, gfx950) drops the 24-bit mask when the masked value is zero-extended
and multiplied by a constant inside a branch (Triton's masked store): ``zext(x & 0xFFFFFF) * C`` becomes a
``v_mad_u64_u32`` on the raw ``x``. With a nonzero rank in the high bits the store goes far out of bounds.
The mask is done in inline asm so LLVM cannot see through it.
Repro: ``~/sdma-run/mad24_repro/mad24_div.ll``.
"""

import triton
import triton.language as tl

RANK_SHIFT = 24
SLOT_MASK = (1 << RANK_SHIFT) - 1


@triton.jit
def rank_of(code):
    return code >> 24


@triton.jit
def slot_of(code):
    """``code & 0xFFFFFF`` as int32, opaque to LLVM (see module docstring)."""
    return tl.inline_asm_elementwise("v_and_b32 $0, 0xffffff, $1", "=v,v", [code], dtype=tl.int32, is_pure=True, pack=1)


def encode(rank: int, slot):
    return rank * (1 << RANK_SHIFT) + slot
