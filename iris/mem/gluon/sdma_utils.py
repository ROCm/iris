# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""SDMA queue operations and packet emitters for Gluon kernels on CDNA."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from iris.device import sdma_utils as _sdma
from iris.device.sdma_utils import (
    POLL_REGMEM_COMMAND_BYTES as POLL_REGMEM_COMMAND_BYTES,
    acquire as acquire,
    acquire_fadd as acquire_fadd,
    bind_sdma_ep as bind_sdma_ep,
    cached_read_index_slot as cached_read_index_slot,
    can_write_up_to as can_write_up_to,
    place_nop_packet as place_nop_packet,
    queue_ctx as queue_ctx,
    queue_ctx_size as queue_ctx_size,
    quiet as quiet,
    submit as submit,
    wrap_into_ring as wrap_into_ring,
)


def __getattr__(name):
    # Iris binds rocm-xio when an SDMA context is created, potentially after this module is imported.
    if name == "sdma_ep":
        return _sdma.sdma_ep
    raise AttributeError(name)


@gluon.jit
def _indices(N: gl.constexpr):
    # Each active lane writes one dword. Redundant lanes and waves are masked by the store.
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    return gl.arange(0, N, layout=layout)


@gluon.jit
def place_copy_packet(queue_ptr_u32, offset_bytes: gl.uint64, size_bytes: gl.uint32, src_ptr_val, dst_ptr_val):
    _sdma.place_copy_packet(queue_ptr_u32, offset_bytes, size_bytes, src_ptr_val, dst_ptr_val, _indices(8))


@gluon.jit
def copy_linear(copy_engine_ctx, to_rank, src, dst, nbytes):
    _sdma.copy_linear(copy_engine_ctx, to_rank, src, dst, nbytes, _indices(8))


@gluon.jit
def place_atomic_packet(
    queue_ptr_u32,
    offset_bytes: gl.uint64,
    dst_ptr_val,
    src_data,
    comp_data,
    OP: gl.constexpr,
    RETURN: gl.constexpr = False,
    IS_64_BIT: gl.constexpr = False,
):
    _sdma.place_atomic_packet(
        queue_ptr_u32, offset_bytes, dst_ptr_val, src_data, comp_data, OP, RETURN, IS_64_BIT, _indices(8)
    )


@gluon.jit
def place_atomic_add_packet(queue_ptr_u32, offset_bytes: gl.uint64, dst_ptr_val, val, IS_64_BIT: gl.constexpr = False):
    """Place an atomic add packet (OP=15, with return)."""
    place_atomic_packet(queue_ptr_u32, offset_bytes, dst_ptr_val, val, 0, 15, True, IS_64_BIT)


@gluon.jit
def place_atomic_cas_packet(
    queue_ptr_u32,
    offset_bytes: gl.uint64,
    dst_ptr_val,
    compare_val,
    swap_val,
):
    """Place an atomic compare-and-swap packet (OP=8, with return)."""
    place_atomic_packet(queue_ptr_u32, offset_bytes, dst_ptr_val, swap_val, compare_val, 8, True)


@gluon.jit
def place_poll_regmem_packet(
    queue_ptr_u32,
    offset_bytes: gl.uint64,
    flag_ptr_val,
    expected_value,
    interval: gl.constexpr = 10,
    retry_count: gl.constexpr = 0xFFF,
):
    _sdma.place_poll_regmem_packet(
        queue_ptr_u32, offset_bytes, flag_ptr_val, expected_value, interval, retry_count, _indices(8)
    )


@gluon.jit
def place_sub_window_copy_packet(
    queue_ptr_u32,
    offset_bytes: gl.uint64,
    src_ptr_val,
    dst_ptr_val,
    tile_width: gl.uint32,
    tile_height: gl.uint32,
    src_buffer_pitch: gl.uint32,
    dst_buffer_pitch: gl.uint32,
    src_x: gl.uint32,
    src_y: gl.uint32,
    dst_x: gl.uint32,
    dst_y: gl.uint32,
):
    _sdma.place_sub_window_copy_packet(
        queue_ptr_u32,
        offset_bytes,
        src_ptr_val,
        dst_ptr_val,
        tile_width,
        tile_height,
        src_buffer_pitch,
        dst_buffer_pitch,
        src_x,
        src_y,
        dst_x,
        dst_y,
        _indices(32),
    )
