# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""SDMA queue operations and packet emitters for Gluon kernels on CDNA."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from iris.device import sdma_utils as _sdma
from iris.mem.utils import wait_cnt
from iris.device.sdma_utils import (
    POLL_REGMEM_COMMAND_BYTES as POLL_REGMEM_COMMAND_BYTES,
    bind_sdma_ep as bind_sdma_ep,
    cached_read_index_slot as cached_read_index_slot,
    queue_ctx as queue_ctx,
    queue_ctx_size as queue_ctx_size,
    wrap_into_ring as wrap_into_ring,
)


def __getattr__(name):
    # Iris binds rocm-xio when an SDMA context is created, potentially after this module is imported.
    if name == "sdma_ep":
        return _sdma.sdma_ep
    raise AttributeError(name)


@gluon.jit
def _threads():
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    return gl.arange(0, 64 * gl.num_warps(), layout=layout)


@gluon.jit
def wave_id():
    """One queue index per wave, replicated across the wave's 64 lanes."""
    return _threads() // 64


@gluon.jit
def lane_id():
    """Lane index within each CDNA wave, in the same layout as wave_id()."""
    return _threads() % 64


@gluon.jit
def _per_lane(ptr):
    # Give even scalar pointers a distributed shape so the mask selects lane 0
    # of each wave. Scalar stores and atomics select a single thread per CTA.
    return ptr + lane_id() * 0


@gluon.jit
def _broadcast(value):
    # Read lane zero without reducing across waves or using shared memory.
    lo = gl.inline_asm_elementwise("v_readfirstlane_b32 $0, $1", "=s,v", [value.to(gl.uint32)], gl.uint32, True, 1)
    hi = gl.inline_asm_elementwise(
        "v_readfirstlane_b32 $0, $1", "=s,v", [(value >> 32).to(gl.uint32)], gl.uint32, True, 1
    )
    return (hi.to(gl.uint64) << 32) | lo.to(gl.uint64)


@gluon.jit
def _wait_at_least(ptr, target, needed):
    # A Gluon reduction in a while condition would synchronize the CTA. Keep the
    # polling branch inside the wave. Only the leader reads the uncached pointer.
    seen, _saved = gl.inline_asm_elementwise(
        """
        s_mov_b64 $1, exec
        v_cmp_ne_u32_e64 vcc, 0, $4
        s_and_b64 exec, exec, vcc
        s_cbranch_execz 2f
    1:
        global_load_dwordx2 $0, $2, off sc0 sc1
        s_waitcnt vmcnt(0)
        v_cmp_lt_u64_e64 vcc, $0, $3
        s_cbranch_vccnz 1b
    2:
        s_mov_b64 exec, $1
        """,
        "=&v,=&s,v,v,v,~{vcc},~{memory},~{scc}",
        [ptr.to(gl.uint64), gl.cast(target, gl.uint64), needed.to(gl.int32)],
        (gl.uint64, gl.uint64),
        False,
        1,
    )
    return seen


@gluon.jit
def can_write_up_to(rptr, up_to_index, cached_rptr):
    """Check queue space once per wave, refreshing the cached read index if needed."""
    leader = lane_id() == 0
    cached = gl.load(_per_lane(cached_rptr), mask=leader, other=0)
    refresh = leader & ((up_to_index - cached) >= _sdma.sdma_ep.SDMA_QUEUE_SIZE)
    seen = gl.load(_per_lane(rptr), mask=refresh, other=cached, cache_modifier=".cv", volatile=True)
    gl.store(_per_lane(cached_rptr), seen, mask=refresh)
    return (up_to_index - _broadcast(seen)) < _sdma.sdma_ep.SDMA_QUEUE_SIZE


@gluon.jit
def acquire(read_ptr, cached_write_ptr, command_in_bytes, cached_rptr):
    """Reserve with compare-and-swap in lane zero, retrying independently in each wave."""
    leader = lane_id() == 0
    # A scalar atomic_cas broadcasts through LDS and introduces a CTA barrier.
    # The hardware CAS takes four contiguous VGPRs: new value followed by expected.
    # v[4:5] holds the cached read index, v[6:7] the number of outstanding bytes.
    base, seen, _saved = gl.inline_asm_elementwise(
        """
        s_mov_b64 $2, exec
        v_cmp_ne_u32_e64 vcc, 0, $8
        s_and_b64 exec, exec, vcc
        s_cbranch_execz 3f
        global_load_dwordx2 v[4:5], $5, off
    1:
        global_load_dwordx2 v[2:3], $3, off sc0 sc1
        s_waitcnt vmcnt(0)
        v_add_co_u32 v0, vcc, v2, $6
        v_addc_co_u32 v1, vcc, 0, v3, vcc
        v_sub_co_u32 v6, vcc, v0, v4
        v_subb_co_u32 v7, vcc, v1, v5, vcc
        v_cmp_lt_u64_e64 vcc, v[6:7], $7
        s_cbranch_vccnz 2f
        global_load_dwordx2 v[4:5], $4, off sc0 sc1
        s_branch 1b
    2:
        global_atomic_cmpswap_x2 $0, $3, v[0:3], off sc0
        s_waitcnt vmcnt(0)
        v_cmp_ne_u64_e64 vcc, $0, v[2:3]
        s_cbranch_vccnz 1b
        v_mov_b64 $1, v[4:5]
    3:
        s_mov_b64 exec, $2
        """,
        "=&v,=&v,=&s,v,v,v,v,v,v,~{v0},~{v1},~{v2},~{v3},~{v4},~{v5},~{v6},~{v7},~{vcc},~{memory},~{scc}",
        [
            cached_write_ptr.to(gl.uint64),
            read_ptr.to(gl.uint64),
            cached_rptr.to(gl.uint64),
            gl.cast(command_in_bytes, gl.uint32),
            gl.cast(_sdma.sdma_ep.SDMA_QUEUE_SIZE, gl.uint64),
            leader.to(gl.int32),
        ],
        (gl.uint64, gl.uint64, gl.uint64),
        False,
        1,
    )
    gl.store(_per_lane(cached_rptr), seen, mask=leader)
    return _broadcast(base)


@gluon.jit
def acquire_fadd(read_ptr, cached_write_ptr, command_in_bytes, cached_rptr):
    """Reserve one byte range per wave and broadcast its base to all lanes."""
    leader = lane_id() == 0
    base = gl.atomic_add(_per_lane(cached_write_ptr), command_in_bytes, mask=leader, sem="relaxed", scope="gpu")
    base = _broadcast(base)
    end = base + command_in_bytes
    cached = gl.load(_per_lane(cached_rptr), mask=leader, other=0)
    refresh = leader & ((end - cached) >= _sdma.sdma_ep.SDMA_QUEUE_SIZE)
    seen = _wait_at_least(read_ptr, end - _sdma.sdma_ep.SDMA_QUEUE_SIZE + 1, refresh)
    gl.store(_per_lane(cached_rptr), seen, mask=refresh)
    return base


@gluon.jit
def submit(write_ptr, doorbell_ptr, committed_write_ptr, base, pending_wptr):
    """Publish one reservation per wave in queue order. Call with all lanes converged."""
    leader = lane_id() == 0
    _wait_at_least(committed_write_ptr, base, leader)
    wait_cnt()
    gl.store(_per_lane(write_ptr), pending_wptr, mask=leader, cache_modifier=".wt")
    wait_cnt()
    gl.store(_per_lane(doorbell_ptr), pending_wptr, mask=leader, cache_modifier=".wt")
    wait_cnt()
    gl.store(_per_lane(committed_write_ptr), pending_wptr, mask=leader, cache_modifier=".wt")


@gluon.jit
def quiet(read_ptr, cached_write_ptr):
    target = gl.load(cached_write_ptr, cache_modifier=".cv", volatile=True)
    _wait_at_least(read_ptr, target, lane_id() == 0)


@gluon.jit
def place_nop_packet(queue_ptr_u32, offset_bytes, padding_bytes):
    """Write one NOP per wave with a program-uniform padding length."""
    count = gl.cast(padding_bytes // 4, gl.int32)
    for start in range(0, count, 64):
        index = start + lane_id()
        word = gl.where(index == 0, ((count - 1) & 0xFFFF) << 16, 0)
        gl.store(queue_ptr_u32 + _sdma._ring_dword(offset_bytes, index), word, mask=index < count, cache_modifier=".wt")


@gluon.jit
def place_copy_packet(queue_ptr_u32, offset_bytes: gl.uint64, size_bytes: gl.uint32, src_ptr_val, dst_ptr_val):
    _sdma.place_copy_packet(queue_ptr_u32, offset_bytes, size_bytes, src_ptr_val, dst_ptr_val, lane_id())


@gluon.jit
def copy_linear(copy_engine_ctx, to_rank, src, dst, nbytes):
    handle = queue_ctx(copy_engine_ctx, to_rank)
    ring = gl.load(handle).to(gl.pointer_type(gl.uint32))
    read = gl.load(handle + 1).to(gl.pointer_type(gl.uint64))
    write = gl.load(handle + 2).to(gl.pointer_type(gl.uint64))
    bell = gl.load(handle + 3).to(gl.pointer_type(gl.uint64))
    reserved = gl.load(handle + 4).to(gl.pointer_type(gl.uint64))
    committed = gl.load(handle + 5).to(gl.pointer_type(gl.uint64))
    size = _sdma.sdma_ep.COPY_LINEAR_COMMAND_BYTES
    base = acquire_fadd(read, reserved, size, cached_read_index_slot(handle))
    place_copy_packet(ring, base, nbytes, src, dst)
    submit(write, bell, committed, base, base + size)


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
        queue_ptr_u32, offset_bytes, dst_ptr_val, src_data, comp_data, OP, RETURN, IS_64_BIT, lane_id()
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
        queue_ptr_u32, offset_bytes, flag_ptr_val, expected_value, interval, retry_count, lane_id()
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
        lane_id(),
    )
