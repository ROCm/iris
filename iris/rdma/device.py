# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Transport-neutral device functions for ``engines=("rdma",)``.

Pointers are symmetric-heap pointers in this rank's address space, as with
``iris.put``; ``heap_bases`` is ``ctx.get_heap_bases()``. ``rdma_ctx`` is the
backend's device context (for RCCL GIN, ``ctx.rdma.device_context(dc)``) and
``BACKEND`` its constexpr id (``ctx.rdma.BACKEND_ID``), which picks the
implementation at compile time: a kernel links only its own backend, and must
be launched with ``extern_libs=ctx.rdma.extern_libs()``.

Every function here is a *program-wide* operation: all threads of the program
must reach it in program-uniform control flow (branching on ``tl.program_id``
is fine, on a per-lane value is not).

Completion: ``put_signal`` adds ``value`` to signal ``signal`` on ``to_rank``, and
``wait_signal`` blocks until the local signal is at least ``least`` -- an
*absolute* value, not a count past the last wait. A caller that waits
repeatedly keeps its own running target (or reads a baseline first with
``ctx.rdma.read_signals``). Where the NIC cannot complete the RDMA atomic a
signal is, ``put`` followed by ``put_value`` into a flag the receiver polls
does the same job with plain writes.
"""

import triton
import triton.language as tl

from iris.experimental import rccl_gin  # loads nothing until a kernel is compiled

RCCL_GIN = tl.constexpr(1)


@triton.jit
def _offset(ptr, from_rank, heap_bases):
    return tl.cast(ptr, tl.int64) - tl.load(heap_bases + from_rank)


@triton.jit
def put_signal(
    from_ptr, to_ptr, nbytes, from_rank, to_rank, heap_bases, rdma_ctx, context, signal, value, BACKEND: tl.constexpr
):
    """Write ``nbytes`` from ``from_ptr`` here to ``to_ptr``'s counterpart on
    ``to_rank``, then add ``value`` to ``signal`` there. Observing the signal
    guarantees this put's data is visible, and nothing about any other put."""
    tl.static_assert(BACKEND == RCCL_GIN, "unknown RDMA backend id")
    if BACKEND == RCCL_GIN:
        comm = tl.load(rdma_ctx)
        win = tl.load(rdma_ctx + 1)
        rccl_gin.put_signal(
            comm,
            context,
            to_rank,
            win,
            _offset(to_ptr, from_rank, heap_bases),
            win,
            _offset(from_ptr, from_rank, heap_bases),
            nbytes,
            signal,
            value,
        )


@triton.jit
def put(from_ptr, to_ptr, nbytes, from_rank, to_rank, heap_bases, rdma_ctx, context, BACKEND: tl.constexpr):
    """``put_signal`` without the signal."""
    tl.static_assert(BACKEND == RCCL_GIN, "unknown RDMA backend id")
    if BACKEND == RCCL_GIN:
        comm = tl.load(rdma_ctx)
        win = tl.load(rdma_ctx + 1)
        rccl_gin.put(
            comm,
            context,
            to_rank,
            win,
            _offset(to_ptr, from_rank, heap_bases),
            win,
            _offset(from_ptr, from_rank, heap_bases),
            nbytes,
        )


@triton.jit
def put_tile(
    from_ptr,
    to_ptr,
    width_bytes,
    height,
    src_pitch,
    dst_pitch,
    elem_size,
    from_rank,
    to_rank,
    heap_bases,
    rdma_ctx,
    context,
    counter,
    BACKEND: tl.constexpr,
):
    """2D strided ``put``: ``height`` rows of ``width_bytes``, ``src_pitch`` bytes
    apart from ``from_ptr`` here, ``dst_pitch`` bytes apart at ``to_ptr``'s
    counterpart on ``to_rank``, in elements of ``elem_size`` bytes (which must
    divide the width and both pitches). No signal; see ``put_tile_signal``.

    ``counter``: a local completion counter of the device comm, incremented
    once the source tile has been read so it may be rewritten (see
    ``wait_counter``), or -1 for none."""
    tl.static_assert(BACKEND == RCCL_GIN, "unknown RDMA backend id")
    if BACKEND == RCCL_GIN:
        comm = tl.load(rdma_ctx)
        win = tl.load(rdma_ctx + 1)
        rccl_gin.put_tile(
            comm,
            context,
            to_rank,
            win,
            _offset(to_ptr, from_rank, heap_bases),
            dst_pitch,
            win,
            _offset(from_ptr, from_rank, heap_bases),
            src_pitch,
            width_bytes,
            height,
            elem_size,
            counter,
        )


@triton.jit
def put_value(to_ptr, value, from_rank, to_rank, heap_bases, rdma_ctx, context, BACKEND: tl.constexpr):
    """Write the int64 ``value`` to ``to_ptr``'s counterpart on ``to_rank``,
    with no signal. After a ``put`` on the same context it lands after that
    put's data, provided the backend registers memory with strict ordering
    (RCCL GIN: ``NCCL_IB_PCI_RELAXED_ORDERING=0``), so the receiver can poll it
    as a completion flag. For platforms where a signal's RDMA atomic cannot
    target GPU memory; see the backend's ``flag_completion_problem()``."""
    tl.static_assert(BACKEND == RCCL_GIN, "unknown RDMA backend id")
    if BACKEND == RCCL_GIN:
        comm = tl.load(rdma_ctx)
        win = tl.load(rdma_ctx + 1)
        rccl_gin.put_value(comm, context, to_rank, win, _offset(to_ptr, from_rank, heap_bases), value)


@triton.jit
def wait_signal(rdma_ctx, context, signal, least, BACKEND: tl.constexpr):
    """Block until local ``signal`` >= ``least`` (absolute); acquire for the
    whole program, so data carried by the puts that raised it is visible."""
    tl.static_assert(BACKEND == RCCL_GIN, "unknown RDMA backend id")
    if BACKEND == RCCL_GIN:
        rccl_gin.wait_signal(tl.load(rdma_ctx), context, signal, least)


@triton.jit
def flush(rdma_ctx, context, BACKEND: tl.constexpr):
    """Wait until every put this program issued on ``context`` has left its
    source buffer, so the buffer may be reused. Remote visibility is the
    signal's job. With RCCL GIN's default (fallback) build this is safe in the
    kernel that issued the puts; see iris/csrc/rccl_gin/build.sh STORE_B128."""
    tl.static_assert(BACKEND == RCCL_GIN, "unknown RDMA backend id")
    if BACKEND == RCCL_GIN:
        rccl_gin.flush(tl.load(rdma_ctx), context)


@triton.jit
def put_tile_signal(
    from_ptr,
    to_ptr,
    width_bytes,
    height,
    src_pitch,
    dst_pitch,
    elem_size,
    from_rank,
    to_rank,
    heap_bases,
    rdma_ctx,
    context,
    signal_ptr,
    counter,
    BACKEND: tl.constexpr,
):
    """``put_tile``, then add 1 to the heap flag at ``signal_ptr``'s
    counterpart on ``to_rank`` once the tile has landed there. Unlike
    ``put_signal``'s signal ids, the flag is ordinary heap memory the receiver
    polls with loads; observing it guarantees this tile's data is visible.
    ``counter`` as for ``put_tile``."""
    tl.static_assert(BACKEND == RCCL_GIN, "unknown RDMA backend id")
    if BACKEND == RCCL_GIN:
        comm = tl.load(rdma_ctx)
        win = tl.load(rdma_ctx + 1)
        rccl_gin.put_tile_signal(
            comm,
            context,
            to_rank,
            win,
            _offset(to_ptr, from_rank, heap_bases),
            dst_pitch,
            win,
            _offset(from_ptr, from_rank, heap_bases),
            src_pitch,
            width_bytes,
            height,
            elem_size,
            win,
            _offset(signal_ptr, from_rank, heap_bases),
            counter,
        )


@triton.jit
def wait_counter(rdma_ctx, context, counter, least, BACKEND: tl.constexpr):
    """Block until local completion counter ``counter`` >= ``least`` (absolute):
    every ``put_tile`` / ``put_tile_signal`` that incremented it has read its
    source, which may then be rewritten."""
    tl.static_assert(BACKEND == RCCL_GIN, "unknown RDMA backend id")
    if BACKEND == RCCL_GIN:
        rccl_gin.wait_counter(tl.load(rdma_ctx), context, counter, least)


@triton.jit
def put_rects(
    from_base_ptr,
    to_base_ptr,
    from_rank,
    to_rank,
    heap_bases,
    rdma_ctx,
    context,
    transfer_row_offsets,
    transfer_col_offsets,
    transfer_width_bytes,
    transfer_heights,
    transfer_start,
    transfer_count,
    stride_n_bytes,
    src_pitch,
    dst_pitch,
    elem_size,
    signal,
    signal_ptr,
    counter,
    BACKEND: tl.constexpr,
):
    """Put rectangles ``transfer_start .. +transfer_count`` of a transfer plan from ``from_base_ptr`` here to
    ``to_base_ptr``'s counterpart on ``to_rank`` (the metadata arrays are int32: row and column of each
    rectangle's origin, its width in bytes and its height; its byte offset, ``row * src_pitch + col *
    stride_n_bytes``, is the same on both sides). If ``signal``, add 1 to the heap flag at ``signal_ptr``'s
    counterpart on ``to_rank`` once every rectangle has landed; ``counter`` as for ``put_tile``.

    RCCL GIN with ``ncclGin::putTileLanes`` submits the rectangles in wave-level batches (anvil SDMA: one
    queue reservation and one doorbell per 64), like rocm-xio's put_rects."""
    tl.static_assert(BACKEND == RCCL_GIN, "unknown RDMA backend id")
    if BACKEND == RCCL_GIN:
        comm = tl.load(rdma_ctx)
        win = tl.load(rdma_ctx + 1)
        rccl_gin.put_rects(
            comm,
            context,
            to_rank,
            win,
            _offset(to_base_ptr, from_rank, heap_bases),
            win,
            _offset(from_base_ptr, from_rank, heap_bases),
            tl.cast(transfer_row_offsets, tl.int64),
            tl.cast(transfer_col_offsets, tl.int64),
            tl.cast(transfer_width_bytes, tl.int64),
            tl.cast(transfer_heights, tl.int64),
            transfer_start,
            transfer_count,
            stride_n_bytes,
            src_pitch,
            dst_pitch,
            elem_size,
            signal,
            win,
            _offset(signal_ptr, from_rank, heap_bases),
            counter,
        )
