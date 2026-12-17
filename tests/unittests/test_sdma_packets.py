# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

# SDMA packet emitters, checked by writing packets into an ordinary buffer (not a queue).

import re

import pytest
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

import iris
from iris.device import sdma_utils
from iris.gluon import sdma_utils as gl_sdma

# The packet emitters read constants from rocm-xio, which only iris.iris() binds otherwise.
try:
    sdma_ep = sdma_utils.bind_sdma_ep()
except ImportError:
    sdma_ep = None

pytestmark = pytest.mark.skipif(sdma_ep is None, reason="rocm-xio not installed (pip install iris[sdma])")

SENTINEL = 0x5A5A5A5A
ADDR = 0x00007F12_34567890


def _buffer(n_dw=32):
    return torch.full((n_dw,), SENTINEL, dtype=torch.int32, device="cuda")


def _dwords(buf, n):
    return [v & 0xFFFFFFFF for v in buf[:n].cpu().tolist()]


@triton.jit
def _emit_atomic(buf, addr, src, cmp, OP: tl.constexpr, RETURN: tl.constexpr, IS_64_BIT: tl.constexpr):
    sdma_utils.place_atomic_packet(buf, tl.full((), 0, tl.uint64), addr, src, cmp, OP, RETURN, IS_64_BIT)


# Linux amdgpu vega10_enum.h TC_OP: ATOMIC_{ADD,CMPSWAP}_{RTN_,}{32,64}
@pytest.mark.parametrize(
    "op, ret, is_64_bit, expected",
    [
        (15, True, False, 0x0F),
        (15, True, True, 0x2F),
        (15, False, False, 0x4F),
        (15, False, True, 0x6F),
        (8, True, False, 0x08),
        (8, True, True, 0x28),
        (8, False, False, 0x48),
        (8, False, True, 0x68),
    ],
)
def test_atomic_opcode(op, ret, is_64_bit, expected):
    buf = _buffer()
    src, cmp = 0x00000002_00000003, 0x00000004_00000005
    _emit_atomic[(1,)](buf, ADDR, src, cmp, OP=op, RETURN=ret, IS_64_BIT=is_64_bit)
    hi = (lambda x: x >> 32) if is_64_bit else (lambda x: 0)
    assert _dwords(buf, 7) == [(expected << 25) | 0xA, ADDR & 0xFFFFFFFF, ADDR >> 32, 3, hi(src), 5, hi(cmp)]


# put() through a copy-engine context whose queue, pointers and doorbell are ordinary buffers.
# The last context slot holds the cached HW read index (0, like a fresh Iris context).
def _fake_copy_engine_ctx():
    queue = torch.full((sdma_ep.SDMA_QUEUE_SIZE // 4,), SENTINEL, dtype=torch.int32, device="cuda")
    ptrs = torch.zeros(5, dtype=torch.int64, device="cuda")  # rptr, wptr, doorbell, cached wptr, committed wptr
    ctx = torch.zeros(sdma_utils.queue_ctx_size(), dtype=torch.int64, device="cuda")
    ctx[0] = queue.data_ptr()
    for i in range(5):
        ctx[1 + i] = ptrs.data_ptr() + 8 * i
    return ctx, queue, ptrs


@triton.jit
def _put_1d_kernel(src, dst, n, heap_bases, ctx, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    iris.put(
        src + offsets,
        dst + offsets,
        0,
        0,
        heap_bases,
        mask=offsets < n,
        copy_engine_ctx=ctx,
        use_copy_engine=True,
        contiguous_copy=True,
    )


@triton.jit
def _put_2d_kernel(src, dst, n, heap_bases, ctx, STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    rows = tl.arange(0, BLOCK)[:, None]
    cols = tl.arange(0, BLOCK)[None, :]
    iris.put(
        src + rows * STRIDE + cols,
        dst + rows * STRIDE + cols,
        0,
        0,
        heap_bases,
        mask=(rows < n) & (cols < n),
        copy_engine_ctx=ctx,
        from_row_stride=STRIDE,
        to_row_stride=STRIDE,
        use_copy_engine=True,
        contiguous_copy=True,
        from_base_ptr=src,
        to_base_ptr=dst,
    )


@pytest.mark.parametrize("n", [0, 5])
def test_put_1d_masked(n):
    ctx, queue, ptrs = _fake_copy_engine_ctx()
    src = torch.zeros(64, dtype=torch.float32, device="cuda")
    dst = torch.zeros(64, dtype=torch.float32, device="cuda")
    heap_bases = torch.zeros(1, dtype=torch.int64, device="cuda")
    _put_1d_kernel[(1,)](src, dst, n, heap_bases, ctx, BLOCK=64)
    n_bytes = sdma_ep.COPY_LINEAR_COMMAND_BYTES
    if n == 0:
        # Empty put is a no-op: nothing written, queue pointers and doorbell untouched
        assert _dwords(queue, n_bytes // 4) == [SENTINEL] * (n_bytes // 4)
        assert ptrs.tolist() == [0] * 5
    else:
        assert _dwords(queue, 2) == [1, n * 4 - 1]
        assert ptrs[1:3].tolist() == [n_bytes, n_bytes]


@pytest.mark.parametrize("n", [0, 5])
def test_put_2d_masked(n):
    ctx, queue, ptrs = _fake_copy_engine_ctx()
    src = torch.zeros(64 * 64, dtype=torch.float32, device="cuda")
    dst = torch.zeros(64 * 64, dtype=torch.float32, device="cuda")
    heap_bases = torch.zeros(1, dtype=torch.int64, device="cuda")
    _put_2d_kernel[(1,)](src, dst, n, heap_bases, ctx, STRIDE=64, BLOCK=16)
    n_bytes = sdma_ep.COPY_LINEAR_SUB_WINDOW_COMMAND_BYTES
    if n == 0:
        assert _dwords(queue, n_bytes // 4) == [SENTINEL] * (n_bytes // 4)
        assert ptrs.tolist() == [0] * 5
    else:
        # DW 17-18: rect width (bytes) and height (rows), 1-based
        assert _dwords(queue, 19)[17:] == [n * 4 - 1, n - 1]
        assert ptrs[1:3].tolist() == [n_bytes, n_bytes]


@triton.jit
def _atomic_add_kernel(flag, heap_bases, ctx):
    iris.atomic_add(flag, 5, 0, 0, heap_bases, copy_engine_ctx=ctx, use_copy_engine=True)


@pytest.mark.parametrize("dtype, opcode", [(torch.int32, 0x0F), (torch.int64, 0x2F)])
def test_atomic_add_opcode(dtype, opcode):
    ctx, queue, ptrs = _fake_copy_engine_ctx()
    flag = torch.zeros(1, dtype=dtype, device="cuda")
    heap_bases = torch.zeros(1, dtype=torch.int64, device="cuda")
    _atomic_add_kernel[(1,)](flag, heap_bases, ctx)
    addr = flag.data_ptr()
    assert _dwords(queue, 9) == [(opcode << 25) | 0xA, addr & 0xFFFFFFFF, addr >> 32, 5, 0, 0, 0, 0, SENTINEL]


def _start_queue_at(ptrs, index):
    """Pretend ``index`` bytes were already submitted and consumed: every queue pointer sits at ``index``."""
    ptrs.fill_(index)


def _put_2d(ctx, src, dst, heap_bases):
    _put_2d_kernel[(1,)](src, dst, 5, heap_bases, ctx, STRIDE=64, BLOCK=16)


def _atomic_add(ctx, flag, heap_bases):
    _atomic_add_kernel[(1,)](flag, heap_bases, ctx)


@pytest.mark.parametrize("op", ["atomic_add", "put_2d"])
@pytest.mark.parametrize("dwords_before_end", [1, 2, 7])
def test_command_straddles_ring_end(op, dwords_before_end):
    """A command that crosses the end of the ring continues at its start, without NOP padding."""
    heap_bases = torch.zeros(1, dtype=torch.int64, device="cuda")
    src = torch.zeros(64 * 64, dtype=torch.float32, device="cuda")
    dst = torch.zeros(64 * 64, dtype=torch.float32, device="cuda")
    flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    emit, n_bytes = {
        "atomic_add": (lambda c: _atomic_add(c, flag, heap_bases), sdma_ep.ATOMIC_COMMAND_BYTES),
        "put_2d": (lambda c: _put_2d(c, src, dst, heap_bases), sdma_ep.COPY_LINEAR_SUB_WINDOW_COMMAND_BYTES),
    }[op]
    n_dw = n_bytes // 4

    ctx, queue, ptrs = _fake_copy_engine_ctx()
    emit(ctx)
    expected = _dwords(queue, n_dw)

    # Third lap around the ring, ``dwords_before_end`` dwords before its end
    start = 3 * sdma_ep.SDMA_QUEUE_SIZE - 4 * dwords_before_end
    ctx, queue, ptrs = _fake_copy_engine_ctx()
    _start_queue_at(ptrs, start)
    emit(ctx)
    tail = [v & 0xFFFFFFFF for v in queue[-dwords_before_end - 1 :].cpu().tolist()]
    assert tail == [SENTINEL] + expected[:dwords_before_end]
    assert _dwords(queue, n_dw - dwords_before_end + 1) == expected[dwords_before_end:] + [SENTINEL]
    # wptr, doorbell, cached wptr and committed wptr all advance by exactly the command
    assert ptrs[1:].tolist() == [start + n_bytes] * 4


def test_reservation_refreshes_cached_read_index():
    """The HW read pointer is read only when the cached read index says the ring is full."""
    heap_bases = torch.zeros(1, dtype=torch.int64, device="cuda")
    flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    start = 2 * sdma_ep.SDMA_QUEUE_SIZE
    cached = sdma_utils.queue_ctx_size() - 1

    # Cached index 0 is more than a ring behind: refreshed from the HW read pointer
    ctx, queue, ptrs = _fake_copy_engine_ctx()
    _start_queue_at(ptrs, start)
    _atomic_add(ctx, flag, heap_bases)
    assert ctx[cached].item() == start

    # Cached index within a ring of the reservation: kept, the HW read pointer is not consulted
    ctx, queue, ptrs = _fake_copy_engine_ctx()
    _start_queue_at(ptrs, start)
    ctx[cached] = start - 64
    _atomic_add(ctx, flag, heap_bases)
    assert ctx[cached].item() == start - 64


@triton.jit
def _emit_copy(buf, size, src, dst):
    sdma_utils.place_copy_packet(buf, tl.full((), 0, tl.uint64), size, src, dst)


@triton.jit
def _emit_poll(buf, flag, expected):
    sdma_utils.place_poll_regmem_packet(buf, tl.full((), 0, tl.uint64), flag, expected)


@triton.jit
def _emit_nop(buf, padding_bytes):
    sdma_utils.place_nop_packet(buf, tl.full((), 0, tl.uint64), padding_bytes)


@triton.jit
def _emit_sub_window(buf, src, dst, width, height, src_pitch, dst_pitch):
    sdma_utils.place_sub_window_copy_packet(
        buf, tl.full((), 0, tl.uint64), src, dst, width, height, src_pitch, dst_pitch, 3, 4, 5, 6
    )


def test_sub_window_copy_packet():
    buf = _buffer()
    dst = ADDR + 0x1000
    _emit_sub_window[(1,)](buf, ADDR, dst, 256, 64, 1024, 2048)
    # op 1, sub-op 0x24; src base, x, y, z, pitch - 1, slice pitch; dst likewise; rect width - 1, height - 1, depth
    src_part = [ADDR & 0xFFFFFFFF, ADDR >> 32, 3, 4, 0, 1023, 0, 0]
    dst_part = [dst & 0xFFFFFFFF, dst >> 32, 5, 6, 0, 2047, 0, 0]
    assert _dwords(buf, 21) == [0x24 << 8 | 1] + src_part + dst_part + [255, 63, 0, SENTINEL]


def test_copy_linear_packet():
    buf = _buffer()
    dst = ADDR + 0x1000
    _emit_copy[(1,)](buf, 4096, ADDR, dst)
    # op 1, sub-op 0; count = bytes - 1; parameters; src; dst
    assert _dwords(buf, 8) == [1, 4095, 0, ADDR & 0xFFFFFFFF, ADDR >> 32, dst & 0xFFFFFFFF, dst >> 32, SENTINEL]


def test_poll_regmem_packet():
    buf = _buffer()
    _emit_poll[(1,)](buf, ADDR, 7)
    # op 8, func 5 (>=) at bits 30:28, mem_poll bit 31; addr; reference; mask; retry 0xFFF << 16 | interval 10
    header = (1 << 31) | (5 << 28) | 8
    assert _dwords(buf, 7) == [header, ADDR & 0xFFFFFFFF, ADDR >> 32, 7, 0xFFFFFFFF, (0xFFF << 16) | 10, SENTINEL]


def test_nop_packet():
    buf = _buffer()
    _emit_nop[(1,)](buf, 5 * 4)
    # op 0, count = dwords - 1 at bits 29:16, then zeros
    assert _dwords(buf, 6) == [4 << 16, 0, 0, 0, 0, SENTINEL]


# Performance guard, not a correctness check: each packet must reach the ring as one store instruction. The packet
# stores are .wt, i.e. volatile, and the AMDGPU backend waits for every volatile store to complete before issuing
# the next one, so writing a packet dword by dword costs one uncached round trip per dword (~6.7 us for a copy +
# atomic instead of ~0.04 us). The contents tests above would still pass with per-dword stores.
@pytest.mark.parametrize(
    "name, launch",
    [
        ("atomic", lambda buf: _emit_atomic[(1,)](buf, ADDR, 3, 5, OP=15, RETURN=True, IS_64_BIT=True)),
        ("copy_linear", lambda buf: _emit_copy[(1,)](buf, 4096, ADDR, ADDR + 0x1000)),
        ("poll_regmem", lambda buf: _emit_poll[(1,)](buf, ADDR, 7)),
        ("sub_window_copy", lambda buf: _emit_sub_window[(1,)](buf, ADDR, ADDR + 0x1000, 256, 64, 1024, 2048)),
    ],
)
def test_packet_is_one_store_instruction(name, launch):
    amdgcn = launch(_buffer()).asm["amdgcn"]
    stores = re.findall(r"^\s*((?:global|buffer|flat)_store\w*)", amdgcn, flags=re.MULTILINE)
    assert len(stores) == 1, (
        f"the {name} packet is written with {len(stores)} store instructions ({stores}); per-dword .wt stores "
        "serialize on the uncached ring, build the packet with _packet_dword and write it with _store_packet"
    )


@gluon.jit
def _gluon_packet(buf, offset, src, dst, OP: gl.constexpr):
    buf = buf + gl_sdma.wave_id() * (gl_sdma.sdma_ep.SDMA_QUEUE_SIZE // 4)
    pos = offset.to(gl.uint64)
    if OP == "copy":
        gl_sdma.place_copy_packet(buf, pos, 4096, src, dst)
    elif OP == "atomic":
        gl_sdma.place_atomic_add_packet(buf, pos, dst, 3, True)
    elif OP == "cas":
        gl_sdma.place_atomic_cas_packet(buf, pos, dst, 5, 3)
    elif OP == "poll":
        gl_sdma.place_poll_regmem_packet(buf, pos, src, 7)
    elif OP == "tile":
        gl_sdma.place_sub_window_copy_packet(buf, pos, src, dst, 256, 64, 1024, 2048, 3, 4, 5, 6)
    else:
        gl_sdma.place_nop_packet(buf, pos, 20)


@pytest.mark.parametrize("warps", [1, 4])
@pytest.mark.parametrize("op", ["copy", "atomic", "cas", "poll", "tile", "nop"])
def test_gluon_packets(op, warps):
    src, dst = ADDR, ADDR + 0x1000
    ref = _buffer()
    if op == "copy":
        _emit_copy[(1,)](ref, 4096, src, dst)
    elif op == "atomic":
        _emit_atomic[(1,)](ref, dst, 3, 0, 15, True, True)
    elif op == "cas":
        _emit_atomic[(1,)](ref, dst, 3, 5, 8, True, False)
    elif op == "poll":
        _emit_poll[(1,)](ref, src, 7)
    elif op == "tile":
        _emit_sub_window[(1,)](ref, src, dst, 256, 64, 1024, 2048)
    else:
        _emit_nop[(1,)](ref, 20)
    queue = _buffer(warps * sdma_ep.SDMA_QUEUE_SIZE // 4)
    compiled = _gluon_packet[(1,)](queue, sdma_ep.SDMA_QUEUE_SIZE - 4, src, dst, op, num_warps=warps)
    for ring in queue.view(warps, -1):
        assert torch.equal(torch.cat((ring[-1:], ring[:31])), ref)
    if op != "nop":
        stores = re.findall(r"^\s*((?:global|buffer|flat)_store\w*)", compiled.asm["amdgcn"], flags=re.MULTILINE)
        assert len(stores) == 1


@gluon.jit
def _gluon_reserve(ctx, result, CAS: gl.constexpr):
    handle = gl_sdma.queue_ctx(ctx, 0)
    read = gl.load(handle + 1).to(gl.pointer_type(gl.uint64))
    reserved = gl.load(handle + 4).to(gl.pointer_type(gl.uint64))
    cached = gl_sdma.cached_read_index_slot(handle)
    size = gl_sdma.sdma_ep.COPY_LINEAR_COMMAND_BYTES
    if CAS:
        base = gl_sdma.acquire(read, reserved, size, cached)
    else:
        base = gl_sdma.acquire_fadd(read, reserved, size, cached)
    ready = gl_sdma.can_write_up_to(read, base + size, cached)
    gl.store(result + gl_sdma.wave_id(), base, mask=ready & (gl_sdma.lane_id() == 0))


@pytest.mark.parametrize("cas", [False, True])
def test_gluon_reserve_refreshes_cache(cas):
    ctx, queue, ptrs = _fake_copy_engine_ctx()
    start = (1 << 32) - 4  # The reservation carries into the upper half of the write pointer.
    _start_queue_at(ptrs, start)
    result = torch.zeros(1, dtype=torch.int64, device="cuda")
    _gluon_reserve[(1,)](ctx, result, cas, num_warps=1)
    assert result.item() == start
    assert ptrs[3].item() == start + sdma_ep.COPY_LINEAR_COMMAND_BYTES
    assert ctx[-1].item() == start


@gluon.jit
def _gluon_copy(ctx, src, dst, bases, rank, nbytes):
    peer = gl_sdma.wave_id()
    remote = dst.to(gl.uint64) - gl.load(bases + rank) + gl.load(bases + peer)
    gl_sdma.copy_linear(ctx, peer, src.to(gl.uint64), remote + rank * nbytes, nbytes)
    handle = gl_sdma.queue_ctx(ctx, peer)
    read = gl.load(handle + 1).to(gl.pointer_type(gl.uint64))
    reserved = gl.load(handle + 4).to(gl.pointer_type(gl.uint64))
    gl_sdma.quiet(read, reserved)


def test_gluon_copy_linear():
    ctx = iris.iris(1 << 20, engines=("sdma",))
    world = ctx.get_num_ranks()
    if world not in (1, 2, 4, 8):
        pytest.skip("one wave per rank requires a supported power-of-two count")
    src = torch.arange(4096, dtype=torch.int32, device="cuda")
    dst = ctx.zeros((world, src.numel()), dtype=src.dtype)
    rank = ctx.get_rank()
    ctx.barrier()
    kernel = _gluon_copy[(1,)](
        ctx.get_copy_engine_ctx(), src + rank, dst, ctx.get_heap_bases(), rank, src.nbytes, num_warps=world
    )
    ctx.device_barrier()
    assert "s_barrier" not in kernel.asm["amdgcn"]
    assert torch.equal(src[None, :] + torch.arange(world, device="cuda")[:, None], dst)
    ctx.barrier()


@gluon.jit
def _wave_submit(ctx, src, dst, CAS: gl.constexpr):
    peer = gl_sdma.wave_id()
    handle = gl_sdma.queue_ctx(ctx, peer)
    ring = gl.load(handle).to(gl.pointer_type(gl.uint32))
    read = gl.load(handle + 1).to(gl.pointer_type(gl.uint64))
    write = gl.load(handle + 2).to(gl.pointer_type(gl.uint64))
    bell = gl.load(handle + 3).to(gl.pointer_type(gl.uint64))
    reserved = gl.load(handle + 4).to(gl.pointer_type(gl.uint64))
    committed = gl.load(handle + 5).to(gl.pointer_type(gl.uint64))
    cached = gl_sdma.cached_read_index_slot(handle)
    size = gl_sdma.sdma_ep.COPY_LINEAR_COMMAND_BYTES
    if CAS:
        base = gl_sdma.acquire(read, reserved, size, cached)
    else:
        base = gl_sdma.acquire_fadd(read, reserved, size, cached)
    gl_sdma.place_copy_packet(ring, base, 4096, src, dst + peer * 4096)
    gl_sdma.submit(write, bell, committed, base, base + size)


@pytest.mark.parametrize("cas", [False, True])
def test_wave_submit(cas):
    waves = 8
    size = sdma_ep.COPY_LINEAR_COMMAND_BYTES
    queues = [_fake_copy_engine_ctx() for _ in range(waves)]
    ctx = torch.stack([entry[0] for entry in queues])
    for i, (_, _, ptrs) in enumerate(queues):
        _start_queue_at(ptrs, i * size)
    kernel = _wave_submit[(1,)](ctx, ADDR, ADDR + 0x1000, cas, num_warps=waves)
    assert "s_barrier" not in kernel.asm["amdgcn"]
    for i, (_, ring, ptrs) in enumerate(queues):
        assert ptrs.tolist() == [i * size] + [(i + 1) * size] * 4
        expected = _buffer()
        _emit_copy[(1,)](expected, 4096, ADDR, ADDR + (i + 1) * 0x1000)
        assert torch.equal(ring[i * 7 : (i + 1) * 7], expected[:7])

    # Wave 1 waits on wave 0's doorbell. A CTA-wide rendezvous between
    # the commit wait and the doorbell would deadlock this dependency.
    for i, (_, _, ptrs) in enumerate(queues):
        _start_queue_at(ptrs, i * size)
    ctx[1, 5] = ctx[0, 3]
    _wave_submit[(1,)](ctx, ADDR, ADDR + 0x1000, cas, num_warps=waves)
    assert queues[0][2][2].item() == 2 * size
    assert queues[1][2][1].item() == 2 * size
