# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Wide expert parallelism: MoE dispatch and combine across fabric domains.

Prototype. Experts are sharded over every rank; each token is
sent once to each *rank* holding any of its top-k experts, and the partial
results come back the same way. The API follows DeepEP's normal mode:

    ctx = iris.iris(heap_size, engines=("rdma",))   # rdma_backend="rccl_gin"
    buf = WideEPBuffer(ctx, num_experts, hidden, max_tokens, topk)
    recv_x, recv_expert, recv_weight, handle = buf.dispatch(x, topk_idx, topk_weights)
    y = <run this rank's experts over recv_x, weighted, summed per row>
    out = buf.combine(y, handle)

Transport, chosen per destination inside one Triton kernel:

- destinations the RDMA backend marks ``direct`` (``ctx.rdma.direct``; for
  RCCL GIN, RCCL's load/store team: the node, or the fabric domain) get plain
  ``iris.store`` and a release flag (``iris.atomic_xchg``);
- every other destination the backend reaches (``ctx.rdma.rdma_reachable``)
  gets one ``iris.rdma.device.put_signal``, carrying a weak signal;
- a destination it reaches neither way -- on a rail-only fabric, RCCL GIN with
  ``NCCL_CROSS_NIC=0`` reaches only the ranks with the same load/store rank on
  other nodes -- takes two hops. The sender copies the slot by ``iris.store``
  into a staging slot on its *forwarder*, the same-node rank on the
  destination's rail, and raises a flag there; the forwarder then puts it into
  the destination's receive slot for the original sender, with that sender's
  signal. The receiver cannot tell a forwarded slot from a direct one.

The kernels read those masks themselves, so routing cannot disagree with the
backend about which peers are addressable.

``completion="flags"`` (or ``IRIS_WIDE_EP_COMPLETION=flags``) replaces the
signal on every remote slot with a second put, of the round number into the
sender's flag on the receiver, which then waits on flags for every source.
Plain writes only, for platforms where the NIC cannot complete the RDMA atomic
a GIN signal is on GPU memory; the backend must keep the two puts in order
(RCCL GIN: ``NCCL_IB_PCI_RELAXED_ORDERING=0``).

Both write into the same buffer on the Iris heap, so a receiver does not care
which path a slot arrived by.

Buffer layout, per exchange (dispatch, then combine)::

    send: [world][slot]   recv: [world][slot]
    slot = 64-byte header (int64 row count) + capacity rows

A sender fills ``send[dst]`` and copies its first ``64 + count*row_bytes``
bytes into ``recv[src]`` on ``dst``. The header travels in the same put as the
rows, which is what makes a weak signal sufficient.

Completion is counted, not reset, and kept per exchange: dispatch and combine
each have their own flags, signals and round number. A sender raises each
destination's flag to the round (direct peers) or adds 1 to its signal (GIN), and
a receiver waits for all ``world`` sources to reach it. Separate signals
matter: GIN signals are weak and puts are unordered, so a counter shared by
both exchanges could be raised by a rank's next dispatch before its previous
combine landed, releasing the combine wait early.

No exchange needs a barrier: a rank starts dispatch ``n+1`` only after every
combine ``n`` reached it, by which point every receiver has finished reading
what dispatch ``n+1`` overwrites. Staging slots follow the same argument: a
sender rewrites its staging slot for destination ``d`` only after ``d``'s reply
to the previous round arrived, and ``d`` replied only after the forwarder's
put from that slot landed.

Forwarding layout, per exchange, when needed: ``staging[lsa_size][n_nodes]``
slots (indexed by the sender's load/store rank and the destination's node),
then ``lsa_size`` int64 staging flags, one per same-node sender.

Known limits of the prototype: ``dispatch`` synchronises with the host twice
(token layout and received counts), the receive capacity is the full
``max_tokens`` per source, each GIN destination is a single put from one
workgroup, and a forwarded slot is copied once more than it needs to be (it
could be packed straight into the forwarder's staging slot).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

import iris
from iris.rdma import device as rdma

__all__ = ["WideEPBuffer", "DispatchHandle"]

HEADER_BYTES = tl.constexpr(64)  # readable from kernels
_HEADER = 64  # the same, for host code


def _align(n: int, a: int) -> int:
    return (n + a - 1) // a * a


@triton.jit
def _is_direct(direct, rank):
    """Whether ``rank`` is load/store reachable, read from the RDMA backend's
    ``direct`` mask. Routing on the mask itself, rather than on a rank range,
    keeps iris.store from ever translating against the 0 heap base of a peer
    the backend says is not addressable."""
    return tl.load(direct + rank) != 0


@triton.jit
def _exchange_kernel(
    win_ptr,
    heap_bases,
    rdma_ctx,
    send_off,
    recv_off,
    slot_bytes,
    row_bytes,
    rank,
    direct,
    reach,
    signal,
    lsa_size,
    n_nodes,
    staging_off,
    flags_off,
    epoch,
    CHUNKS: tl.constexpr,
    BLOCK: tl.constexpr,
    BACKEND: tl.constexpr,
    FLAGS: tl.constexpr,
):
    """Program (dst, chunk): move this rank's send slot for ``dst`` into
    ``dst``'s receive slot for this rank. Same-node slots are copied by all
    CHUNKS programs; a GIN slot is one put, issued by chunk 0. A slot for a
    destination GIN does not reach is copied, by all CHUNKS programs, into this
    rank's staging slot on the forwarder (the same-node rank on ``dst``'s
    rail), which puts it on."""
    dst = tl.program_id(0)
    chunk = tl.program_id(1)
    src_off = send_off + dst.to(tl.int64) * slot_bytes
    count = tl.load((win_ptr + src_off).to(tl.pointer_type(tl.int64)))
    nbytes = HEADER_BYTES + count * row_bytes
    direct_dst = _is_direct(direct, dst)
    cut_off = tl.load(reach + dst) == 0  # neither direct nor reached: forward
    if direct_dst | cut_off:
        if direct_dst:
            to_rank = dst
            dst_off = recv_off + tl.cast(rank, tl.int64) * slot_bytes
        else:
            to_rank = rank - rank % lsa_size + dst % lsa_size  # forwarder: same node, dst's rail
            pair = (rank % lsa_size) * n_nodes + dst // lsa_size
            dst_off = staging_off + tl.cast(pair, tl.int64) * slot_bytes
        src = (win_ptr + src_off).to(tl.pointer_type(tl.int64))
        to = (win_ptr + dst_off).to(tl.pointer_type(tl.int64))
        nwords = nbytes // 8
        for start in range(tl.cast(chunk, tl.int64) * BLOCK, nwords, CHUNKS * BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < nwords
            iris.store(to + offs, tl.load(src + offs, mask=mask), rank, to_rank, heap_bases, mask=mask)
    elif chunk == 0:
        # No flush: a send slot is next rewritten only after its destination's
        # reply has arrived, which already proves this put completed.
        dst_off = recv_off + tl.cast(rank, tl.int64) * slot_bytes
        if FLAGS:
            # Completion by plain writes: the slot, then this rank's flag there.
            rdma.put(win_ptr + src_off, win_ptr + dst_off, nbytes, rank, dst, heap_bases, rdma_ctx, 0, BACKEND)
            flag = win_ptr + flags_off + tl.cast(rank, tl.int64) * 8
            rdma.put_value(flag, tl.cast(epoch, tl.int64), rank, dst, heap_bases, rdma_ctx, 0, BACKEND)
        else:
            rdma.put_signal(
                win_ptr + src_off, win_ptr + dst_off, nbytes, rank, dst, heap_bases, rdma_ctx, 0, signal, 1, BACKEND
            )


@triton.jit
def _notify_kernel(win_ptr, heap_bases, flags_off, staging_flags_off, rank, direct, lsa_size, epoch,
                   FORWARD: tl.constexpr):  # fmt: skip
    """Raise this rank's flag on every same-node destination to ``epoch``, and
    with FORWARD its staging flag on every other same-node rank, each of which
    forwards for one rail. A separate launch so that every chunk of
    _exchange_kernel has finished."""
    dst = tl.program_id(0)
    if _is_direct(direct, dst):
        flag = (win_ptr + flags_off).to(tl.pointer_type(tl.int64)) + rank
        iris.atomic_xchg(flag, tl.cast(epoch, tl.int64), rank, dst, heap_bases, sem="release", scope="sys")
        if FORWARD:
            if dst != rank:
                sflag = (win_ptr + staging_flags_off).to(tl.pointer_type(tl.int64)) + rank % lsa_size
                iris.atomic_xchg(sflag, tl.cast(epoch, tl.int64), rank, dst, heap_bases, sem="release", scope="sys")


@triton.jit
def _forward_kernel(
    win_ptr, heap_bases, rdma_ctx, recv_off, slot_bytes, row_bytes, staging_off, staging_flags_off, signal_off,
    flags_off, rank, lsa_size, n_nodes, epoch, BACKEND: tl.constexpr, FLAGS: tl.constexpr,
):  # fmt: skip
    """Program (sender's load/store rank s, node n): once same-node rank ``s``
    has staged this round's slot for the rank on node ``n`` and this rank's
    rail, put it into that rank's receive slot for ``s``, with ``s``'s signal.
    This rank's own slots and its own node need no forwarding."""
    s = tl.program_id(0)
    n = tl.program_id(1)
    me = rank % lsa_size
    my_node = rank // lsa_size
    if (s != me) & (n != my_node):
        sflag = (win_ptr + staging_flags_off).to(tl.pointer_type(tl.int64)) + s
        while tl.atomic_add(sflag, 0, sem="acquire", scope="sys") < epoch:
            pass
        src = my_node * lsa_size + s  # the original sender
        dst = n * lsa_size + me
        stage = staging_off + tl.cast(s * n_nodes + n, tl.int64) * slot_bytes
        count = tl.load((win_ptr + stage).to(tl.pointer_type(tl.int64)))
        nbytes = HEADER_BYTES + count * row_bytes
        dst_off = recv_off + tl.cast(src, tl.int64) * slot_bytes
        if FLAGS:
            # The original sender's flag, written after the slot.
            rdma.put(win_ptr + stage, win_ptr + dst_off, nbytes, rank, dst, heap_bases, rdma_ctx, 0, BACKEND)
            flag = win_ptr + flags_off + tl.cast(src, tl.int64) * 8
            rdma.put_value(flag, tl.cast(epoch, tl.int64), rank, dst, heap_bases, rdma_ctx, 0, BACKEND)
        else:
            rdma.put_signal(
                win_ptr + stage, win_ptr + dst_off, nbytes, rank, dst, heap_bases, rdma_ctx, 0, signal_off + src, 1,
                BACKEND,
            )  # fmt: skip


@triton.jit
def _wait_flag(win_ptr, flags_off, src, epoch):
    """Spin until ``src``'s flag for this exchange reaches ``epoch``, with acquire."""
    flag = (win_ptr + flags_off).to(tl.pointer_type(tl.int64)) + src
    while tl.atomic_add(flag, 0, sem="acquire", scope="sys") < epoch:
        pass


@triton.jit
def _wait_kernel(win_ptr, rdma_ctx, flags_off, signal_off, signal_base, direct, epoch, BACKEND: tl.constexpr,
                 FLAGS: tl.constexpr):  # fmt: skip
    """Program ``src``: wait until ``src``'s slot for this exchange has landed.
    Signal ``signal_off + src`` counts only this exchange's puts from ``src``.
    With FLAGS every source raises its flag here instead: by store if direct,
    by a put after its slot otherwise."""
    src = tl.program_id(0)
    if FLAGS:
        _wait_flag(win_ptr, flags_off, src, epoch)
    elif _is_direct(direct, src):
        _wait_flag(win_ptr, flags_off, src, epoch)
    else:
        sig = signal_off + src
        # Absolute target: the signal's value when the buffer was made, plus one per round
        rdma.wait_signal(rdma_ctx, 0, sig, tl.load(signal_base + sig) + epoch, BACKEND)


@dataclass(frozen=True)
class _Exchange:
    """One send/receive area of the buffer, with its own completion state."""

    send_off: int
    recv_off: int
    slot_bytes: int
    row_bytes: int
    flags_off: int  # world int64 flags, one per source
    signal_off: int  # first of world GIN signal ids, one per source
    staging_off: int = 0  # lsa_size * n_nodes staging slots, if forwarding
    staging_flags_off: int = 0  # lsa_size int64 staging flags, if forwarding


def _plan_window(world: int, x_bytes: int, max_tokens: int, topk: int, forward_lsa_size: int = 0):
    """Byte layout of a WideEPBuffer's heap buffer, independent of any device.

    Returns ``(dispatch, combine, meta_off, total_bytes)``. Each exchange holds
    ``world`` send slots then ``world`` receive slots; a slot is the header plus
    ``max_tokens`` rows. Dispatch rows carry the token, then at ``meta_off``
    (the token's size rounded up to 8, so the int32 and fp32 views are
    aligned) the local expert id (int32, -1 if that expert lives elsewhere) and
    weight (fp32) of each top-k choice. Rows are 16-byte aligned so the copy
    kernel's int64 view and any vector access stay aligned. Each exchange's
    ``world`` int64 completion flags follow the slots, and the whole buffer is
    rounded to a 4 KiB page. Dispatch uses GIN signals ``0..world-1``,
    combine ``world..2*world-1``.

    With ``forward_lsa_size`` (the load/store team size, when some ranks are
    reached only through a forwarder), each exchange also gets
    ``forward_lsa_size * n_nodes`` staging slots and ``forward_lsa_size``
    staging flags, after the flags.
    """
    meta_off = _align(x_bytes, 8)
    rows = (_align(meta_off + topk * 8, 16), _align(x_bytes, 16))
    slots = [_HEADER + max_tokens * row for row in rows]
    flags_off = sum(2 * world * slot for slot in slots)
    end = flags_off + 2 * world * 8
    staging = [(0, 0), (0, 0)]
    if forward_lsa_size:
        if world % forward_lsa_size:
            raise ValueError(f"{world} ranks do not split into load/store teams of {forward_lsa_size}")
        n_stage = forward_lsa_size * (world // forward_lsa_size)
        off = _align(end, 16)
        staging_offs = []
        for slot in slots:
            staging_offs.append(off)
            off += n_stage * slot
        for i in range(2):
            staging[i] = (staging_offs[i], off)
            off += forward_lsa_size * 8
        end = off
    regions = []
    off = 0
    for i, (row, slot) in enumerate(zip(rows, slots)):
        regions.append(_Exchange(off, off + world * slot, slot, row, flags_off + i * world * 8, i * world, *staging[i]))
        off += 2 * world * slot
    return regions[0], regions[1], meta_off, _align(end, 4096)


@dataclass
class DispatchHandle:
    """What combine needs to route results back: for every (token, dst rank)
    pair sent, the token and its row in the slot; and for every received row,
    its source and its row in that source's slot."""

    token: torch.Tensor  # int64[pairs]
    dst: torch.Tensor  # int64[pairs]
    row: torch.Tensor  # int64[pairs]
    recv_counts: list[int]  # rows received from each source
    recv_src: torch.Tensor  # int64[received]
    recv_row: torch.Tensor  # int64[received]
    recv_headers: torch.Tensor  # int64[world], recv_counts on the device
    num_tokens: int


class WideEPBuffer:
    """Communication buffer for one MoE layer shape. Collective to construct.

    ``ctx`` is an Iris context created with ``engines=("rdma",)``. The buffer
    is allocated on its heap, and lives as long as the context's heap.
    """

    def __init__(
        self,
        ctx,
        num_experts: int,
        hidden: int,
        max_tokens: int,
        topk: int,
        dtype: torch.dtype = torch.bfloat16,
        chunks: int = 16,
        completion: str | None = None,
    ):
        if getattr(ctx, "rdma", None) is None:
            raise ValueError('WideEPBuffer needs an Iris context created with engines=("rdma",)')
        self.ctx = ctx
        self.rdma = ctx.rdma
        self.rank = ctx.get_rank()
        self.world = ctx.get_num_ranks()
        self._lsa_size, self._n_nodes, self._forward = self._forwarding_geometry()
        self.completion = self._completion_mode(completion)
        self._flags = self.completion == "flags"
        if num_experts % self.world:
            raise ValueError(f"num_experts={num_experts} must divide evenly over {self.world} ranks")
        self.num_experts = num_experts
        self.experts_per_rank = num_experts // self.world
        self.hidden = hidden
        self.max_tokens = max_tokens
        self.topk = topk
        self.dtype = dtype
        self.chunks = chunks
        esize = torch.tensor([], dtype=dtype).element_size()
        self._x_bytes = hidden * esize

        self._dispatch, self._combine, self._meta_off, total = _plan_window(
            self.world, self._x_bytes, max_tokens, topk, self._lsa_size if self._forward else 0
        )

        self.buffer = ctx.zeros(total, dtype=torch.uint8)  # collective; zero, so every flag starts at 0
        self._heap_bases = ctx.get_heap_bases()
        # The kernels route on this mask: direct peers by iris.store, everyone
        # else by RDMA. The backend gives every direct peer a heap base.
        self._direct = torch.tensor(self.rdma.direct, dtype=torch.int32, device=self.buffer.device)
        self._reach = torch.tensor(self.rdma.rdma_reachable, dtype=torch.int32, device=self.buffer.device)
        self.comm = self.rdma.device_comm(signal_count=2 * self.world)
        self._rdma_ctx = self.rdma.device_context(self.comm)
        self._signal_base = self.rdma.read_signals(self.comm, count=2 * self.world)  # zeros without GIN
        self._rounds = {self._dispatch: 0, self._combine: 0}
        self._lib = self.rdma.extern_libs()
        self._backend = self.rdma.BACKEND_ID
        ctx.barrier()  # every flag is zero before anyone can raise one

        self.buffer_bytes = total

    def _forwarding_geometry(self) -> tuple[int, int, bool]:
        """``(lsa_size, n_nodes, forward)``: the load/store team size and count,
        and whether some destination needs a forwarder. Forwarding assumes
        RCCL's layout: equal teams of consecutive ranks (this rank's ``direct``
        peers), and the RDMA backend reaching exactly the ranks with the same
        position in their team (a rail). Anything else is refused here rather
        than misrouted."""
        direct, reach = self.rdma.direct, self.rdma.rdma_reachable
        team = [r for r in range(self.world) if direct[r]]
        lsa_size = len(team)
        cut_off = [r for r in range(self.world) if not (direct[r] or reach[r])]
        aligned = team == list(range(team[0], team[0] + lsa_size)) and not self.world % lsa_size
        aligned = aligned and not team[0] % lsa_size
        if not aligned:
            if cut_off:
                self._refuse("its load/store team is not an aligned block of consecutive ranks")
            return lsa_size, 1, False
        if not cut_off:
            return lsa_size, self.world // lsa_size, False
        rail = [r for r in range(self.world) if r % lsa_size == self.rank % lsa_size]
        if any(not reach[r] for r in rail if not direct[r]) or any(reach[r] for r in cut_off):
            self._refuse("the RDMA backend does not reach exactly this rank's rail")
        return lsa_size, self.world // lsa_size, True

    def _completion_mode(self, completion: str | None) -> str:
        """``"signals"`` (default) or ``"flags"``; ``IRIS_WIDE_EP_COMPLETION``
        when ``completion`` is None. Must be the same on every rank.

        signals: a remote slot is one put carrying a signal, the backend's
        native completion. For RCCL GIN that signal is an RDMA atomic on GPU
        memory, which some platforms cannot complete (seen with a NIC virtual
        function passed into a VM: every signalled put fails with "transport
        retry counter exceeded"). flags: a remote slot is a put followed by a
        put of the round number into the sender's flag on the receiver, plain
        writes only; it needs the backend to keep the two in order, which
        ``rdma.flag_completion_problem()`` checks."""
        mode = (completion or os.environ.get("IRIS_WIDE_EP_COMPLETION", "") or "signals").strip().lower()
        if mode not in ("signals", "flags"):
            raise ValueError(f"completion must be 'signals' or 'flags', not {mode!r}")
        if mode == "flags" and not all(self.rdma.direct):
            problem = self.rdma.flag_completion_problem()
            if problem:
                raise ValueError(f"completion='flags' needs ordered remote writes: {problem}")
        return mode

    def _refuse(self, why: str):
        raise NotImplementedError(
            f"rank {self.rank}: some ranks are reachable neither by load/store nor by the RDMA backend, and {why}, "
            f"so WideEPBuffer cannot forward to them through a same-node rank"
        )

    # ── views into the buffer ───────────────────────────────────────────────

    def _slots(self, ex: _Exchange, which: str) -> torch.Tensor:
        start = ex.send_off if which == "send" else ex.recv_off
        return self.buffer[start : start + self.world * ex.slot_bytes].view(self.world, ex.slot_bytes)

    def _headers(self, ex: _Exchange, which: str) -> torch.Tensor:
        return self._slots(ex, which)[:, :8].view(torch.int64).view(self.world)

    def _rows(self, ex: _Exchange, which: str) -> torch.Tensor:
        slots = self._slots(ex, which)
        return slots[:, _HEADER:].view(self.world, self.max_tokens, ex.row_bytes)

    def _row_x(self, rows: torch.Tensor) -> torch.Tensor:
        return rows[..., : self._x_bytes].view(self.dtype)

    def _row_expert(self, rows: torch.Tensor) -> torch.Tensor:
        b = self._meta_off
        return rows[..., b : b + self.topk * 4].view(torch.int32)

    def _row_weight(self, rows: torch.Tensor) -> torch.Tensor:
        b = self._meta_off + self.topk * 4
        return rows[..., b : b + self.topk * 4].view(torch.float32)

    # ── transport ───────────────────────────────────────────────────────────

    def _exchange(self, ex: _Exchange) -> torch.Tensor:
        """Send every send slot to its destination and wait for every receive
        slot. Returns the received row counts, per source, on the device."""
        self._rounds[ex] += 1
        rnd = self._rounds[ex]
        buf, bases = self.buffer, self._heap_bases
        _exchange_kernel[(self.world, self.chunks)](
            buf, bases, self._rdma_ctx,
            ex.send_off, ex.recv_off, ex.slot_bytes, ex.row_bytes,
            self.rank, self._direct, self._reach, ex.signal_off + self.rank,
            self._lsa_size, self._n_nodes, ex.staging_off, ex.flags_off, rnd,
            CHUNKS=self.chunks, BLOCK=1024, BACKEND=self._backend, FLAGS=self._flags, num_warps=4,
            extern_libs=self._lib,
        )  # fmt: skip
        _notify_kernel[(self.world,)](
            buf, bases, ex.flags_off, ex.staging_flags_off, self.rank, self._direct, self._lsa_size, rnd,
            FORWARD=self._forward, num_warps=1,
        )  # fmt: skip
        if self._forward:
            _forward_kernel[(self._lsa_size, self._n_nodes)](
                buf, bases, self._rdma_ctx, ex.recv_off, ex.slot_bytes, ex.row_bytes,
                ex.staging_off, ex.staging_flags_off, ex.signal_off, ex.flags_off,
                self.rank, self._lsa_size, self._n_nodes, rnd,
                BACKEND=self._backend, FLAGS=self._flags, num_warps=1, extern_libs=self._lib,
            )  # fmt: skip
        _wait_kernel[(self.world,)](
            buf, self._rdma_ctx, ex.flags_off, ex.signal_off, self._signal_base, self._direct, rnd,
            BACKEND=self._backend, FLAGS=self._flags, num_warps=1, extern_libs=self._lib,
        )  # fmt: skip
        return self._headers(ex, "recv")

    # ── MoE API ─────────────────────────────────────────────────────────────

    def dispatch(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor):
        """Send each token to every rank that owns one of its experts.

        Args:
            x: ``[T, hidden]`` tokens, ``T <= max_tokens``.
            topk_idx: ``[T, topk]`` global expert ids.
            topk_weights: ``[T, topk]`` routing weights.

        Returns ``(recv_x, recv_expert, recv_weight, handle)``. Received rows
        are grouped by source rank in rank order. ``recv_expert[i, j]`` is the
        *local* expert index of the token's j-th choice, or -1 where that
        expert lives on another rank (its ``recv_weight`` is then 0).
        """
        T = x.shape[0]
        if T > self.max_tokens:
            raise ValueError(f"{T} tokens exceed max_tokens={self.max_tokens}")
        epr = self.experts_per_rank
        dst_of = topk_idx // epr  # [T, k]
        sends = torch.zeros(T, self.world, dtype=torch.bool, device=x.device)
        sends.scatter_(1, dst_of, True)
        row_of = torch.cumsum(sends.to(torch.int64), dim=0) - 1  # [T, world]
        token, dst = sends.nonzero(as_tuple=True)
        row = row_of[token, dst]

        ex = self._dispatch
        rows = self._rows(ex, "send")
        self._row_x(rows)[dst, row] = x[token]
        mine = dst_of[token] == dst[:, None]  # [pairs, k]: choice j lives on dst
        local = torch.where(mine, topk_idx[token] - dst[:, None] * epr, -1)
        self._row_expert(rows)[dst, row] = local.to(torch.int32)
        self._row_weight(rows)[dst, row] = torch.where(mine, topk_weights[token].float(), 0.0)
        self._headers(ex, "send").copy_(sends.sum(dim=0))

        headers = self._exchange(ex).clone()
        counts = headers.tolist()  # the one host sync that sizes the outputs

        # (source, row) of every received row, in source order: one gather now,
        # and one scatter in combine, instead of a copy per source.
        n = sum(counts)
        recv_src = torch.repeat_interleave(torch.arange(self.world, device=x.device), headers, output_size=n)
        starts = torch.cumsum(headers, 0) - headers
        recv_row = torch.arange(n, device=x.device) - starts[recv_src]
        recv_rows = self._rows(ex, "recv")[recv_src, recv_row]
        handle = DispatchHandle(
            token=token, dst=dst, row=row, recv_counts=counts, recv_src=recv_src, recv_row=recv_row,
            recv_headers=headers, num_tokens=T,
        )  # fmt: skip
        return (
            self._row_x(recv_rows),
            self._row_expert(recv_rows),
            self._row_weight(recv_rows),
            handle,
        )

    def combine(self, y: torch.Tensor, handle: DispatchHandle) -> torch.Tensor:
        """Return each rank's results to the token's owner and sum them.

        Args:
            y: ``[sum(recv_counts), hidden]``, row ``i`` the weighted sum of this
               rank's experts applied to ``recv_x[i]``.
        Returns ``[T, hidden]`` in ``self.dtype``, accumulated in float32.
        """
        ex = self._combine
        self._row_x(self._rows(ex, "send"))[handle.recv_src, handle.recv_row] = y
        self._headers(ex, "send").copy_(handle.recv_headers)

        self._exchange(ex)  # no host sync: combine already knows what comes back

        back = self._row_x(self._rows(ex, "recv"))[handle.dst, handle.row].float()
        out = torch.zeros(handle.num_tokens, self.hidden, dtype=torch.float32, device=y.device)
        out.index_add_(0, handle.token, back)
        return out.to(self.dtype)

    def close(self):
        """Collectively destroy the device communicator. Idempotent. The heap
        buffer is not returned to the heap (Iris has no free); it goes with
        the context."""
        if self.comm is None:
            return
        self.ctx.barrier()
        self.rdma.destroy_device_comm(self.comm)
        self.comm = None
