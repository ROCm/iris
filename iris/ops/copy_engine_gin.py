# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
Backend selection for the device-initiated copy-engine (SDMA) ops.

The copy-engine ops drive the SDMA engines from a kernel through one of two backends, picked by how
the Iris context was created:

- ``"xio"``: ``iris.iris(..., engines=("sdma",))``. Iris writes SDMA packets into rocm-xio's queues
  itself (``iris.put_tile_signal``, ``iris.wait_then_put_tile_batch``...).
- ``"rccl_gin"``: ``iris.iris(..., engines=("rdma",))`` with RCCL's anvil SDMA GIN backend
  (``NCCL_GIN_TYPE=7``). RCCL owns the queues, and kernels go through :mod:`iris.rdma.device`
  (``put_tile``, ``put_tile_signal``).

Transfers are ``put_tile`` / ``put_tile_signal``. The signal is queued behind the tile on the
peer's in-order SDMA queue and raises a flag in the Iris heap, as xio's ATOMIC packet does. GIN
has no SDMA-side wait (POLL_REGMEM), so where xio enqueues a gated copy ahead of its producer
(GEMM + all-gather), the GIN submit kernel waits for the producer on the GPU instead and runs on
a side stream, concurrently with the GEMM. See docs/conceptual/rccl-gin-sdma-requirements.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

XIO = "xio"
RCCL_GIN = "rccl_gin"
BACKENDS = (XIO, RCCL_GIN)


@dataclass
class GinCopyEngine:
    """What a GIN submit kernel needs, created once per Iris context (see :func:`gin_copy_engine`)."""

    device_comm: object
    rdma_ctx: torch.Tensor
    backend_id: int
    extern_libs: dict
    stream: torch.cuda.Stream
    started: torch.Tensor  # int32[1]: submit-kernel programs that have started, over all launches
    started_target: int = 0

    def launch_submitter(self, launch, num_programs: int) -> None:
        """Run ``launch(started)`` on the side stream after the current stream's work, and make the
        current stream wait until all ``num_programs`` programs of that launch are resident.

        ``launch`` must start a kernel whose every program first does ``tl.atomic_add(started, 1)``.
        The wait is what keeps a GEMM launched next on the current stream from taking every CU
        before the submitter runs: a GEMM that waits on flags only the submitter sets would then
        never finish.
        """
        main = torch.cuda.current_stream()
        self.stream.wait_stream(main)
        with torch.cuda.stream(self.stream):
            launch(self.started)
        self.started_target += num_programs
        _wait_started_kernel[(1,)](self.started, self.started_target, num_warps=1)

    def join(self) -> None:
        """Make the current stream wait for everything launched on the side stream."""
        torch.cuda.current_stream().wait_stream(self.stream)


@triton.jit
def _wait_started_kernel(started, target):
    while tl.load(started, cache_modifier=".cv", volatile=True) < target:
        pass


def resolve_copy_engine_backend(shmem, backend: str | None = None) -> str:
    """The copy-engine backend for ``shmem``: ``backend`` if given, else the one the context was set
    up for. Raises RuntimeError if the context cannot run it."""
    if backend is None:
        if getattr(shmem, "_sdma_ep", None) is not None:
            backend = XIO
        elif getattr(shmem, "rdma", None) is not None:
            backend = RCCL_GIN
        else:
            raise RuntimeError(
                'no copy engine: initialize Iris with engines=("sdma",) (rocm-xio) or engines=("rdma",) '
                "with RCCL's anvil SDMA GIN backend (NCCL_GIN_TYPE=7)"
            )
    if backend not in BACKENDS:
        raise ValueError(f"unknown copy-engine backend {backend!r}; expected one of {BACKENDS}")
    if backend == XIO:
        shmem._require_copy_engine()
    else:
        _require_gin_sdma(shmem)
    return backend


def _require_gin_sdma(shmem) -> None:
    rdma = getattr(shmem, "rdma", None)
    if rdma is None or getattr(rdma, "name", None) != "rccl_gin":
        raise RuntimeError('the rccl_gin copy engine needs iris.iris(..., engines=("rdma",), rdma_backend="rccl_gin")')
    gin_type = rdma.gin_type_name
    if gin_type != "anvil_sdma":
        raise RuntimeError(
            f"the rccl_gin copy engine needs RCCL's anvil SDMA GIN backend (NCCL_GIN_TYPE=7), but RCCL brought up "
            f"{gin_type!r}. Set NCCL_GIN_TYPE=7 and use an RCCL built with the anvil SDMA backend."
        )
    if not all(rdma.direct):
        # anvil SDMA reaches the peers RCCL maps (its load/store team)
        raise RuntimeError("the rccl_gin copy engine needs every peer in RCCL's load/store team (one node)")


def gin_copy_engine(shmem) -> GinCopyEngine:
    """The GIN device comm, kernel context and side stream for ``shmem``, created on first use.

    Collective on first call (it creates a RCCL device communicator), which every copy-engine op
    is anyway. The device comm is released by ``shmem.rdma.close()``.
    """
    engine = getattr(shmem, "_gin_copy_engine", None)
    if engine is None:
        _require_gin_sdma(shmem)
        rdma = shmem.rdma
        # The ops signal heap flags (VA signals), not indexed ones, but RCCL's anvil backend only fuses a
        # signal into the copy's SDMA reservation when the indexed-signal resources exist: keep one.
        dc = rdma.device_comm(signal_count=1)
        engine = GinCopyEngine(
            device_comm=dc,
            rdma_ctx=rdma.device_context(dc),
            backend_id=rdma.BACKEND_ID,
            extern_libs=rdma.extern_libs(),
            stream=torch.cuda.Stream(device=shmem.device),
            started=torch.zeros(1, dtype=torch.int32, device=shmem.device),
        )
        shmem._gin_copy_engine = engine
    return engine
