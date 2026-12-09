# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Advanced Micro Devices, Inc. All rights reserved.

"""
Workspace management for fused GEMM+CCL operations.
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import torch


@dataclass
class FusedWorkspace:
    """
    Workspace for fused GEMM+CCL operations.

    This class holds temporary buffers and metadata needed for fused operations.
    Buffers are allocated lazily and reused across calls when shapes match.

    Attributes:
        operation: Operation type ("matmul_all_reduce", "all_gather_matmul", etc.)
        shape: Problem dimensions (M, N, K)
        dtype: Data type of tensors
        world_size: Number of ranks in the communicator
        variant: Algorithm variant (for operations that support multiple variants)

        # Temporary buffers
        aux_buffer: Generic auxiliary buffer for intermediate results (gathered data, temp results, etc.)
        locks: Lock array for spinlock synchronization
        inbox, staging, arrivals, calls, publish_tickets, strip_counters, partition_counters, rs_key:
            buffers and counters of matmul_reduce_scatter (counters only grow, so pass the workspace
            back in)

        prepared: Whether workspace has been initialized for current operation
    """

    operation: str = ""
    shape: Tuple[int, int, int] = ()  # (M, N, K)
    dtype: Optional[torch.dtype] = None
    world_size: int = 1
    variant: str = ""

    # Temporary buffers (allocated as needed)
    aux_buffer: Optional[torch.Tensor] = None  # Generic buffer for intermediate results
    locks: Optional[torch.Tensor] = None  # Synchronization primitives

    # matmul_reduce_scatter
    inbox: Optional[torch.Tensor] = None  # Symmetric bytes, two halves: every rank's partials of this rank's rows
    staging: Optional[torch.Tensor] = None  # Local bytes, two halves (engine="sdma"): partials for other ranks
    arrivals: Optional[torch.Tensor] = None  # Symmetric: per source rank, one per call
    calls: Optional[torch.Tensor] = None  # Calls published so far, on the device
    publish_tickets: Optional[torch.Tensor] = None
    strip_counters: Optional[torch.Tensor] = None
    partition_counters: Optional[torch.Tensor] = None
    rs_key: Optional[tuple] = None

    # Copy-engine workspace
    completion_signals: Optional[torch.Tensor] = None  # (world_size,) sender-completion slots

    # Launch-wave copy-engine metadata
    wave_tile_counts: Optional[torch.Tensor] = None
    wave_transfer_offsets: Optional[torch.Tensor] = None
    wave_transfer_counts: Optional[torch.Tensor] = None
    transfer_row_offsets: Optional[torch.Tensor] = None
    transfer_col_offsets: Optional[torch.Tensor] = None
    transfer_width_bytes: Optional[torch.Tensor] = None
    transfer_heights: Optional[torch.Tensor] = None

    # Selector/config-based variants (matmul_all_reduce_copy_engine)
    selector: Optional[object] = None
    config: Optional[object] = None
    launch_params: Optional[dict] = None  # Cached constexpr launch metadata derived during preamble
    selector_fallback: bool = False

    # matmul_all_reduce_copy_engine: push variants
    a_inbox: Optional[torch.Tensor] = None  # Receiver-side inbox/reduction buffer
    signal_flags: Optional[torch.Tensor] = None  # (world_size, world_size, m_tiles, k_tiles)
    barrier_signals: Optional[torch.Tensor] = None  # Small device-side barrier state
    owner_last_wave: Optional[torch.Tensor] = None
    transfer_plan_key: Optional[tuple] = None
    transfers_by_owner_wave: Optional[object] = None
    wave_tile_counts_host: Optional[object] = None
    owner_last_wave_host: Optional[object] = None
    num_transfer_waves: int = 0
    num_transfer_flags: int = 0
    batch_tiles_per_xcd: int = 0
    max_rects_per_owner_wave: int = 0
    num_transfers: int = 0
    compact_xcd_schedule: Optional[object] = None

    prepared: bool = False

    def matches(
        self,
        operation: str,
        shape: Tuple[int, int, int],
        dtype: torch.dtype,
        world_size: int,
        variant: str = "",
    ) -> bool:
        """
        Check if workspace can be reused for the given parameters.

        Args:
            operation: Operation type
            shape: Problem dimensions (M, N, K)
            dtype: Data type
            world_size: Number of ranks
            variant: Algorithm variant

        Returns:
            True if workspace matches and can be reused
        """
        return (
            self.operation == operation
            and self.shape == shape
            and self.dtype == dtype
            and self.world_size == world_size
            and self.variant == variant
            and self.prepared
        )

    def reset(self):
        """Mark workspace as unprepared (buffers will be re-initialized next time)."""
        self.prepared = False

    def clear(self):
        """Free all allocated buffers."""
        self.aux_buffer = None
        self.locks = None
        self.inbox = self.staging = self.arrivals = self.calls = self.publish_tickets = None
        self.strip_counters = self.partition_counters = None
        self.rs_key = None
        self.completion_signals = None
        self.wave_tile_counts = None
        self.wave_transfer_offsets = None
        self.wave_transfer_counts = None
        self.transfer_row_offsets = None
        self.transfer_col_offsets = None
        self.transfer_width_bytes = None
        self.transfer_heights = None
        self.prepared = False
