# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Entry point of the ranks that test_device_placement.py spawns.

Deliberately free of Iris imports. A spawned process re-imports the module of its target function before calling
it, and importing Iris imports tritonBLAS, which initializes HIP and allocates buffers on the current device at
import time. Both have to wait until this process has set up its device visibility and knows its GPU.
"""

import importlib
import os

import torch


def placed_rank(rank, test_module, bus_ids, gpus, allocator_type, engines, reverse_visibility, store_path):
    # The spawned world must not join the runner's torchrun store or inherit its rank variables.
    for name in ("TORCHELASTIC_USE_AGENT_STORE", "IRIS_ALLOCATOR", "RANK", "LOCAL_RANK", "WORLD_SIZE"):
        os.environ.pop(name, None)
    visible = list(range(len(bus_ids)))
    if reverse_visibility and rank % 2:
        # This rank numbers the GPUs in the opposite order, so device ordinals differ between the ranks.
        # Set before anything initializes HIP in this process, which reads it once.
        parent = os.environ.get("HIP_VISIBLE_DEVICES")
        parent = parent.split(",") if parent else [str(i) for i in visible]
        os.environ["HIP_VISIBLE_DEVICES"] = ",".join(reversed(parent))
        visible.reverse()
    ordinal = {physical: local for local, physical in enumerate(visible)}
    gpu = ordinal[gpus[rank]]
    assert torch.cuda.get_device_properties(gpu).pci_bus_id == bus_ids[gpus[rank]]

    # Import the test module (and with it Iris and tritonBLAS) with this rank's GPU current, so import-time
    # allocations land there; the previous device is restored, so Iris still has to select the GPU itself.
    with torch.cuda.device(gpu):
        module = importlib.import_module(test_module)
    module.run_placed_rank(rank, gpu, ordinal, gpus, allocator_type, engines, store_path)
