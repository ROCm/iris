# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Shared helpers for the M1 primitive probes: setup, timeouts, ISA inspection, occupancy."""

import os
import re

import torch
import torch.distributed as dist
import triton
import triton.language as tl

import iris
from iris.mem.utils import read_realtime  # noqa: F401  (re-exported for the probes)

# s_memrealtime ticks per microsecond (100 MHz constant clock).
TICKS_PER_US = 100


def setup(heap_size=1 << 30):
    """Initialise torch.distributed (if the caller has not) and an Iris context."""
    if not dist.is_initialized():
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="gloo")
    return iris.iris(heap_size=heap_size)


def teardown(ctx):
    ctx.barrier()
    if dist.is_initialized():
        dist.destroy_process_group()


@triton.jit
def acquire_load(ptr, SCOPE: tl.constexpr):
    """Acquire load of a flag; atomic add of 0 because tl.load has no ``sem`` argument."""
    return tl.atomic_add(ptr, 0, sem="acquire", scope=SCOPE)


@triton.jit
def _all_lanes_asm(ASM: tl.constexpr):
    """Run ``ASM`` in every lane of every wave (a scalar inline asm is not predicated to one thread)."""
    tl.inline_asm_elementwise(ASM + "\n\tv_mov_b32 $0, 0", "=v", [], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def cta_release_fence():
    """Make every wave's prior global stores visible at system scope before a one-lane release atomic.

    Triton lowers a scalar ``tl.atomic_*`` to one thread; its release fence orders that wave only, so
    stores issued by the other waves of the CTA can still be in flight when the flag lands.
    """
    _all_lanes_asm("buffer_wbl2 sc0 sc1\n\ts_waitcnt vmcnt(0)")
    tl.debug_barrier()


@triton.jit
def cta_acquire_fence():
    """Invalidate caches in every wave after a one-lane acquire, before the CTA reads the payload."""
    tl.debug_barrier()
    _all_lanes_asm("buffer_inv sc0 sc1")


# ---------------------------------------------------------------------------
# ISA inspection
# ---------------------------------------------------------------------------

_ISA_PATTERNS = {
    "buffer_wbl2": r"\bbuffer_wbl2\b[^\n]*",
    "buffer_inv": r"\bbuffer_inv\b[^\n]*",
    "global_wb": r"\bglobal_wb\b[^\n]*",
    "global_inv": r"\bglobal_inv\b[^\n]*",
    "atomic": r"\b(?:global|flat|buffer)_atomic_\w+[^\n]*",
    "s_waitcnt vmcnt(0)": r"\bs_waitcnt\s+vmcnt\(0\)[^\n]*",
    "global_load": r"\bglobal_load_\w+[^\n]*",
    "global_store": r"\bglobal_store_\w+[^\n]*",
}


def isa_summary(asm: str) -> dict:
    """Count fence/cache/atomic instruction forms in AMDGCN text (operands collapsed to their modifiers)."""
    out = {}
    for name, pat in _ISA_PATTERNS.items():
        forms = {}
        for m in re.finditer(pat, asm):
            line = m.group(0).split(";")[0].strip()
            op = line.split()[0]
            mods = " ".join(t for t in line.split() if t in ("sc0", "sc1", "nt", "glc", "slc", "off"))
            key = f"{op} {mods}".strip()
            forms[key] = forms.get(key, 0) + 1
        if forms:
            out[name] = forms
    return out


def kernel_resources(compiled) -> dict:
    """Registers, LDS, spills and the compiler's occupancy estimate for one compiled kernel."""
    asm = compiled.asm["amdgcn"]

    def grab(pat, cast=int):
        m = re.search(pat, asm)
        return cast(m.group(1)) if m else None

    return {
        "n_regs": compiled.n_regs,
        "n_spills": compiled.n_spills,
        "shared": compiled.metadata.shared,
        "num_warps": compiled.metadata.num_warps,
        "vgpr": grab(r"\.vgpr_count:\s+(\d+)"),
        "agpr": grab(r"\.agpr_count:\s+(\d+)"),
        "sgpr": grab(r"\.sgpr_count:\s+(\d+)"),
        "lds_asm": grab(r"\.group_segment_fixed_size:\s+(\d+)"),
        "occupancy_waves_per_simd": grab(r";\s*Occupancy:\s+(\d+)"),
    }


def resident_capacity(res: dict, num_cus: int, lds_per_cu: int = 160 * 1024, simds_per_cu: int = 4) -> dict:
    """Workgroups that can be resident at once, from the compiled kernel's resources (gfx950 defaults).

    waves/SIMD comes from the compiler's ``Occupancy`` line (VGPR+AGPR and waves-per-eu already folded in);
    a workgroup of W waves spreads over the 4 SIMDs, so wg/CU by waves = floor(4 * occ / W).
    """
    occ = res["occupancy_waves_per_simd"] or 8
    w = res["num_warps"]
    by_waves = (simds_per_cu * occ) // w
    lds = res["shared"] or 0
    by_lds = lds_per_cu // lds if lds else by_waves
    per_cu = min(by_waves, by_lds)
    return {"per_cu_by_waves": by_waves, "per_cu_by_lds": by_lds, "per_cu": per_cu, "total": per_cu * num_cus}


def num_cus():
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
