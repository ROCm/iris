# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""
Model shapes and deterministic MoE inputs (activations + top-k routing).

The routing modes and the random-number stream follow aiter's MegaMoEV2 bench
(``op_tests/multigpu_tests/bench_mega_moe_v2.py``, ``make_inputs``), so the same
``(seed, rank)`` gives the same ``x`` and, when ``topk <= world`` for the
rank-balanced modes, the same routing as the aiter bench. Two differences:

* **Deterministic tie-breaking.** ``torch.topk`` does not define the order of equal
  scores, and exact float32 ties at the top-k boundary made the aiter bench route a
  token differently between processes. Here every top-k is a *stable* descending
  sort: among equal scores the lower index wins.
* **Small worlds.** The rank-balanced modes pick ``topk`` distinct destination ranks,
  which needs ``topk <= world``. For dev runs (EP2/EP4 with top-6) slots wrap around
  the ranks instead, and each extra slot on a rank gets a distinct cold expert, so a
  token never names the same expert twice.

Inputs are generated from ``seed + rank`` on the device, so any rank can regenerate
any other rank's tokens and routing without communication.
"""

from dataclasses import dataclass

import torch

ROUTES = ("uniform", "hot-rank0", "rank-balanced-hot", "rank-balanced-last", "rank-mixed-skew")
DEFAULT_SEED = 1234  # aiter bench: torch.Generator(...).manual_seed(1234 + rank)
DEFAULT_HOT_BIAS = 0.6  # aiter bench: --hot-bias default


@dataclass(frozen=True)
class MoEShape:
    hidden: int  # model_dim, K of GEMM1, N of GEMM2
    inter: int  # inter_dim; GEMM1 N = 2 * inter (gate + up), GEMM2 K = inter
    experts: int  # global expert count
    topk: int
    swiglu_limit: float = 10.0  # <= 0 means no clamp (MegaMoEV2 convention)

    def local_experts(self, world: int) -> int:
        if self.experts % world:
            raise ValueError(f"experts={self.experts} not divisible by world={world}")
        return self.experts // world


# DeepSeek-V4-like shape used by the MegaMoEV2 benchmarks (bench_mega_moe_v2.py: MODEL_DIM..SWIGLU_LIMIT).
DSV4 = MoEShape(hidden=7168, inter=3072, experts=384, topk=6, swiglu_limit=10.0)
# Small shape for tests: divisible by EP 1/2/4/8, gate values large enough to hit the clamp sometimes.
SMALL = MoEShape(hidden=256, inter=128, experts=32, topk=6, swiglu_limit=4.0)


def stable_topk(scores: torch.Tensor, k: int):
    """Top-k along the last dim with deterministic tie-breaking (lower index first)."""
    values, idx = torch.sort(scores, dim=-1, descending=True, stable=True)
    return values[..., :k], idx[..., :k]


def _distinct_cold(tokens, world, local_experts, hot_expert, max_slots, generator, device):
    """Per (token, destination), a random order of the local experts other than ``hot_expert``."""
    cold = torch.rand((tokens, world, local_experts), device=device, generator=generator)
    cold[..., hot_expert] = 2.0  # sorts last; never taken unless every other expert is used
    order = torch.sort(cold, dim=-1, stable=True).indices
    return order[..., :max_slots]


def make_inputs(
    tokens: int,
    rank: int,
    world: int,
    shape: MoEShape,
    route: str = "uniform",
    *,
    seed: int = DEFAULT_SEED,
    hot_bias: float = DEFAULT_HOT_BIAS,
    device=None,
    dtype=torch.bfloat16,
):
    """Activations and routing of ``rank``'s tokens.

    Returns ``(x [tokens, hidden] bf16, weights [tokens, topk] fp32, ids [tokens, topk] int32)``.
    ``weights`` is the softmax over the selected scores (as in aiter's bench); ids are global
    expert ids, expert ``e`` lives on rank ``e // local_experts``.
    """
    if route not in ROUTES:
        raise ValueError(f"unknown route {route!r}; choose from {ROUTES}")
    device = torch.device(device if device is not None else "cuda")
    experts, topk = shape.experts, shape.topk
    local_experts = shape.local_experts(world)
    generator = torch.Generator(device=device).manual_seed(seed + rank)
    x = torch.randn((tokens, shape.hidden), dtype=dtype, device=device, generator=generator)
    scores = torch.randn((tokens, experts), dtype=torch.float32, device=device, generator=generator)
    if route == "hot-rank0":
        scores[:, :local_experts] += hot_bias
    values, ids = stable_topk(scores, topk)
    if route in ("rank-balanced-hot", "rank-balanced-last", "rank-mixed-skew"):
        destination_scores = torch.rand((tokens, world), device=device, generator=generator)
        dest_order = stable_topk(destination_scores, world)[1]
        if topk <= world:
            destination = dest_order[:, :topk]
        else:
            destination = dest_order[:, torch.arange(topk, device=device) % world]
        if route == "rank-balanced-last":
            hot = torch.ones_like(destination, dtype=torch.bool)
        elif route == "rank-mixed-skew":
            hot = destination < world // 2
        else:
            hot = torch.rand((tokens, topk), device=device, generator=generator) < hot_bias
        hot_expert = local_experts - 1 if route == "rank-balanced-last" else 0
        if topk <= world:
            # Same draws as aiter (cold in [1, local_experts)); destinations are distinct.
            cold_expert = torch.randint(1, local_experts, (tokens, topk), device=device, generator=generator)
            local = torch.where(hot, hot_expert, cold_expert)
        else:
            occurrence = torch.arange(topk, device=device) // world  # n-th slot on the same rank
            max_slots = -(-topk // world)
            if max_slots > local_experts:
                raise ValueError(f"topk={topk} needs more than {local_experts} experts per rank at world={world}")
            cold = _distinct_cold(tokens, world, local_experts, hot_expert, max_slots, generator, device)
            cold_expert = torch.gather(cold, 1, destination[:, :, None].expand(-1, -1, max_slots))
            cold_expert = cold_expert.gather(2, occurrence[None, :, None].expand(tokens, -1, 1)).squeeze(2)
            # Only the first slot on a rank may take the hot expert; the cold order excludes it,
            # so later slots stay distinct from it and from each other.
            first = (occurrence == 0)[None, :]
            local = torch.where(hot & first, hot_expert, cold_expert)
            # A hot first slot leaves cold[0] unused; cold[n] for n >= 1 still differs from it.
        ids = destination * local_experts + local
        values = torch.randn((tokens, topk), dtype=torch.float32, device=device, generator=generator)
    return x.contiguous(), values.softmax(dim=-1).contiguous(), ids.to(torch.int32).contiguous()


def tokens_per_rank(world: int, tokens: int | list[int]) -> list[int]:
    """Expand a scalar token count to every rank, or check an explicit per-rank list."""
    if isinstance(tokens, int):
        return [tokens] * world
    if len(tokens) != world:
        raise ValueError(f"need {world} token counts, got {len(tokens)}")
    return list(tokens)


def routing_histogram(ids: torch.Tensor, shape: MoEShape, world: int) -> torch.Tensor:
    """Rows per (destination rank, local expert) for one source rank: int64 [world, local_experts]."""
    valid = ids[ids >= 0].long()
    counts = torch.bincount(valid, minlength=shape.experts)
    return counts.view(world, shape.local_experts(world))
