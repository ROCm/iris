# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def benchmark_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmark" / "ops"))


@pytest.mark.parametrize("m,bm,gm", [(128, 128, 1), (512, 256, 2), (768, 256, 1), (2048, 256, 4)])
def test_mi355x_ag_mm_heuristic(m, bm, gm):
    from all_gather_matmul.auto_config import select_ag_mm_config

    config = select_ag_mm_config(m, 7168, 2048, world_size=2, arch="mi355x").to_fused_config()
    assert (config.block_size_m, config.group_size_m) == (bm, gm)


@pytest.mark.parametrize("m", [128, 32768, 33024])
def test_mi300x_ag_mm_fetch_stages_have_complete_groups(m):
    from all_gather_matmul.auto_config import select_ag_mm_config

    result = select_ag_mm_config(m, 7168, 2048, world_size=8, arch="mi300x")
    config = result.to_fused_config()
    assert m % (config.block_size_m * config.group_size_m * result.hbm_buffer_params["num_fetch_stages"]) == 0


@pytest.mark.parametrize("arch,m,n,k", [("mi355x", 33024, 8192, 8192), ("mi300x", 131072, 16384, 16384)])
def test_nearest_and_exact_tunings_cannot_leave_a_partial_fetch_group(arch, m, n, k):
    from all_gather_matmul.auto_config import select_ag_mm_config

    result = select_ag_mm_config(m, n, k, world_size=8, arch=arch)
    config = result.to_fused_config()
    assert m % (config.block_size_m * config.group_size_m * result.hbm_buffer_params["num_fetch_stages"]) == 0


def test_disabled_hbm_benchmark_is_skipped(monkeypatch):
    from bench_all_gather_matmul import all_gather_matmul_hbm_buffer
    from iris.bench._core import State, _SkipCombination

    monkeypatch.setenv("IRIS_GPU_ARCH", "mi300x")
    ctx = SimpleNamespace(get_num_ranks=lambda: 2, get_rank=lambda: 0)
    state = State({"M": 128, "N": 7168, "K": 2048, "dtype": "fp16"}, 0, 1)
    with pytest.raises(_SkipCombination, match="Disabled by config"):
        all_gather_matmul_hbm_buffer(state, ctx)


@pytest.mark.parametrize("variant", ["two_shot", "two_shot_gpu_init"])
def test_copy_engine_layout_preserves_posting_mode(variant):
    from bench_matmul_all_reduce_copy_engine import _select_layout

    assert _select_layout(variant, world_size=2, num_xcds=8) == f"{variant}_row_major"
    assert _select_layout(variant, world_size=8, num_xcds=8) == variant
    assert _select_layout(variant, world_size=2, num_xcds=2) == variant


def test_boolean_axis_override():
    from iris.bench._runner import _parse_axis_values

    assert _parse_axis_values("False,true", "prepost") == [False, True]


def test_sweep_selects_one_posting_mode_and_reports_failures(tmp_path, monkeypatch):
    import model_sweep

    # Echo the actual child arguments without running any GPU kernels.
    child = tmp_path / "child.py"
    child.write_text("""\
import json
import sys

args = dict(arg.split("=", 1) for arg in sys.argv[1:])
assert (args["--n_warmup"], args["--n_repeat"]) == ("0", "1")
with open(args["--benchmark_out"], "w") as out:
    json.dump([{"gpu_time_ms": 1, "counters": {"posted": int(args["--axis_prepost"])}}], out)
""")
    operation = "matmul_all_reduce"
    expected = {
        "copy_engine_device_two_shot": 0,
        "copy_engine_device_two_shot_gpu_init": 0,
        "copy_engine_device_two_shot_prepost": 1,
    }
    configs = model_sweep.BENCHMARK_CONFIGS[operation]
    benchmarks = {key: {**configs[key], "script": str(child)} for key in expected}
    monkeypatch.setitem(model_sweep.BENCHMARK_CONFIGS, operation, benchmarks)
    monkeypatch.setattr(model_sweep, "PROJECT_ROOT", tmp_path)
    output = tmp_path / "results.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "model_sweep",
            "--operation",
            operation,
            "--models",
            "llama3_70b",
            "--batch-sizes",
            "128",
            "--n-warmup",
            "0",
            "--n-repeat",
            "1",
            "--output",
            str(output),
        ],
    )
    assert model_sweep.main() == 0
    for row in json.loads(output.read_text()):
        assert {key: result["posted"] for key, result in row["benchmarks"].items()} == expected

    child.write_text("raise SystemExit(2)")
    assert model_sweep.main() == 1
    for row in json.loads(output.read_text()):
        assert all(result["status"] == "FAILED" for result in row["benchmarks"].values())
