#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Advanced Micro Devices, Inc. All rights reserved.
#
# Run Iris tests in a container with automatic GPU allocation
# Usage: run_tests.sh <test_dir> <num_ranks> [gpu_devices] [install_method]
#   test_dir: subdirectory under tests/ (e.g., examples, unittests, ccl)
#   num_ranks: number of GPU ranks (1, 2, 4, or 8)
#   gpu_devices: comma-separated GPU device IDs (optional, if not provided will use allocator)
#   install_method: pip install method - "git", "editable", or "install" (optional, default: "editable")
#     - "git": pip install 'iris[sdma] @ git+https://github.com/${{ github.repository }}.git@${{ github.sha }}'
#     - "editable": pip install -e '.[sdma]'
#     - "install": pip install '.[sdma]'
#
# CONTAINER_IMAGE, if set, selects the container image (e.g. the nightly Triton
# image) instead of the one container_build.sh produced.
#
# A test file that needs environment variables of its own declares them on a
# line of the form
#   # iris-ci-env: KEY=VALUE [KEY=VALUE ...]
# and they are set for that file's run only. Only KEY=VALUE words are accepted.
#
# tests/unittests files run in one pytest session per rank count, except files
# with iris-ci-env or a line starting with '# iris-ci-isolate', which run in a
# process of their own (as do the files in every other test directory).

set -e

TEST_DIR=$1
NUM_RANKS=$2
GPU_DEVICES=${3:-${GPU_DEVICES:-""}}
INSTALL_METHOD=${4:-"editable"}

if [ -z "$TEST_DIR" ] || [ -z "$NUM_RANKS" ]; then
    echo "[ERROR] Missing required arguments"
    echo "Usage: $0 <test_dir> <num_ranks> [gpu_devices] [install_method]"
    echo "  test_dir: examples, unittests, context, ccl, or ops"
    echo "  num_ranks: 1, 2, 4, or 8"
    echo "  install_method: git, editable, or install (default: editable)"
    exit 1
fi

# Validate test directory
if [ ! -d "tests/$TEST_DIR" ]; then
    echo "[ERROR] Test directory tests/$TEST_DIR does not exist"
    exit 1
fi

# Validate install method
if [ "$INSTALL_METHOD" != "git" ] && [ "$INSTALL_METHOD" != "editable" ] && [ "$INSTALL_METHOD" != "install" ]; then
    echo "[ERROR] Invalid install_method: $INSTALL_METHOD"
    echo "  Must be one of: git, editable, install"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# GPU_DEVICES is set by gpu_task_queue.py, or passed as an argument
if [ -z "$GPU_DEVICES" ]; then
    echo "[RUN-TESTS] WARNING: No GPUs allocated. GPU_DEVICES not set."
    echo "[RUN-TESTS] Tests may fail if they require GPUs."
fi

# Build GPU and image arguments
GPU_ARG=""
if [ -n "$GPU_DEVICES" ]; then
    GPU_ARG="--gpus $GPU_DEVICES"
fi
IMAGE_ARG=()
if [ -n "$CONTAINER_IMAGE" ]; then
    IMAGE_ARG=(--image "$CONTAINER_IMAGE")
fi

# Build install command based on method
INSTALL_CMD=""
if [ "$INSTALL_METHOD" = "git" ]; then
    # For git install, we need the repository and SHA from environment or use defaults
    REPO=${GITHUB_REPOSITORY:-"ROCm/iris"}
    SHA=${GITHUB_SHA:-"HEAD"}
    INSTALL_CMD="pip install 'iris[sdma] @ git+https://github.com/${REPO}.git@${SHA}'"
elif [ "$INSTALL_METHOD" = "editable" ]; then
    INSTALL_CMD="pip install -e '.[sdma]'"
elif [ "$INSTALL_METHOD" = "install" ]; then
    INSTALL_CMD="pip install '.[sdma]'"
fi

# Run tests in container
EXIT_CODE=0
# shellcheck disable=SC2086
"$SCRIPT_DIR/container_exec.sh" "${IMAGE_ARG[@]}" $GPU_ARG "
    set -e
    
    echo \"Triton version: \$(pip show triton 2>/dev/null | grep Version || echo unknown)\"
    echo \"Installing iris using method: $INSTALL_METHOD\"
    $INSTALL_CMD
    
    # Split the files: unittests share one pytest session per rank count, since
    # starting torchrun and initializing every rank per file costs about a
    # third of the run. Files that set iris-ci-env, or carry an
    # '# iris-ci-isolate' line (they need a fresh process, e.g. a fresh
    # symmetric heap), still run on their own, as does every file elsewhere.
    batch=()
    single=()
    for test_file in tests/$TEST_DIR/test_*.py; do
        [ -f \"\$test_file\" ] || continue
        file_env=\$(sed -n 's/^# iris-ci-env: *//p' \"\$test_file\" | tr '\\n' ' ')
        for kv in \$file_env; do
            if ! [[ \"\$kv\" =~ ^[A-Z_][A-Z0-9_]*=[A-Za-z0-9_.,:/=-]*$ ]]; then
                echo \"[ERROR] \$test_file: bad iris-ci-env entry '\$kv'\"; exit 1
            fi
        done
        if [ \"$TEST_DIR\" = unittests ] && [ -z \"\$file_env\" ] && ! grep -q '^# iris-ci-isolate' \"\$test_file\"; then
            batch+=(\"\$test_file\")
        else
            single+=(\"\$test_file\")
        fi
    done

    # Run everything and fail at the end, so one failure does not hide others.
    status=0
    if [ \${#batch[@]} -gt 0 ]; then
        echo \"Testing: \${#batch[@]} files in one session with $NUM_RANKS ranks (install: $INSTALL_METHOD)\"
        torchrun --rdzv-backend=c10d --rdzv-endpoint=localhost:0 --nnodes=1 --nproc_per_node=$NUM_RANKS tests/run_tests_distributed.py \"\${batch[@]}\" -v --tb=short --durations=10 || status=1
    fi
    for test_file in \"\${single[@]}\"; do
        echo \"Testing: \$test_file with $NUM_RANKS ranks (install: $INSTALL_METHOD)\"
        file_env=\$(sed -n 's/^# iris-ci-env: *//p' \"\$test_file\" | tr '\\n' ' ')
        if [ -n \"\$file_env\" ]; then echo \"  with \$file_env (iris-ci-env)\"; fi
        env \$file_env torchrun --rdzv-backend=c10d --rdzv-endpoint=localhost:0 --nnodes=1 --nproc_per_node=$NUM_RANKS tests/run_tests_distributed.py \"\$test_file\" -v --tb=short --durations=10 || status=1
    done
    exit \$status
" || { EXIT_CODE=$?; }

# GPU cleanup is now handled by workflow-level release_gpus.sh step
exit $EXIT_CODE