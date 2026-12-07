#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# The batch script launch.sh submits. Arguments are passed to node.sh
# (--image-only, or --run <command...>), which runs once per node as a job step.

cd "${IRIS_CLUSTER_CHECKOUT:?set by launch.sh}" || exit 1
RESULTS=${IRIS_CLUSTER_RESULTS:?set by launch.sh}

# launch.sh cancels this job when its workflow is cancelled, but only if it is
# still alive to do so. It touches $RESULTS/heartbeat every ~20 s while it waits;
# if that stops for IRIS_CLUSTER_HEARTBEAT_LIMIT seconds (default 300, well past
# shared-filesystem attribute caching), nobody is waiting for this job: cancel it
# rather than hold the nodes until the time limit.
watchdog() {
    local limit=${IRIS_CLUSTER_HEARTBEAT_LIMIT:-300} age
    while sleep 30; do
        age=$(( $(date +%s) - $(stat -c %Y "$RESULTS/heartbeat" 2>/dev/null || echo 0) ))
        if [ "$age" -gt "$limit" ]; then
            echo "[job] no heartbeat from launch.sh for ${age}s; cancelling job ${SLURM_JOB_ID:?}"
            scancel "$SLURM_JOB_ID"
            return
        fi
    done
}
watchdog &
WATCHDOG=$!
trap 'kill "$WATCHDOG" 2>/dev/null' EXIT

# First, every node checks that its GPUs are free and its Docker works; if one
# is busy or broken, stop here rather than leave the other nodes waiting for it.
# launch.sh reads which, and resubmits without it.
srun --ntasks-per-node=1 --label bash .github/scripts/cluster/node.sh --preflight
# srun's exit status has not reflected a failed task (it returned 0 after one
# exited 75), so go by the result files the nodes write instead.
if grep -qsE '^(busy|broken) ' "$RESULTS"/node*.rc; then
    exit 75
fi
# Then every node gets the image, as its own step: a node loading the saved
# image can take minutes longer than one that already has it, and on multiple
# nodes the first one ready would otherwise start alone and wait for the rest.
if [ "${1:-}" != "--image-only" ]; then
    srun --ntasks-per-node=1 --label bash .github/scripts/cluster/node.sh --image-only
    if [ "$(cat "$RESULTS"/node*.rc 2>/dev/null | grep -c '^0$')" != "${SLURM_NNODES:?}" ]; then
        echo "[job] the image did not reach every node"
        exit 1
    fi
    rm -f "$RESULTS"/node*.rc
fi
srun --ntasks-per-node=1 --label bash .github/scripts/cluster/node.sh "$@"
