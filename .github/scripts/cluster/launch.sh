#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Entry point for CI jobs on a Slurm cluster, run on the GitHub runner's host.
# The runner does no GPU work: it submits a batch job (job.sh), which runs
# <command> once per node, inside the CI image (node.sh), in the checkout. The
# checkout must be on a filesystem the compute nodes share with this host. It
# then follows the job's log until the job ends, and exits 0 only if <command>
# exited 0 on every node.
#
# Usage: launch.sh <nodes> <time limit> <command...>
#   e.g. launch.sh 1 2:00:00 bash .github/scripts/run_ccl_benchmark.sh 8 bf16 1024 4096 20
#
# Submitted with sbatch and polled, rather than run under a foreground srun or
# `sbatch --wait`: a scheduler client held open for the whole run has been seen
# to be cut off after a few minutes, which ends the job as a timeout.
#
# Scheduler settings come from the environment -- on a self-hosted runner, the
# .env file in its install directory -- rather than naming a site's accounts in
# the repository (GitHub withholds repository variables from fork PRs):
#   IRIS_CLUSTER_ACCOUNT    Slurm account (-A)              required
#   IRIS_CLUSTER_QOS        Slurm QoS (--qos)               required
#   IRIS_CLUSTER_PARTITION  Slurm partition (-p)            default: the cluster's default
#   IRIS_CLUSTER_GRES       GPUs per node (--gres)          default: gpu:8
#   IRIS_CLUSTER_CACHE      shared dir for the saved image (see node.sh)
#   IRIS_CLUSTER_ENV        the site's RCCL settings, as space-separated
#                           KEY=VALUE pairs (NCCL_*/RCCL_* only), e.g. which NICs
#                           and RoCE GID index to use, plus what its RDMA can do
#                           (IRIS_WIDE_EP_*, IRIS_RCCL_GIN_*, e.g.
#                           IRIS_WIDE_EP_COMPLETION=flags where the NIC cannot
#                           complete atomics on GPU memory). They reach the command.
#
# If the image is not saved yet, it has to be built first (the build compiles
# Triton). A 1-node job builds it in place, then runs the command on the same
# node, with its time limit raised to IRIS_CLUSTER_BUILD_TIME (default 1:30:00)
# if that is longer. A multi-node job first builds it in a separate 1-node job,
# so that the other nodes are not held while one of them builds.
#
# A cancelled workflow signals this script, which cancels the job; node.sh's
# container goes with it.

set -euo pipefail

if [ $# -lt 3 ]; then
    echo "usage: launch.sh <nodes> <time limit> <command...>" >&2
    exit 2
fi
NODES=$1 TIME=$2
shift 2
[[ "$NODES" =~ ^[1-9][0-9]*$ ]] || { echo "[launch] nodes must be a positive integer, got '$NODES'" >&2; exit 2; }

cd "$(git rev-parse --show-toplevel)"
export IRIS_CLUSTER_CHECKOUT=$PWD

: "${IRIS_CLUSTER_ACCOUNT:?set IRIS_CLUSTER_ACCOUNT (Slurm account)}"
: "${IRIS_CLUSTER_QOS:?set IRIS_CLUSTER_QOS (Slurm QoS)}"
# Split on whitespace only: values such as interface filters may hold * or ?,
# which must not expand against files in the checkout.
read -r -a env_pairs <<< "${IRIS_CLUSTER_ENV:-}"
for kv in "${env_pairs[@]}"; do
    if [[ ! "$kv" =~ ^((NCCL|RCCL)_|IRIS_(WIDE_EP|RCCL_GIN)_)[A-Z0-9_]+=[^[:space:]]*$ ]]; then
        echo "[launch] IRIS_CLUSTER_ENV: '$kv' is not an NCCL_*/RCCL_*/IRIS_WIDE_EP_*/IRIS_RCCL_GIN_* KEY=VALUE pair" >&2
        exit 1
    fi
    export "${kv?}"
done
LOGS="$PWD/.cluster-logs"
mkdir -p "$LOGS"

args=(
    --ntasks-per-node=1
    -A "$IRIS_CLUSTER_ACCOUNT" --qos="$IRIS_CLUSTER_QOS"
    --gres="${IRIS_CLUSTER_GRES:-gpu:8}"
    -c "${IRIS_CLUSTER_CPUS:-64}"
    -J "iris-ci-${GITHUB_RUN_ID:-manual}"
)
if [ -n "${IRIS_CLUSTER_PARTITION:-}" ]; then
    args+=(-p "$IRIS_CLUSTER_PARTITION")
fi

JOB="" TAILER=""
cancel() {
    if [ -n "$JOB" ]; then
        echo "[launch] cancelling job $JOB"
        scancel "$JOB" || true
    fi
    [ -n "$TAILER" ] && kill "$TAILER" 2>/dev/null
    exit 143
}
trap cancel TERM INT

# nap <seconds>: a sleep a signal interrupts. bash runs a trap only once the
# foreground command returns, and a cancelled workflow is killed outright a few
# seconds after it is signalled, so a plain `sleep 20` could outlast that grace
# period and leave the job running.
nap() {
    sleep "$1" &
    wait $!
}

# The job also watches a heartbeat file this script touches on every poll
# (job.sh): if this script dies without cancelling it -- killed outright, or
# the runner's host goes away -- the job cancels itself.
heartbeat() {
    touch "$IRIS_CLUSTER_RESULTS/heartbeat" 2>/dev/null || true
}

# job_state <id>: the job's state from the accounting record; failing that,
# from the queue (where a finished job no longer appears); or empty.
job_state() {
    local state
    state=$(sacct -j "$1" -n -o State 2>/dev/null | awk 'NF { print $1; exit }')
    if [ -z "$state" ]; then
        state=$(squeue -h -j "$1" -o %T 2>/dev/null | awk 'NF { print $1; exit }')
    fi
    echo "$state"
}

# launch_failure <squeue reason>: whether a pending job's reason says the
# scheduler placed it on a node that then could not start it. A node whose agent
# does not answer still shows as idle, so the scheduler keeps placing jobs there;
# each such job sits pending ~5 min, then is requeued with, e.g.,
#   JobLaunchFailure (dispatch confirmation failed (0/1 confirmed): 1 agent timed out)
# or a "prolog failure" in place of the agent timeout.
launch_failure() {
    [[ "$1" == *JobLaunchFailure* || "$1" == *"dispatch confirmation failed"* || "$1" == *"prolog failure"* ]]
}

# exclude <nodes>: add a node or hostlist to EXCLUDE, once.
exclude() {
    case ",$EXCLUDE," in
        *",$1,"*) ;;
        *) EXCLUDE="${EXCLUDE:+$EXCLUDE,}$1" ;;
    esac
}

# run_job <nodes> <time> <node.sh args...>: submit job.sh, follow its log, and
# return 0 only if every node reported exit code 0; 2 if some node was busy or
# its Docker broken, 3 if the job could not be started on the node(s) it was
# placed on (either way those nodes are added to EXCLUDE); else 1. Each node writes
# its own result file, since the scheduler has reported a job whose steps
# failed as COMPLETED with exit code 0.
run_job() {
    local nodes=$1 time=$2; shift 2
    local log tailer state
    export IRIS_CLUSTER_RESULTS
    IRIS_CLUSTER_RESULTS=$(mktemp -d "$LOGS/results.XXXXXX")
    heartbeat
    local exclude=()
    if [ -n "$EXCLUDE" ]; then
        exclude=(-x "$EXCLUDE")
    fi
    JOB=$(sbatch --parsable -N "$nodes" -t "$time" "${args[@]}" "${exclude[@]}" \
        -o "$LOGS/job-%j.log" .github/scripts/cluster/job.sh "$@")
    JOB=${JOB%%;*}
    log="$LOGS/job-$JOB.log"
    echo "[launch] job $JOB: $nodes node(s), limit $time, log $log"
    touch "$log"
    # The job's log, plus each node's command output (node.sh), which the
    # scheduler would otherwise hold until the step ends.
    local outs=() n
    for ((n = 0; n < nodes; n++)); do
        outs+=("$IRIS_CLUSTER_RESULTS/node$n.out")
    done
    tail -q -n +1 -F "$log" "${outs[@]}" 2>/dev/null &
    tailer=$!
    TAILER=$tailer
    local unknown=0 placed="" planned="" detail reason bad_nodes=""
    while :; do
        heartbeat
        state=$(job_state "$JOB")
        case "$state" in
            PENDING)
                unknown=0
                # While pending, remember the node(s) the scheduler placed the
                # job on: once it bounces off them, the requeued job no longer
                # names them. A placement can fail within seconds, so poll
                # often here, and also note the node the scheduler plans to use
                # (SchedNodeList), the best guess when the placement itself was
                # never seen.
                detail=$(squeue -h -j "$JOB" -o '%R|%N' 2>/dev/null | head -n 1)
                reason=${detail%%|*}
                if [ -n "${detail#*|}" ]; then placed=${detail#*|}; fi
                if [ -z "$placed" ]; then
                    detail=$(scontrol show job "$JOB" 2>/dev/null | grep -o 'SchedNodeList=[^ ]*' | head -n 1)
                    detail=${detail#SchedNodeList=}
                    if [ -n "$detail" ] && [ "$detail" != "(null)" ]; then planned=$detail; fi
                fi
                if launch_failure "$reason"; then
                    bad_nodes=${placed:-$planned}
                    echo "[launch] job $JOB could not start on ${bad_nodes:-the node it was placed on}$([ -z "$placed" ] && [ -n "$planned" ] && echo ' (planned node; the placement itself was not seen)'): $reason"
                    scancel "$JOB" || true
                    state=LAUNCH_FAILED
                    break
                fi
                nap 5
                ;;
            RUNNING|CONFIGURING|COMPLETING|SUSPENDED|REQUEUED) unknown=0; nap 20 ;;
            "")
                # Neither accounting nor the queue knows the job: give a
                # just-submitted job a few minutes to appear, then give up
                # rather than wait for the workflow's timeout.
                unknown=$((unknown + 1))
                if [ "$unknown" -ge 15 ]; then
                    state="UNKNOWN"
                    echo "[launch] job $JOB is in neither sacct nor squeue; giving up on it"
                    break
                fi
                nap 20
                ;;
            *) break ;;
        esac
    done
    nap 5  # let the last lines reach the log
    kill "$tailer" 2>/dev/null || true
    local n rc busy=0 failed=0 result=0
    if [ "$state" = LAUNCH_FAILED ]; then
        # Retry elsewhere. If the node could not be told (the job bounced
        # between two polls), retry anyway: the scheduler may pick another.
        if [ -n "$bad_nodes" ]; then
            exclude "$bad_nodes"
        fi
        echo "[launch] job $JOB ended: $state"
        rm -rf "$IRIS_CLUSTER_RESULTS"
        JOB=""
        return 3
    fi
    for ((n = 0; n < nodes; n++)); do
        rc=$(cat "$IRIS_CLUSTER_RESULTS/node$n.rc" 2>/dev/null || echo "no result")
        echo "[launch] job $JOB node $n: $rc"
        case "$rc" in
            0) ;;
            busy\ *) exclude "${rc#busy }"; busy=1 ;;
            broken\ *) exclude "${rc#broken }"; busy=1 ;;
            *) failed=1 ;;
        esac
    done
    # A busy node, or one whose Docker is broken, stops the whole job early,
    # so the others report nothing; either way the job goes elsewhere.
    # A cancelled job is not retried: someone wanted it stopped.
    if [ "$state" = CANCELLED ]; then
        result=1
    elif [ "$busy" = 1 ]; then
        result=2
    elif [ "$failed" = 1 ]; then
        result=1
    fi
    echo "[launch] job $JOB ended: $state"
    rm -rf "$IRIS_CLUSTER_RESULTS"
    JOB=""
    return "$result"
}

# run_with_retries <nodes> <time> <node.sh args...>: run_job, resubmitting
# without nodes that were busy or broken, up to IRIS_CLUSTER_RETRIES (default 2)
# times. A job that never started costs no work, and launch failures come in
# bursts when the scheduler itself is unwell (several nodes' agents failing at
# once, often without saying which), so those are retried every 30 s for up to
# IRIS_CLUSTER_LAUNCH_RETRY_MINUTES (default 120) after the first one. The
# workflows' timeouts leave room for that window plus a run.
EXCLUDE=""
run_with_retries() {
    local rc retries=0 launch_failures=0 first_failure=0
    local window=$(( ${IRIS_CLUSTER_LAUNCH_RETRY_MINUTES:-120} * 60 ))
    while :; do
        rc=0
        run_job "$@" || rc=$?
        case "$rc" in
            2)
                retries=$((retries + 1))
                [ "$retries" -le "${IRIS_CLUSTER_RETRIES:-2}" ] || return 2
                echo "[launch] resubmitting without nodes: $EXCLUDE"
                ;;
            3)
                launch_failures=$((launch_failures + 1))
                [ "$first_failure" != 0 ] || first_failure=$SECONDS
                if [ $((SECONDS - first_failure)) -ge "$window" ]; then
                    echo "[launch] the scheduler could not start the job ($launch_failures attempts over $((window / 60)) minutes); it looks unhealthy"
                    return 2
                fi
                echo "[launch] resubmitting in 30s without nodes: ${EXCLUDE:-(none identified)}"
                nap 30
                ;;
            *) return "$rc" ;;
        esac
    done
}

# shellcheck source=image.sh
source .github/scripts/cluster/image.sh
# seconds <[D-]H:MM:SS or M:SS>
seconds() {
    local t=$1 d=0 h=0 m=0 sec=0
    if [[ "$t" == *-* ]]; then d=${t%%-*}; t=${t#*-}; fi
    IFS=: read -r -a parts <<< "$t"
    case ${#parts[@]} in
        3) h=${parts[0]} m=${parts[1]} sec=${parts[2]} ;;
        2) m=${parts[0]} sec=${parts[1]} ;;
        1) m=${parts[0]} ;;
    esac
    echo $((10#$d * 86400 + 10#$h * 3600 + 10#$m * 60 + 10#$sec))
}

if [ ! -f "$IMAGE_SAVED" ]; then
    BUILD_TIME=${IRIS_CLUSTER_BUILD_TIME:-1:30:00}
    if [ "$NODES" = 1 ]; then
        echo "[launch] no saved $IMAGE; the job builds it before running the command"
        if [ "$(seconds "$BUILD_TIME")" -gt "$(seconds "$TIME")" ]; then
            TIME=$BUILD_TIME
        fi
    else
        echo "[launch] no saved $IMAGE; building it on one node first"
        run_with_retries 1 "$BUILD_TIME" --image-only
    fi
fi

# One port per job, for multi-node commands (MASTER_PORT in the container).
export IRIS_CLUSTER_PORT=$((29500 + RANDOM % 2000))

echo "[launch] checkout $PWD at $(git rev-parse --short HEAD)"
run_with_retries "$NODES" "$TIME" --run "$@"
