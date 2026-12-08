#!/bin/bash
# Run a command on the slurm dev partition (15 min, 1 job per user), retrying while another job of
# ours holds the slot.  Usage: run_dev.sh <num_gpus> <minutes> '<command run from the iris repo root>'
set -u
NGPU=$1; MIN=$2; shift 2
IRIS_ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
for attempt in $(seq 1 120); do
  out=$(srun -p dev --gres=gpu:$NGPU -t 00:$(printf %02d "$MIN"):00 --cpus-per-task=16 bash -c "cd $IRIS_ROOT; source env/bin/activate; export TRITON_CACHE_DIR=\$HOME/.triton_cache_megamoe; $*" 2>&1)
  rc=$?
  if echo "$out" | grep -q "QOSMaxSubmitJobPerUserLimit\|Unable to allocate"; then sleep 10; continue; fi
  echo "$out" | grep -v "^srun: \|^-----\|^Job [0-9]* on\|torch/distributed/run.py\|OMP_NUM_THREADS\|Gloo\] Rank\|^\s*$"
  exit $rc
done
echo "run_dev.sh: gave up waiting for the dev slot" >&2; exit 1
