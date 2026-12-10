#!/bin/bash
# Each task uses two nodes; optionally cover six saved partitions with five replicas.
#SBATCH --partition=champollion
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:8
#SBATCH --mem=512G
#SBATCH --time=03:30:00
set -euo pipefail
source runs/cluster_environment.sh
HEAD=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | /usr/bin/head -n 1)
START=$(date +%s)
SERVER_PID=""
cleanup() { if [ -n "$SERVER_PID" ]; then kill "$SERVER_PID" 2>/dev/null || true; fi; }
trap cleanup EXIT
srun --kill-on-bad-exit=1 --output="results/kimi-throughput-server-$SLURM_JOB_ID-%t.log" bash runs/kimi_serve_node.sh &
SERVER_PID=$!
for attempt in $(seq 1 240); do
    if curl --noproxy '*' -sf "http://$HEAD:8000/health" >/dev/null; then break; fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then wait "$SERVER_PID"; exit 1; fi
    sleep 15
done
curl --noproxy '*' -sf "http://$HEAD:8000/health"
# Preserve the original hash modulo six and caches when using five node pairs.
PARTS=("$SLURM_ARRAY_TASK_ID")
if [ "${1:-six-pairs}" = "five-pairs" ] && [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
    PARTS=(0 5)
fi
for PART in "${PARTS[@]}"; do
    # Reserve ten minutes for in-flight requests and durable checkpoints.
    REMAINING=$((${KIMI_JOB_SECONDS:-12600} - ($(date +%s) - START) - 600))
    if [ "$REMAINING" -le 0 ]; then exit 1; fi
    srun --overlap --nodes=1 --ntasks=1 --cpus-per-task=8 --nodelist="$HEAD" \
    /nfs/alili/cs433-kimi-env/bin/python -m scripts.kimi_score --url "http://$HEAD:8000" \
    --limit 0 --concurrency 32 --prefilter --partitions 6 --partition-index "$PART" \
    --wall-seconds "$REMAINING" \
    --database "/nfs/alili/cs433-nanochat/selection/kimi-704-2048-part-$PART.sqlite" \
    --output "results/kimi-throughput-part-$PART.json"
done
