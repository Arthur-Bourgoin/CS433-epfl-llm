#!/bin/bash
#SBATCH --partition=champollion
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:8
#SBATCH --mem=512G
#SBATCH --time=02:00:00
set -euo pipefail
source runs/cluster_environment.sh
HEAD=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | /usr/bin/head -n 1)
export HEAD
cleanup() { if [ -n "${SERVER_PID:-}" ]; then kill "$SERVER_PID" 2>/dev/null || true; fi; }
trap cleanup EXIT
srun --kill-on-bad-exit=1 --output="results/kimi-server-$SLURM_JOB_ID-%t.log" bash runs/kimi_serve_node.sh &
SERVER_PID=$!
for attempt in $(seq 1 240); do
    if curl --noproxy '*' -sf "http://$HEAD:8000/health" >/dev/null; then break; fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then wait "$SERVER_PID"; exit 1; fi
    sleep 15
done
curl --noproxy '*' -sf "http://$HEAD:8000/health"
srun --overlap --nodes=1 --ntasks=1 --cpus-per-task=4 --nodelist="$HEAD" \
    /nfs/alili/cs433-kimi-env/bin/python -m scripts.kimi_score --url "http://$HEAD:8000" \
    --limit 128 --concurrency 16 --database /nfs/alili/cs433-nanochat/selection/kimi-pilot.sqlite \
    --output "results/kimi-pilot-$SLURM_JOB_ID.json"
