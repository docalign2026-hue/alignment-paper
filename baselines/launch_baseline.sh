#!/bin/bash
#
# Submit sentence baseline jobs — one per config, all in parallel.
# Usage:
#   bash baselines/launch_baseline.sh                          # all three bands
#   bash baselines/launch_baseline.sh configs/hplt_band1.yaml  # single band
#
# NOTE: Run with `bash`, not `sbatch`.

set -euo pipefail

# ── User configuration ─────────────────────────────────────────────────────
# Create the venv first:  python -m venv venv && pip install -r requirements.txt
# (run from the experiments repo root, then set VENV to its activate script)
VENV="${VENV:-venv/bin/activate}"
# ──────────────────────────────────────────────────────────────────────────

if [ $# -gt 0 ]; then
    CONFIGS=("$@")
else
    CONFIGS=(
        pipeline/configs/baseline_band1.yaml
        pipeline/configs/baseline_band2.yaml
        pipeline/configs/baseline_band3.yaml
        pipeline/configs/baseline_band3_nothreshold.yaml
    )
fi

mkdir -p slurm_logs

for cfg in "${CONFIGS[@]}"; do
    name=$(basename "$cfg" .yaml)

    sbatch \
        --job-name="baseline_${name}" \
        --output="slurm_logs/baseline_${name}_%j.out" \
        --error="slurm_logs/baseline_${name}_%j.err" \
        --time=2:00:00 \
        --gres=gpu:1 \
        --cpus-per-task=80 \
        --wrap="umask 007; source ${VENV}; python run_sentence_baseline.py --config ${cfg}"

    echo "Submitted baseline job for ${cfg}"
done
