#!/bin/bash
#
# Submit Vecalign jobs — one per config, all in parallel.
# Usage:
#   bash baselines/launch_vecalign.sh                          # all three bands
#   bash baselines/launch_vecalign.sh configs/hplt_band1.yaml  # single band
#
# NOTE: Run with `bash`, not `sbatch`.
# NOTE: Vecalign must be cloned first:
#   git clone https://github.com/thompsonb/vecalign.git /path/to/vecalign
#   Then set VECALIGN_DIR to that path (see below).

set -euo pipefail

# ── User configuration ─────────────────────────────────────────────────────
# Create the venv first:  python -m venv venv && pip install -r requirements.txt
# (run from the experiments repo root, then set VENV to its activate script)
VENV="${VENV:-venv/bin/activate}"

# Path to the cloned Vecalign repository.
# Set this environment variable before running, e.g.:
#   export VECALIGN_DIR=/path/to/vecalign
#   bash baselines/launch_vecalign.sh
if [ -z "${VECALIGN_DIR:-}" ]; then
    echo "ERROR: VECALIGN_DIR is not set. Clone Vecalign and export VECALIGN_DIR=/path/to/vecalign"
    exit 1
fi
# ──────────────────────────────────────────────────────────────────────────

if [ $# -gt 0 ]; then
    CONFIGS=("$@")
else
    CONFIGS=(
        pipeline/configs/vecalign_band1.yaml
        pipeline/configs/vecalign_band2.yaml
        pipeline/configs/vecalign_band3.yaml
    )
fi

mkdir -p slurm_logs

for cfg in "${CONFIGS[@]}"; do
    name=$(basename "$cfg" .yaml)

    sbatch \
        --job-name="vecalign_${name}" \
        --output="slurm_logs/vecalign_${name}_%j.out" \
        --error="slurm_logs/vecalign_${name}_%j.err" \
        --time=0:20:00 \
        --gres=gpu:1 \
        --cpus-per-task=80 \
        --wrap="umask 007; source ${VENV}; PYTHONPATH=pipeline python baselines/run_vecalign.py --config ${cfg} --vecalign_dir ${VECALIGN_DIR}"

    echo "Submitted vecalign job for ${cfg}"
done
