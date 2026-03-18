#!/bin/bash

#SBATCH --job-name=PG_aligner
#SBATCH --output=logs/hplt_inspect_%j.out
#SBATCH --error=logs/hplt_inspect_%j.err
#SBATCH --time=2:00:00
#SABTCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=80
#SBATCH --qos acc_debug
#SBATCH -N1
##SBATCH --qos=acc_debug

# ── User configuration ─────────────────────────────────────────────────────
# Create the venv first:  python -m venv venv && pip install -r requirements.txt
# (run from the experiments repo root)
source venv/bin/activate
# ──────────────────────────────────────────────────────────────────────────

umask 007

python3 inspect_hplt.py --input-dir data/ca-en --num-docs 0 --stats-sample 999999999 --max-files 0
