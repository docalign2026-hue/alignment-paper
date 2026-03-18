#!/bin/bash

#SBATCH --job-name=PG_aligner
#SBATCH --output=logs/assign_bands_%j.out
#SBATCH --error=logs/assign_bands_%j.err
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

# Optional: set MODEL_DIR to a local LaBSE checkpoint to skip HuggingFace download.
# Leave unset (or empty) to download automatically via sentence-transformers.
MODEL_DIR="${MODEL_DIR:-}"
# ──────────────────────────────────────────────────────────────────────────

umask 007

MODEL_ARG=""
if [ -n "$MODEL_DIR" ]; then
    MODEL_ARG="--model_path $MODEL_DIR"
fi

python3 assign_bands.py \
  --input data/sample/ca-en_sample_3000.jsonl \
  --output_dir data/bands/ \
  $MODEL_ARG
