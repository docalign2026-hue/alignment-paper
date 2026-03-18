#!/bin/bash
#
# Master launch script: submit all alignment systems across all bands.
#
# Usage:
#   bash scripts/run_all_systems.sh          # submit all jobs
#   bash scripts/run_all_systems.sh --dry    # show what would be submitted
#
# Systems:
#   1. DocAlign          (pipeline, 6 configs: 3 bands x parallel + comparable)
#   2. DocAlign-NoFilter (pipeline, 3 configs: para_sim_threshold=0.0)
#   3. Baseline          (greedy 1:1, 3 bands + band3 no-threshold)
#   4. Vecalign          (3 bands)
#
# All output goes under data/paper/<system>/...
#
# Skip logic: a system/band is skipped if its output directory already
# contains 100 *_sentence_pairs.jsonl files.

set -euo pipefail

DRY_RUN=false
[[ "${1:-}" == "--dry" ]] && DRY_RUN=true

# ── User configuration ─────────────────────────────────────────────────────
# Create the venv first:  python -m venv venv && pip install -r requirements.txt
# (run from the experiments repo root, then set VENV to its activate script)
VENV="${VENV:-venv/bin/activate}"

# Path to the cloned Vecalign repository.
# Clone with:  git clone https://github.com/thompsonb/vecalign.git /path/to/vecalign
# Then export: export VECALIGN_DIR=/path/to/vecalign
if [ -z "${VECALIGN_DIR:-}" ]; then
    echo "ERROR: VECALIGN_DIR is not set. Clone Vecalign and export VECALIGN_DIR=/path/to/vecalign"
    exit 1
fi
# ──────────────────────────────────────────────────────────────────────────

EXPECTED_DOCS=100

# SLURM defaults (from launcher.sh, wall clock 30 min)
SLURM_TIME="0:30:00"
SLURM_QOS="acc_debug"
SLURM_GPUS="gpu:1"
SLURM_CPUS=80
SLURM_ACCOUNT="bsc88"

mkdir -p slurm_logs

SUBMITTED=0
SKIPPED=0
FAILED=0

ts() { date "+%Y-%m-%d %H:%M:%S"; }

submit_pipeline() {
    local cfg="$1"
    local label="$2"
    local output_dir="$3"

    # Skip logic
    local count
    count=$(find "$output_dir" -name "*_sentence_pairs.jsonl" 2>/dev/null | wc -l || true)
    if [ "$count" -ge "$EXPECTED_DOCS" ]; then
        echo "[$(ts)] SKIP  $label — $count sentence_pairs files already exist in $output_dir"
        ((SKIPPED++)) || true
        return
    fi

    local name
    name=$(basename "$cfg" .yaml)
    if $DRY_RUN; then
        echo "[$(ts)] DRY   $label — would submit: python run_pipeline.py --config $cfg"
        return
    fi

    sbatch \
        --job-name="${label}" \
        --output="slurm_logs/${name}_%j.out" \
        --error="slurm_logs/${name}_%j.err" \
        --time="${SLURM_TIME}" \
        --gres="${SLURM_GPUS}" \
        --cpus-per-task="${SLURM_CPUS}" \
        --qos="${SLURM_QOS}" \
        -N1 \
        --account="${SLURM_ACCOUNT}" \
        --wrap="umask 007; source ${VENV}; python pipeline/run_pipeline.py --config ${cfg}" \
    && { echo "[$(ts)] OK    $label"; ((SUBMITTED++)) || true; } \
    || { echo "[$(ts)] FAIL  $label"; ((FAILED++)) || true; }
}

submit_baseline() {
    local cfg="$1"
    local label="$2"
    local output_dir="$3"

    local count
    count=$(find "$output_dir" -name "*_sentence_pairs.jsonl" 2>/dev/null | wc -l || true)
    if [ "$count" -ge "$EXPECTED_DOCS" ]; then
        echo "[$(ts)] SKIP  $label — $count sentence_pairs files already exist in $output_dir"
        ((SKIPPED++)) || true
        return
    fi

    local name
    name=$(basename "$cfg" .yaml)
    if $DRY_RUN; then
        echo "[$(ts)] DRY   $label — would submit: python baselines/run_sentence_baseline.py --config $cfg"
        return
    fi

    sbatch \
        --job-name="${label}" \
        --output="slurm_logs/${name}_%j.out" \
        --error="slurm_logs/${name}_%j.err" \
        --time="${SLURM_TIME}" \
        --gres="${SLURM_GPUS}" \
        --cpus-per-task="${SLURM_CPUS}" \
        --qos="${SLURM_QOS}" \
        -N1 \
        --account="${SLURM_ACCOUNT}" \
        --wrap="umask 007; source ${VENV}; PYTHONPATH=pipeline python baselines/run_sentence_baseline.py --config ${cfg}" \
    && { echo "[$(ts)] OK    $label"; ((SUBMITTED++)) || true; } \
    || { echo "[$(ts)] FAIL  $label"; ((FAILED++)) || true; }
}

submit_vecalign() {
    local cfg="$1"
    local label="$2"
    local output_dir="$3"

    local count
    count=$(find "$output_dir" -name "*_sentence_pairs.jsonl" 2>/dev/null | wc -l || true)
    if [ "$count" -ge "$EXPECTED_DOCS" ]; then
        echo "[$(ts)] SKIP  $label — $count sentence_pairs files already exist in $output_dir"
        ((SKIPPED++)) || true
        return
    fi

    local name
    name=$(basename "$cfg" .yaml)
    if $DRY_RUN; then
        echo "[$(ts)] DRY   $label — would submit: python baselines/run_vecalign.py --config $cfg --vecalign_dir ..."
        return
    fi

    sbatch \
        --job-name="${label}" \
        --output="slurm_logs/${name}_%j.out" \
        --error="slurm_logs/${name}_%j.err" \
        --time="${SLURM_TIME}" \
        --gres="${SLURM_GPUS}" \
        --cpus-per-task="${SLURM_CPUS}" \
        --qos="${SLURM_QOS}" \
        -N1 \
        --account="${SLURM_ACCOUNT}" \
        --wrap="umask 007; source ${VENV}; PYTHONPATH=pipeline python baselines/run_vecalign.py --config ${cfg} --vecalign_dir ${VECALIGN_DIR}" \
    && { echo "[$(ts)] OK    $label"; ((SUBMITTED++)) || true; } \
    || { echo "[$(ts)] FAIL  $label"; ((FAILED++)) || true; }
}

echo "================================================================"
echo "  MT-Aligner Pipeline — All Systems Launcher"
echo "  $(ts)"
echo "================================================================"
echo ""

# ── 1. DocAlign (full pipeline) ──────────────────────────────────────
echo "── DocAlign ──"
for band in 1 2 3; do
    for mode in parallel comparable; do
        cfg="pipeline/configs/docalign_band${band}_${mode}.yaml"
        output_dir="data/paper/docalign_orig/band${band}_${mode}"
        submit_pipeline "$cfg" "docalign_band${band}_${mode}" "$output_dir"
    done
done
echo ""

# ── 2. DocAlign-NoFilter (para_sim_threshold=0.0) ───────────────────
echo "── DocAlign-NoFilter ──"
for band in 1 2 3; do
    cfg="pipeline/configs/docalign_nofilter_band${band}.yaml"
    output_dir="data/paper/docalign_nofilter/band${band}"
    submit_pipeline "$cfg" "docalign_nofilter_band${band}" "$output_dir"
done
echo ""

# ── 3. Baseline (greedy 1:1) ────────────────────────────────────────
echo "── Baseline ──"
for band in 1 2 3; do
    cfg="pipeline/configs/baseline_band${band}.yaml"
    output_dir="data/paper/baseline/band${band}"
    submit_baseline "$cfg" "baseline_band${band}" "$output_dir"
done
# Band 3 no-threshold diagnostic
submit_baseline "pipeline/configs/baseline_band3_nothreshold.yaml" "baseline_band3_nothreshold" "data/paper/baseline/band3_nothreshold"
echo ""

# ── 4. Vecalign ─────────────────────────────────────────────────────
echo "── Vecalign ──"
for band in 1 2 3; do
    cfg="pipeline/configs/vecalign_band${band}.yaml"
    output_dir="data/paper/vecalign/band${band}"
    submit_vecalign "$cfg" "vecalign_band${band}" "$output_dir"
done
echo ""

# ── Summary ──────────────────────────────────────────────────────────
echo "================================================================"
echo "  Summary: ${SUBMITTED} submitted, ${SKIPPED} skipped, ${FAILED} failed"
echo "  $(ts)"
echo "================================================================"
echo ""

# ── File-count report ────────────────────────────────────────────────
echo "Output file counts (_sentence_pairs.jsonl per directory):"
echo "──────────────────────────────────────────────────────────"
for dir in \
    data/paper/docalign_orig/band{1,2,3}_{parallel,comparable} \
    data/paper/docalign_nofilter/band{1,2,3} \
    data/paper/baseline/band{1,2,3} \
    data/paper/baseline/band3_nothreshold \
    data/paper/vecalign/band{1,2,3}; do
    count=$(find "$dir" -name "*_sentence_pairs.jsonl" 2>/dev/null | wc -l)
    printf "  %-55s %3d / %d\n" "$dir" "$count" "$EXPECTED_DOCS"
done
echo ""
