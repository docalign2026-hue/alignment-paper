# Alignment Quality Degradation Across the Parallel–Comparable Spectrum

Experiments repository for the EAMT paper. Reproduces all tables, figures, and statistical tests from the paper.

The `pipeline/` subdirectory is a Git submodule pointing to the [MT-aligner-pipeline](../MT-aligner-pipeline) (DocAlign) repository.

---

## Reproduction guide

### 1. Clone with submodule

```bash
git clone <experiments-repo-url>
cd alignment-pipeline-experiments
git submodule update --init        # pulls MT-aligner-pipeline into pipeline/
```

### 2. Python environment

```bash
python -m venv venv
source venv/bin/activate

# Experiments-repo dependencies (analysis, plotting, statistics)
pip install -r requirements.txt

# Pipeline dependencies (sentence-transformers, spacy, DTW, ...)
pip install -r pipeline/requirements.txt

# Multilingual spaCy model used for sentence splitting
python -m spacy download xx_ent_wiki_sm
```

### 3. External dependencies

**Vecalign** — must be cloned separately:

```bash
git clone https://github.com/thompsonb/vecalign.git /path/to/vecalign
export VECALIGN_DIR=/path/to/vecalign
```

**LaBSE model** (optional) — all scripts download the model from HuggingFace automatically when `model_path` is not set. To use a local checkpoint instead, set `MODEL_DIR` and uncomment `model_path` in the relevant YAML config:

```bash
export MODEL_DIR=/path/to/labse_model
```

### 4. Input data

Document pairs come from [DocHPLT](https://github.com/hplt-project/DocHPLT). Place the Catalan–English parquet files under `hplt-preprocessing/data/ca-en/`.

---

## Step-by-step reproduction

The steps below correspond to the audit checklist in the paper (§3 Methodology).

### Step 1a — Extract 3 000-pair pool from DocHPLT

```bash
cd hplt-preprocessing
python extract_sample.py \
    --input-dir data/ca-en \
    --sample-size 3000 \
    --min-paragraphs 20 \
    --seed 42
# Output: hplt-preprocessing/data/sample/ca-en_sample_3000.jsonl
```

### Step 1b — Score pool and assign bands; sample final 300

```bash
# On a SLURM cluster:
sbatch hplt-preprocessing/launch_assign_bands.sh

# Locally (no SLURM):
python hplt-preprocessing/assign_bands.py \
    --input hplt-preprocessing/data/sample/ca-en_sample_3000.jsonl \
    --output_dir hplt-preprocessing/data/bands/
# Outputs: band_scores.jsonl, band_distribution.json, final_300.jsonl
```

### Step 2 — Prepare per-band raw input directories

Split `final_300.jsonl` into `data/raw/band{1,2,3}/` subdirectories (one per document pair). Use `hplt-preprocessing/extract_band_data.py`.

### Step 3 — Run all four alignment systems

```bash
# Set required environment variables first:
export VECALIGN_DIR=/path/to/vecalign   # required for Vecalign jobs
# export MODEL_DIR=/path/to/labse_model  # optional; omit to use HuggingFace

bash run_all_systems.sh          # submit all jobs
bash run_all_systems.sh --dry    # preview without submitting
```

To submit individual systems:

```bash
# DocAlign
python pipeline/run_pipeline.py --config pipeline/configs/docalign_band1_parallel.yaml

# DocAlign-NoFilter
python pipeline/run_pipeline.py --config pipeline/configs/docalign_nofilter_band1.yaml

# LaBSE greedy baseline
python baselines/run_sentence_baseline.py --config pipeline/configs/baseline_band1.yaml

# Vecalign
python baselines/run_vecalign.py \
    --config pipeline/configs/vecalign_band1.yaml \
    --vecalign_dir $VECALIGN_DIR
```

Output lands under `data/paper/<system>/band<N>/`.

### Step 4 — Compute automatic metrics

```bash
python extract_paper_metrics.py
# Outputs: metrics/automatic_metrics.csv, metrics/per_document_metrics.csv
```

### Step 5 — Prepare annotation items

```bash
python prepare_annotation_items.py
# Outputs: annotation/iaa_items.json,
#          annotation/annotator_A_items.json,
#          annotation/annotator_C_items.json,
#          annotation/item_metadata.csv

python prepare_sheet_upload.py
# Outputs: annotation/items_for_sheet.tsv, annotation/items_for_iaa.tsv
```

### Step 6 — Statistical analysis

```bash
# Document-level Mann-Whitney U tests + Bonferroni correction + effect sizes
python statistical_analysis.py

# IAA (Cohen's κ), human score analysis, coverage-vs-quality figure
python analyse_annotations.py
```

### Step 7 — Post-hoc Vecalign filtering

```bash
python vecalign_posthoc_filtering.py
# Output: vecalign_posthoc_filtering_results.csv
```

### Step 8 — Generate figures and tables

```bash
python plot_figures_all_systems.py   # Figures 1 and 2 (all four systems)
python extract_paper_metrics.py      # prints CWQ grid to stdout (Table 3/4)
```

---

## Repository layout

```
alignment-pipeline-experiments/
├── pipeline/                      # Git submodule → MT-aligner-pipeline (DocAlign)
│   ├── configs/                   # Per-band YAML configs for all four systems
│   ├── run_pipeline.py
│   └── ...
├── hplt-preprocessing/            # Band assignment, sampling, corpus prep
├── baselines/                     # Vecalign and LaBSE baseline runners + launchers
├── annotation/                    # Annotation items, ratings, metadata
├── metrics/                       # Automatic metric CSVs (generated)
├── figures/                       # Output figures (generated)
├── run_all_systems.sh             # Master job submission script
├── extract_paper_metrics.py       # Step 4: automatic metrics
├── prepare_annotation_items.py    # Step 5a: sample annotation items
├── prepare_sheet_upload.py        # Step 5b: annotator TSVs
├── statistical_analysis.py        # Step 6: Mann-Whitney U, Bonferroni, effect sizes
├── analyse_annotations.py         # Step 6: IAA, human score analysis
├── vecalign_posthoc_filtering.py  # Step 7: post-hoc score filtering
├── plot_figures_all_systems.py    # Step 8: publication figures
├── requirements.txt               # Analysis-side Python dependencies
└── README.md                      # This file
```
