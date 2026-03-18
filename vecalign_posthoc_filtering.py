#!/usr/bin/env python3
"""
Post-hoc quality filtering analysis for Vecalign output.
EAMT 2026: Tests what happens when aligned pairs below a score threshold are dropped.

Phase 1: Confirms mean_score is LaBSE cosine similarity (not Vecalign alignment cost)
Phase 2: Loads per-pair scores from *_vecalign_sentence_pairs.jsonl
Phase 3: Runs filtering at T in [0.4, 0.5, 0.6, 0.7] and cross-references annotations
"""

import glob
import json
import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_CSV = BASE_DIR / "vecalign_posthoc_filtering_results.csv"

# ── Phase 1 ──────────────────────────────────────────────────────────────────
print("=" * 70)
print("PHASE 1: Score metric identification")
print("=" * 70)
print("""
The `mean_score` for Vecalign represents LaBSE cosine similarity.

Evidence: baselines/run_vecalign.py calls compute_pair_scores() after running
the Vecalign subprocess. This function re-embeds sentence spans with LaBSE and
computes cosine similarity, replacing Vecalign's internal alignment cost.
Vecalign's cost (lower = better) is discarded; only LaBSE cosine sim is saved
to *_sentence_pairs.jsonl. All four systems therefore share the same score scale.

=> Thresholds [0.4, 0.5, 0.6, 0.7] are appropriate.
""")

# ── Load per-document metrics ─────────────────────────────────────────────────
print("Loading per_document_metrics.csv ...")
per_doc = pd.read_csv(f"{BASE_DIR}/metrics/per_document_metrics.csv")
vecalign_docs = per_doc[per_doc["system"] == "Vecalign"].copy()
vecalign_docs["band_int"] = vecalign_docs["band"].astype(int)
print(f"  Vecalign rows: {len(vecalign_docs)} "
      f"(band1={sum(vecalign_docs.band_int==1)}, "
      f"band2={sum(vecalign_docs.band_int==2)}, "
      f"band3={sum(vecalign_docs.band_int==3)})")

# ── Phase 2: Load per-pair scores ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("PHASE 2: Loading per-pair scores from sentence_pairs.jsonl files")
print("=" * 70)

pairs_records = []
for band in [1, 2, 3]:
    pattern = f"{BASE_DIR}/data/paper/vecalign/band{band}/**/*_vecalign_sentence_pairs.jsonl"
    files = glob.glob(pattern, recursive=True)
    print(f"  Band {band}: {len(files)} files")
    for fpath in files:
        doc_id = Path(fpath).parent.name
        with open(fpath) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                pairs_records.append({
                    "doc_id": rec.get("doc_id", doc_id),
                    "band": band,
                    "score": rec["score"],
                    "alignment_type": rec.get("alignment_type", "1:1"),
                })

pairs_df = pd.DataFrame(pairs_records)
print(f"\n  Total pairs: {len(pairs_df):,}")
print(f"  Score range: {pairs_df['score'].min():.4f} – {pairs_df['score'].max():.4f}")
print(f"  Score mean:  {pairs_df['score'].mean():.4f}")
print(f"  Alignment types:\n{pairs_df['alignment_type'].value_counts().to_string()}")

# Source-sentence contribution per pair: 2:1 spans cover 2 src sentences, others 1
pairs_df["src_contrib"] = pairs_df["alignment_type"].apply(lambda t: 2 if t == "2:1" else 1)

# ── Phase 3a: Automatic metrics under filtering ───────────────────────────────
print("\n" + "=" * 70)
print("PHASE 3a: Automatic metrics under post-hoc filtering")
print("=" * 70)

thresholds = [None, 0.4, 0.5, 0.6, 0.7]
results = []

for T in thresholds:
    label = "None" if T is None else str(T)
    for band in [1, 2, 3]:
        band_docs = vecalign_docs[vecalign_docs["band_int"] == band]
        band_pairs = pairs_df[pairs_df["band"] == band]

        doc_rows = []
        for _, drow in band_docs.iterrows():
            doc_id = drow["doc_id"]
            total_src = drow["total_src_sents"]

            dpairs = band_pairs[band_pairs["doc_id"] == doc_id]
            surviving = dpairs if T is None else dpairs[dpairs["score"] >= T]

            n_pairs = len(surviving)
            surv_src = int(surviving["src_contrib"].sum())
            coverage = surv_src / total_src if total_src > 0 else 0.0
            mean_score = float(surviving["score"].mean()) if n_pairs > 0 else np.nan

            doc_rows.append({
                "coverage": coverage,
                "mean_score": mean_score,
                "n_pairs": n_pairs,
                "zero_output": n_pairs == 0,
            })

        df = pd.DataFrame(doc_rows)
        docs_ok = int((~df["zero_output"]).sum())
        zero_docs = int(df["zero_output"].sum())
        total_pairs = int(df["n_pairs"].sum())
        mean_cov = float(df["coverage"].mean())
        # Exclude zero-output docs from score mean (matches paper convention)
        mean_sc = float(df.loc[~df["zero_output"], "mean_score"].mean()) if docs_ok > 0 else np.nan
        cwq = mean_cov * mean_sc if not np.isnan(mean_sc) else np.nan

        results.append({
            "threshold": label,
            "band": band,
            "docs_with_output": docs_ok,
            "zero_output_docs": zero_docs,
            "total_surviving_pairs": total_pairs,
            "mean_coverage": round(mean_cov, 4),
            "mean_auto_score": round(mean_sc, 4) if not np.isnan(mean_sc) else np.nan,
            "cwq": round(cwq, 4) if not np.isnan(cwq) else np.nan,
        })
        print(f"  T={label:4s} Band {band}: docs_ok={docs_ok:3d}  pairs={total_pairs:6,d}  "
              f"cov={mean_cov:.3f}  score={mean_sc:.3f}  CWQ={cwq:.3f}  zero={zero_docs}")

# ── Phase 3b: Annotation cross-reference ──────────────────────────────────────
print("\n" + "=" * 70)
print("PHASE 3b: Annotation cross-reference")
print("=" * 70)

items_meta = pd.read_csv(f"{BASE_DIR}/annotation/items_metadata.tsv", sep="\t")
ratings_raw = pd.read_csv(f"{BASE_DIR}/annotation/annotations_ratings.tsv", sep="\t")

# Clean: exclude flagged, keep MAIN_ items only
ratings_clean = ratings_raw[
    (ratings_raw["flag"] == False) &
    (ratings_raw["item_id"].str.startswith("MAIN_"))
].copy()

# Join metadata (provides system, band, auto_score)
merged = ratings_clean.merge(items_meta, on="item_id", how="inner")
vec_ann = merged[merged["system"] == "Vecalign"].copy()

print(f"  Vecalign clean annotations: {len(vec_ann)} ratings, "
      f"{vec_ann['item_id'].nunique()} unique items")
print(f"  auto_score range: {vec_ann['auto_score'].min():.3f} – {vec_ann['auto_score'].max():.3f}")

# Aggregate per item (mean human score across annotators)
item_agg = (
    vec_ann
    .groupby("item_id")
    .agg(human_score=("score", "mean"),
         auto_score=("auto_score", "first"),
         band=("band", "first"))
    .reset_index()
)
# Normalise band to int
item_agg["band_int"] = item_agg["band"].astype(int)

print(f"\n  Per-band item counts (unique items after aggregation):")
print(item_agg.groupby("band_int").size().to_string())

for row in results:
    T = row["threshold"]
    band = row["band"]
    band_items = item_agg[item_agg["band_int"] == band]

    if T == "None":
        surviving = band_items
    else:
        surviving = band_items[band_items["auto_score"] >= float(T)]

    n = len(surviving)
    mean_h = float(surviving["human_score"].mean()) if n > 0 else np.nan
    pct_usable = float((surviving["human_score"] >= 4).mean() * 100) if n > 0 else np.nan
    pct_poor = float((surviving["human_score"] <= 2).mean() * 100) if n > 0 else np.nan

    row["annotated_surviving"] = n
    row["mean_human_score"] = round(mean_h, 3) if not np.isnan(mean_h) else np.nan
    row["pct_usable"] = round(pct_usable, 1) if not np.isnan(pct_usable) else np.nan
    row["pct_poor"] = round(pct_poor, 1) if not np.isnan(pct_poor) else np.nan

# ── Save CSV ──────────────────────────────────────────────────────────────────
results_df = pd.DataFrame(results)
results_df.to_csv(OUTPUT_CSV, index=False)
print(f"\n  Results saved to: {OUTPUT_CSV}")

# ── Print full table ──────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("FULL RESULTS TABLE")
print("=" * 70)
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 140)
pd.set_option("display.float_format", "{:.3f}".format)
print(results_df.to_string(index=False))

# ── Text interpretation ───────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("INTERPRETATION")
print("=" * 70)

for band in [1, 2, 3]:
    baseline_row = results_df[(results_df["threshold"] == "None") & (results_df["band"] == band)].iloc[0]
    print(f"\nBand {band} (baseline = no filter):")
    print(f"  Pairs={baseline_row['total_surviving_pairs']:,}  "
          f"Coverage={baseline_row['mean_coverage']:.3f}  "
          f"Score={baseline_row['mean_auto_score']:.3f}  "
          f"CWQ={baseline_row['cwq']:.3f}  "
          f"Human={baseline_row['mean_human_score']:.3f}  "
          f"Usable={baseline_row['pct_usable']:.1f}%")
    for T in ["0.4", "0.5", "0.6", "0.7"]:
        row = results_df[(results_df["threshold"] == T) & (results_df["band"] == band)].iloc[0]
        score_gain = row["mean_auto_score"] - baseline_row["mean_auto_score"]
        cov_delta = (row["mean_coverage"] - baseline_row["mean_coverage"]) * 100
        human_gain = row["mean_human_score"] - baseline_row["mean_human_score"]
        usable_gain = row["pct_usable"] - baseline_row["pct_usable"]
        print(f"  T={T}: score {score_gain:+.3f}  coverage {cov_delta:+.1f}pp  "
              f"human {human_gain:+.3f}  usable {usable_gain:+.1f}pp  "
              f"zero-docs={row['zero_output_docs']}  ann-surviving={row['annotated_surviving']}")

print("\nDone.")
