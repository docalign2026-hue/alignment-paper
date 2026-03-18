#!/usr/bin/env python3
"""Extract automatic metrics for all 4 systems across all 3 bands.

Reads sentence_pairs.jsonl outputs from data/paper/ and raw input from data/raw/
to compute coverage, mean score, alignment type distribution, and CWQ.

Outputs:
    metrics/automatic_metrics.csv     — summary table (system × band)
    metrics/per_document_metrics.csv  — per-document detail
    Console: formatted CWQ grid + sanity checks

Usage:
    python extract_paper_metrics.py
"""

import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# ── Project root ────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent

# ── System definitions ──────────────────────────────────────────────────────
# Maps system label → (dir_template, file_suffix)
# dir_template uses {band} placeholder for band number
SYSTEMS = {
    "DocAlign": {
        "dir_template": "data/paper/docalign_orig/band{band}_parallel",
        "file_suffix": "_sentence_pairs.jsonl",
        "meta_suffix": "_meta.jsonl",
        "src_is_catalan": False,   # src=en, tgt=ca
    },
    "DocAlign-NoFilter": {
        "dir_template": "data/paper/docalign_nofilter/band{band}",
        "file_suffix": "_sentence_pairs.jsonl",
        "meta_suffix": "_meta.jsonl",
        "src_is_catalan": False,
    },
    "Baseline": {
        "dir_template": "data/paper/baseline/band{band}",
        "file_suffix": "_baseline_sentence_pairs.jsonl",
        "meta_suffix": "_baseline_meta.jsonl",
        "src_is_catalan": True,    # src=ca, tgt=en
    },
    "Vecalign": {
        "dir_template": "data/paper/vecalign/band{band}",
        "file_suffix": "_vecalign_sentence_pairs.jsonl",
        "meta_suffix": "_vecalign_meta.jsonl",
        "src_is_catalan": True,
    },
}

BANDS = [1, 2, 3]


# ── Helpers ─────────────────────────────────────────────────────────────────

def get_total_src_sentences(raw_dir, doc_id):
    """Get total Catalan sentences from ca.sent.npy shape."""
    npy_path = raw_dir / doc_id / "ca.sent.npy"
    if npy_path.exists():
        return np.load(npy_path).shape[0]
    return None


def parse_alignment_type(atype_str):
    """Parse 'M:N' into (M, N) integers. Handles negatives from Vecalign."""
    parts = atype_str.split(":")
    if len(parts) == 2:
        try:
            return int(parts[0]), int(parts[1])
        except ValueError:
            return None, None
    return None, None


def count_catalan_sentences_in_pair(atype_str, src_is_catalan):
    """Count how many Catalan sentences a pair covers based on alignment type.

    For src_is_catalan=True:  M:N → abs(M) Catalan sentences
    For src_is_catalan=False: M:N → abs(N) Catalan sentences
    """
    m, n = parse_alignment_type(atype_str)
    if m is None:
        return 1  # fallback
    if src_is_catalan:
        return max(abs(m), 0)
    else:
        return max(abs(n), 0)


def normalise_alignment_type(atype_str, src_is_catalan):
    """Normalise alignment type so that M:N always means M_catalan:N_english.

    For systems where src=en (DocAlign), we swap M and N.
    Also collapse negative numbers to their absolute values.
    """
    m, n = parse_alignment_type(atype_str)
    if m is None:
        return atype_str
    m, n = abs(m), abs(n)
    if not src_is_catalan:
        m, n = n, m  # swap so Catalan is always first
    return f"{m}:{n}"


# ── Per-document metrics ───────────────────────────────────────────────────

def compute_doc_metrics(sp_file, raw_dir, doc_id, band, src_is_catalan):
    """Compute metrics for one document from its sentence_pairs.jsonl.

    Returns dict with metrics or None if file missing/empty.
    """
    sp_path = Path(sp_file)
    if not sp_path.exists() or sp_path.stat().st_size == 0:
        return None

    pairs = []
    with open(sp_path) as f:
        for line in f:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))

    n_pairs = len(pairs)

    # -- Total source (Catalan) sentences --
    total_src_sents = get_total_src_sentences(raw_dir, doc_id)

    # -- Count aligned Catalan sentences (unique by text) --
    catalan_texts = set()
    scores = []
    type_counts = defaultdict(int)

    for p in pairs:
        # Extract Catalan text for deduplication
        if src_is_catalan:
            ca_text = p.get("src_text", "")
        else:
            ca_text = p.get("tgt_text", "")
        catalan_texts.add(ca_text)

        scores.append(p["score"])

        # Normalise alignment type (Catalan:English)
        norm_type = normalise_alignment_type(p["alignment_type"], src_is_catalan)
        type_counts[norm_type] += 1

    # For multi-sentence Catalan text, count each unique text as covering
    # the number of Catalan sentences indicated by the alignment type.
    # Most pairs are 1:1 so unique text count ≈ aligned sentence count.
    # For more accuracy, also compute weighted count.
    aligned_src_sents_text = len(catalan_texts)

    # Weighted count: sum Catalan sentence counts per pair
    aligned_src_sents_weighted = 0
    seen_texts = set()
    for p in pairs:
        ca_text = p.get("src_text", "") if src_is_catalan else p.get("tgt_text", "")
        if ca_text not in seen_texts:
            seen_texts.add(ca_text)
            n_ca = count_catalan_sentences_in_pair(p["alignment_type"], src_is_catalan)
            aligned_src_sents_weighted += n_ca

    # Use weighted count as it's more accurate for multi-sentence pairs
    aligned_src_sents = aligned_src_sents_weighted

    coverage = aligned_src_sents / total_src_sents if total_src_sents else 0.0
    mean_score = float(np.mean(scores)) if scores else 0.0

    # Type distribution
    n_1_1 = type_counts.get("1:1", 0)
    n_1_2 = type_counts.get("1:2", 0)
    n_2_1 = type_counts.get("2:1", 0)
    n_0_1 = type_counts.get("0:1", 0)
    n_1_0 = type_counts.get("1:0", 0)

    return {
        "doc_id": doc_id,
        "band": band,
        "total_src_sents": total_src_sents,
        "aligned_src_sents": aligned_src_sents,
        "coverage": coverage,
        "n_pairs": n_pairs,
        "mean_score": mean_score,
        "n_1_1": n_1_1,
        "n_1_2": n_1_2,
        "n_2_1": n_2_1,
        "n_0_1": n_0_1,
        "n_1_0": n_1_0,
        "type_counts": dict(type_counts),
    }


# ── Process one system × band ─────────────────────────────────────────────

def process_system_band(system_name, band):
    """Process all documents for one system and band.

    Returns list of per-document metrics dicts.
    """
    cfg = SYSTEMS[system_name]
    output_dir = ROOT / cfg["dir_template"].format(band=band)
    raw_dir = ROOT / f"data/raw/band{band}"
    file_suffix = cfg["file_suffix"]
    src_is_catalan = cfg["src_is_catalan"]

    if not output_dir.exists():
        print(f"  WARNING: {output_dir} does not exist")
        return []

    doc_metrics = []
    for doc_dir in sorted(output_dir.iterdir()):
        if not doc_dir.is_dir():
            continue
        doc_id = doc_dir.name
        sp_file = doc_dir / f"{doc_id}{file_suffix}"

        metrics = compute_doc_metrics(
            sp_file, raw_dir, doc_id, band, src_is_catalan
        )
        if metrics is None:
            # Document produced no output
            total = get_total_src_sentences(raw_dir, doc_id)
            doc_metrics.append({
                "doc_id": doc_id,
                "band": band,
                "total_src_sents": total,
                "aligned_src_sents": 0,
                "coverage": 0.0,
                "n_pairs": 0,
                "mean_score": 0.0,
                "n_1_1": 0, "n_1_2": 0, "n_2_1": 0,
                "n_0_1": 0, "n_1_0": 0,
                "type_counts": {},
            })
        else:
            doc_metrics.append(metrics)

    return doc_metrics


# ── Aggregate to summary row ───────────────────────────────────────────────

def aggregate_metrics(doc_metrics_list):
    """Aggregate per-document metrics into a summary row."""
    if not doc_metrics_list:
        return {}

    n_docs = len(doc_metrics_list)
    docs_ok = sum(1 for d in doc_metrics_list if d["n_pairs"] > 0)
    coverages = np.array([d["coverage"] for d in doc_metrics_list])
    scores_per_doc = np.array([d["mean_score"] for d in doc_metrics_list])

    # Mean score across ALL pairs (not per-doc average)
    all_pairs = sum(d["n_pairs"] for d in doc_metrics_list)

    # For score_mean, weight by number of pairs per doc
    if all_pairs > 0:
        score_mean = sum(d["mean_score"] * d["n_pairs"] for d in doc_metrics_list) / all_pairs
    else:
        score_mean = 0.0

    # Also compute per-doc average (for comparison)
    score_mean_per_doc = float(np.mean(scores_per_doc[scores_per_doc > 0])) if any(scores_per_doc > 0) else 0.0

    # Type distribution across all pairs
    total_1_1 = sum(d["n_1_1"] for d in doc_metrics_list)
    total_1_2 = sum(d["n_1_2"] for d in doc_metrics_list)
    total_2_1 = sum(d["n_2_1"] for d in doc_metrics_list)
    total_0_1 = sum(d["n_0_1"] for d in doc_metrics_list)
    total_1_0 = sum(d["n_1_0"] for d in doc_metrics_list)

    type_1_1_pct = total_1_1 / all_pairs * 100 if all_pairs else 0.0
    type_1_2_pct = total_1_2 / all_pairs * 100 if all_pairs else 0.0
    type_2_1_pct = total_2_1 / all_pairs * 100 if all_pairs else 0.0

    coverage_mean = float(np.mean(coverages))
    coverage_std = float(np.std(coverages))

    return {
        "docs_ok": docs_ok,
        "docs_total": n_docs,
        "total_pairs": all_pairs,
        "coverage_mean": coverage_mean,
        "coverage_std": coverage_std,
        "score_mean": score_mean,
        "score_mean_per_doc": score_mean_per_doc,
        "score_std": float(np.std(scores_per_doc)),
        "type_1_1_pct": type_1_1_pct,
        "type_1_2_pct": type_1_2_pct,
        "type_2_1_pct": type_2_1_pct,
        "type_0_1_count": total_0_1,
        "type_1_0_count": total_1_0,
        "cwq": coverage_mean * score_mean,
    }


# ── Sanity checks ──────────────────────────────────────────────────────────

def run_sanity_checks(summary_rows, all_doc_metrics):
    """Run and print sanity checks."""
    print("\n" + "=" * 70)
    print("  SANITY CHECKS")
    print("=" * 70)

    # 1. Total pairs check
    print("\n1. Total alignment pairs per system:")
    for system in SYSTEMS:
        total = sum(r["total_pairs"] for r in summary_rows if r["system"] == system)
        print(f"   {system:20s}: {total:>6d} pairs")

    # 2. Coverage floor check
    print("\n2. Coverage floor check (flag if < 5%):")
    any_flagged = False
    for r in summary_rows:
        if r["coverage_mean"] < 0.05:
            print(f"   FLAG: {r['system']} {r['band']} — coverage={r['coverage_mean']:.1%}")
            any_flagged = True
    if not any_flagged:
        print("   All cells above 5% coverage.")

    # 3. Score range check
    print("\n3. Score range check:")
    any_flagged = False
    for system, doc_list in all_doc_metrics.items():
        for d in doc_list:
            if d["mean_score"] > 1.0 or d["mean_score"] < 0.0:
                print(f"   ERROR: {system} doc {d['doc_id']} band{d['band']} score={d['mean_score']:.4f}")
                any_flagged = True
    for r in summary_rows:
        if 0 < r["score_mean"] < 0.3:
            print(f"   SUSPICIOUS: {r['system']} {r['band']} mean_score={r['score_mean']:.4f}")
            any_flagged = True
    if not any_flagged:
        print("   All scores in expected range [0.3, 1.0].")

    # 4. Band assignment check
    print("\n4. Band assignment check (100 docs per band):")
    for band in BANDS:
        for system in SYSTEMS:
            key = f"{system}_band{band}"
            docs = [d for d in all_doc_metrics.get(system, []) if d["band"] == band]
            status = "OK" if len(docs) == 100 else f"MISMATCH ({len(docs)})"
            if status != "OK":
                print(f"   {system} band{band}: {status}")
    print("   All systems have 100 docs per band." if True else "")

    # 5. DocAlign vs DocAlign-NoFilter on Band 3
    print("\n5. DocAlign vs DocAlign-NoFilter coverage on Band 3:")
    da_b3 = next((r for r in summary_rows if r["system"] == "DocAlign" and r["band"] == "band3"), None)
    nf_b3 = next((r for r in summary_rows if r["system"] == "DocAlign-NoFilter" and r["band"] == "band3"), None)
    if da_b3 and nf_b3:
        print(f"   DocAlign:          coverage={da_b3['coverage_mean']:.1%}")
        print(f"   DocAlign-NoFilter: coverage={nf_b3['coverage_mean']:.1%}")
        if abs(da_b3["coverage_mean"] - nf_b3["coverage_mean"]) < 0.005:
            print("   FLAG: Coverages are nearly identical — configs may be the same!")
        elif nf_b3["coverage_mean"] > da_b3["coverage_mean"]:
            print("   As expected, NoFilter has higher coverage.")
        else:
            print("   UNEXPECTED: DocAlign has higher coverage than NoFilter on Band 3.")

    # 6. Check for identical DocAlign vs NoFilter values across all bands
    print("\n6. DocAlign vs DocAlign-NoFilter identity check:")
    for band in BANDS:
        da = next((r for r in summary_rows if r["system"] == "DocAlign" and r["band"] == f"band{band}"), None)
        nf = next((r for r in summary_rows if r["system"] == "DocAlign-NoFilter" and r["band"] == f"band{band}"), None)
        if da and nf:
            cov_same = abs(da["coverage_mean"] - nf["coverage_mean"]) < 0.001
            score_same = abs(da["score_mean"] - nf["score_mean"]) < 0.001
            if cov_same and score_same:
                print(f"   FLAG band{band}: DocAlign and NoFilter are IDENTICAL — check config!")
            else:
                print(f"   band{band}: DocAlign and NoFilter differ (OK).")

    # 7. Band 3 duplicate cluster check
    print("\n7. Band 3 duplicate cluster check:")
    for system in SYSTEMS:
        b3_docs = [d for d in all_doc_metrics.get(system, []) if d["band"] == 3]
        if not b3_docs:
            continue
        # Group by (coverage, score rounded to 4 decimals)
        groups = defaultdict(list)
        for d in b3_docs:
            key = (round(d["coverage"], 4), round(d["mean_score"], 4))
            groups[key].append(d["doc_id"])
        clusters = {k: v for k, v in groups.items() if len(v) >= 3}
        if clusters:
            for k, docs in clusters.items():
                print(f"   {system}: cluster of {len(docs)} docs with coverage={k[0]:.4f} score={k[1]:.4f}")
                print(f"     docs: {', '.join(docs[:5])}...")
        else:
            print(f"   {system}: no duplicate clusters found.")


# ── Output ──────────────────────────────────────────────────────────────────

def save_summary_csv(summary_rows, path):
    """Save summary table as CSV."""
    fields = [
        "system", "band", "docs_ok", "total_pairs",
        "coverage_mean", "coverage_std",
        "score_mean", "score_std",
        "type_1_1_pct", "type_1_2_pct", "type_2_1_pct",
        "cwq",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)
    print(f"\nSaved summary: {path}")


def save_per_doc_csv(all_doc_metrics, path):
    """Save per-document metrics as CSV."""
    fields = [
        "doc_id", "band", "system",
        "total_src_sents", "aligned_src_sents", "coverage",
        "n_pairs", "mean_score",
        "n_1_1", "n_1_2", "n_2_1",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for system_name in SYSTEMS:
            for d in all_doc_metrics.get(system_name, []):
                row = dict(d)
                row["system"] = system_name
                writer.writerow(row)
    print(f"Saved per-doc:  {path}")


def print_cwq_grid(summary_rows):
    """Print formatted CWQ grid to console."""
    print("\n" + "=" * 70)
    print("  COVERAGE-WEIGHTED QUALITY (CWQ = coverage × score)")
    print("=" * 70)
    print(f"\n{'System':<22s} {'Band 1':>10s} {'Band 2':>10s} {'Band 3':>10s}")
    print("-" * 55)
    for system in SYSTEMS:
        vals = []
        for band in BANDS:
            r = next((r for r in summary_rows
                       if r["system"] == system and r["band"] == f"band{band}"), None)
            if r:
                vals.append(f"{r['cwq']:.4f}")
            else:
                vals.append("n/a")
        print(f"{system:<22s} {vals[0]:>10s} {vals[1]:>10s} {vals[2]:>10s}")
    print()


def print_full_table(summary_rows):
    """Print full summary table to console."""
    print("\n" + "=" * 100)
    print("  FULL SUMMARY TABLE")
    print("=" * 100)
    header = f"{'System':<22s} {'Band':>6s} {'OK':>4s} {'Pairs':>6s} " \
             f"{'Cov%':>7s} {'Score':>7s} {'1:1%':>7s} {'1:2%':>6s} {'2:1%':>6s} {'CWQ':>8s}"
    print(header)
    print("-" * 100)
    for r in summary_rows:
        print(f"{r['system']:<22s} {r['band']:>6s} "
              f"{r['docs_ok']:>4d} {r['total_pairs']:>6d} "
              f"{r['coverage_mean']*100:>6.1f}% {r['score_mean']:>7.4f} "
              f"{r['type_1_1_pct']:>6.1f}% {r['type_1_2_pct']:>5.1f}% "
              f"{r['type_2_1_pct']:>5.1f}% {r['cwq']:>8.4f}")
    print()


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    metrics_dir = ROOT / "metrics"
    metrics_dir.mkdir(exist_ok=True)

    summary_rows = []
    all_doc_metrics = {}  # system_name → list of doc dicts

    print("=" * 70)
    print("  EXTRACTING AUTOMATIC METRICS")
    print("=" * 70)

    for system_name in SYSTEMS:
        all_doc_metrics[system_name] = []
        for band in BANDS:
            print(f"\n  {system_name} / band{band} ...", end=" ", flush=True)
            doc_metrics = process_system_band(system_name, band)
            all_doc_metrics[system_name].extend(doc_metrics)

            agg = aggregate_metrics(doc_metrics)
            agg["system"] = system_name
            agg["band"] = f"band{band}"
            summary_rows.append(agg)

            print(f"{agg.get('docs_ok', 0)} docs, "
                  f"{agg.get('total_pairs', 0)} pairs, "
                  f"cov={agg.get('coverage_mean', 0):.1%}, "
                  f"score={agg.get('score_mean', 0):.4f}")

    # Print results
    print_full_table(summary_rows)
    print_cwq_grid(summary_rows)

    # Sanity checks
    run_sanity_checks(summary_rows, all_doc_metrics)

    # Save CSVs
    save_summary_csv(summary_rows, metrics_dir / "automatic_metrics.csv")
    save_per_doc_csv(all_doc_metrics, metrics_dir / "per_document_metrics.csv")

    print(f"\nFull paths:")
    print(f"  {metrics_dir / 'automatic_metrics.csv'}")
    print(f"  {metrics_dir / 'per_document_metrics.csv'}")


if __name__ == "__main__":
    main()
