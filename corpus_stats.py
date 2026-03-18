#!/usr/bin/env python3
"""
Compute corpus statistics from alignment pipeline output, stratified by band.

Usage:
    python corpus_stats.py \
        --chunks_dir data/aligned/ \
        --bands_file hplt-preprocessing/data/bands/final_300.jsonl \
        --output_dir data/stats/
"""

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

BAND_LABELS = {1: "Parallel", 2: "Moderate", 3: "Comparable"}
BAND_DIRS = {1: "hplt_band1_parallel", 2: "hplt_band2_moderate", 3: "hplt_band3_comparable"}

METHOD_SUFFIXES = {
    "pipeline": ("_chunks.jsonl", "_meta.jsonl"),
    "baseline": ("_baseline_chunks.jsonl", "_baseline_meta.jsonl"),
    "vecalign": ("_vecalign_chunks.jsonl", "_vecalign_meta.jsonl"),
}


# ── Helpers ──────────────────────────────────────────────────────────────────

def doc_hash(src_doc_id, tgt_doc_id):
    combined = f"{src_doc_id}|{tgt_doc_id}"
    return hashlib.sha1(combined.encode()).hexdigest()[:16]


def infer_alignment_type(sp):
    """Infer 1:1, 1:2, or 2:1 from sentence pair index spans."""
    src_span = sp["src_idx_end"] - sp["src_idx_start"] + 1
    tgt_span = sp["tgt_idx_end"] - sp["tgt_idx_start"] + 1
    return f"{src_span}:{tgt_span}"


def fmt(val, std=None, decimals=1):
    """Format a value ± std for the table."""
    if std is not None:
        return f"{val:.{decimals}f} ± {std:.{decimals}f}"
    return f"{val:.{decimals}f}"


# ── Load bands file ─────────────────────────────────────────────────────────

def load_bands(bands_file):
    """Return list of dicts with band, doc hash, index within band, and num_src_paragraphs."""
    docs_by_band = defaultdict(list)
    band_counters = defaultdict(int)

    with open(bands_file) as f:
        for line in f:
            doc = json.loads(line)
            band = doc["band"]
            idx = band_counters[band]
            band_counters[band] += 1
            h = doc_hash(doc["src_doc_id"], doc["tgt_doc_id"])

            docs_by_band[band].append({
                "band": band,
                "src_doc_id": doc["src_doc_id"],
                "tgt_doc_id": doc["tgt_doc_id"],
                "hash": h,
                "index": idx,
                "num_src_paragraphs": doc["num_src_paragraphs"],
                "num_tgt_paragraphs": doc["num_tgt_paragraphs"],
                "mean_max_sim": doc["mean_max_sim"],
                "dir_name": f"{idx:06d}_{h}",
            })

    return docs_by_band


# ── Per-document statistics ──────────────────────────────────────────────────

def compute_doc_stats(doc_info, chunks_dir, method="pipeline"):
    """Compute statistics for a single document. Returns None if output missing/empty."""
    band = doc_info["band"]
    band_dir = BAND_DIRS[band]
    dir_name = doc_info["dir_name"]
    chunks_suffix, meta_suffix = METHOD_SUFFIXES[method]

    subdir = Path(chunks_dir) / band_dir / dir_name
    chunks_file = subdir / f"{dir_name}{chunks_suffix}"
    meta_file = subdir / f"{dir_name}{meta_suffix}"

    # Check existence
    if not chunks_file.exists():
        return None, f"chunks file not found: {chunks_file}"
    if chunks_file.stat().st_size == 0:
        return None, f"chunks file empty: {chunks_file}"

    # Load chunks
    chunks = []
    with open(chunks_file) as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))

    if not chunks:
        return None, f"no chunks parsed: {chunks_file}"

    # ── Coverage ──
    # In the pipeline, lang_A=en (tgt in bands file), lang_B=ca (src in bands file).
    # paragraph_pairs[i] = [A_indices, B_indices] = [en_indices, ca_indices].
    # "src" in the bands file = Catalan = B side = index 1 in paragraph_pairs.
    covered_src_paras = set()
    for chunk in chunks:
        for pair in chunk["paragraph_pairs"]:
            # pair[1] = B (ca) paragraph indices = "src" in bands file
            for idx in pair[1]:
                covered_src_paras.add(idx)

    num_src = doc_info["num_src_paragraphs"]
    coverage = len(covered_src_paras) / num_src if num_src > 0 else 0.0

    # ── Chunk stats ──
    n_chunks = len(chunks)
    src_words = [c["src_words"] for c in chunks]
    tgt_words = [c["tgt_words"] for c in chunks]
    avg_scores = [c["avg_score"] for c in chunks]

    # ── Alignment types from meta ──
    type_counts = defaultdict(int)
    total_alignments = 0

    if meta_file.exists() and meta_file.stat().st_size > 0:
        with open(meta_file) as f:
            meta = json.loads(f.readline())

        for sa in meta.get("sentence_alignments", []):
            for sp in sa.get("sentence_pairs", []):
                atype = infer_alignment_type(sp)
                type_counts[atype] += 1
                total_alignments += 1

    type_pcts = {}
    for t in ("1:1", "1:2", "2:1"):
        type_pcts[t] = type_counts[t] / total_alignments * 100 if total_alignments > 0 else 0.0

    return {
        "dir_name": dir_name,
        "coverage": coverage * 100,
        "n_chunks": n_chunks,
        "src_words_per_chunk": np.mean(src_words),
        "tgt_words_per_chunk": np.mean(tgt_words),
        "mean_avg_score": np.mean(avg_scores),
        "type_pcts": type_pcts,
        "total_alignments": total_alignments,
        "covered_src_paras": len(covered_src_paras),
        "num_src_paragraphs": num_src,
    }, None


# ── Aggregate ────────────────────────────────────────────────────────────────

def aggregate_band(doc_stats_list):
    """Aggregate per-document stats into band-level summary."""
    if not doc_stats_list:
        return None

    def arr(key):
        return np.array([d[key] for d in doc_stats_list])

    coverage = arr("coverage")
    n_chunks = arr("n_chunks")
    src_words = arr("src_words_per_chunk")
    tgt_words = arr("tgt_words_per_chunk")
    scores = arr("mean_avg_score")

    type_1_1 = np.array([d["type_pcts"]["1:1"] for d in doc_stats_list])
    type_1_2 = np.array([d["type_pcts"]["1:2"] for d in doc_stats_list])
    type_2_1 = np.array([d["type_pcts"]["2:1"] for d in doc_stats_list])

    return {
        "n_docs": len(doc_stats_list),
        "coverage_mean": float(np.mean(coverage)),
        "coverage_std": float(np.std(coverage)),
        "n_chunks_mean": float(np.mean(n_chunks)),
        "n_chunks_std": float(np.std(n_chunks)),
        "src_words_mean": float(np.mean(src_words)),
        "src_words_std": float(np.std(src_words)),
        "tgt_words_mean": float(np.mean(tgt_words)),
        "tgt_words_std": float(np.std(tgt_words)),
        "score_mean": float(np.mean(scores)),
        "score_std": float(np.std(scores)),
        "type_1_1_mean": float(np.mean(type_1_1)),
        "type_1_1_std": float(np.std(type_1_1)),
        "type_1_2_mean": float(np.mean(type_1_2)),
        "type_1_2_std": float(np.std(type_1_2)),
        "type_2_1_mean": float(np.mean(type_2_1)),
        "type_2_1_std": float(np.std(type_2_1)),
    }


# ── Print table ──────────────────────────────────────────────────────────────

def print_table(band_summaries, band_failures):
    headers = [
        "Band",
        "Docs",
        "Coverage(%)",
        "1:1(%)",
        "1:2(%)",
        "2:1(%)",
        "Chunks/doc",
        "Words/chunk(src)",
        "Align. score",
    ]

    rows = []
    for band in sorted(band_summaries):
        s = band_summaries[band]
        n_fail = len(band_failures.get(band, []))
        label = BAND_LABELS[band]
        doc_str = f"{s['n_docs']}/{s['n_docs'] + n_fail}"

        rows.append([
            label,
            doc_str,
            fmt(s["coverage_mean"], s["coverage_std"]),
            fmt(s["type_1_1_mean"], s["type_1_1_std"]),
            fmt(s["type_1_2_mean"], s["type_1_2_std"]),
            fmt(s["type_2_1_mean"], s["type_2_1_std"]),
            fmt(s["n_chunks_mean"], s["n_chunks_std"]),
            fmt(s["src_words_mean"], s["src_words_std"]),
            fmt(s["score_mean"], s["score_std"], decimals=3),
        ])

    # Compute column widths
    widths = [max(len(h), max(len(r[i]) for r in rows)) for i, h in enumerate(headers)]

    # Print
    header_line = "  ".join(h.ljust(w) for h, w in zip(headers, widths))
    print(header_line)
    print("─" * len(header_line))
    for row in rows:
        print("  ".join(v.ljust(w) for v, w in zip(row, widths)))
    print()

    # Failures summary
    for band in sorted(band_failures):
        failures = band_failures[band]
        if failures:
            print(f"{BAND_LABELS[band]}: {len(failures)} documents with no output (excluded from stats)")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Corpus statistics by band")
    parser.add_argument("--chunks_dir", required=True, help="Base output directory (e.g. data/aligned/)")
    parser.add_argument("--bands_file", required=True, help="Path to final_300.jsonl")
    parser.add_argument("--output_dir", required=True, help="Where to write corpus_stats.json")
    parser.add_argument("--method", choices=["pipeline", "baseline", "vecalign"],
                        default="pipeline",
                        help="Which method's output to analyse (default: pipeline)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    method = args.method
    docs_by_band = load_bands(args.bands_file)
    print(f"Method: {method}")
    print(f"Loaded {sum(len(v) for v in docs_by_band.values())} documents across {len(docs_by_band)} bands\n")

    all_band_summaries = {}
    all_band_doc_stats = {}
    all_band_failures = {}

    for band in sorted(docs_by_band):
        label = BAND_LABELS[band]
        docs = docs_by_band[band]
        print(f"Processing band {band} ({label}): {len(docs)} documents")

        doc_stats_list = []
        failures = []

        for doc_info in docs:
            stats, err = compute_doc_stats(doc_info, args.chunks_dir, method=method)
            if stats is None:
                failures.append({"dir_name": doc_info["dir_name"], "error": err})
                print(f"  WARNING: {doc_info['dir_name']}: {err}")
            else:
                doc_stats_list.append(stats)

        summary = aggregate_band(doc_stats_list)
        if summary:
            all_band_summaries[band] = summary
        all_band_doc_stats[band] = doc_stats_list
        all_band_failures[band] = failures

        n_ok = len(doc_stats_list)
        n_fail = len(failures)
        print(f"  {n_ok} succeeded, {n_fail} failed/empty\n")

    # Print table
    print("=" * 80)
    print(f"  CORPUS STATISTICS BY BAND — {method.upper()}")
    print("=" * 80)
    print()
    print_table(all_band_summaries, all_band_failures)

    # Save JSON
    output = {
        "method": method,
        "band_summaries": {
            str(b): {**s, "label": BAND_LABELS[b]} for b, s in all_band_summaries.items()
        },
        "per_document": {
            str(b): stats for b, stats in all_band_doc_stats.items()
        },
        "failures": {
            str(b): f for b, f in all_band_failures.items()
        },
    }

    out_path = os.path.join(args.output_dir, f"corpus_stats_{method}.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nFull statistics written to {out_path}")


if __name__ == "__main__":
    main()
