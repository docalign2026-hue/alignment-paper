#!/usr/bin/env python3
"""Compute alignment statistics from any output directory under data/aligned/.

Single-directory mode:
    python alignment_stats.py --input_dir data/aligned/pipeline_band1_parallel/ \
                              --output data/stats/pipeline_band1_parallel_stats.json

Batch mode (iterates over all subdirectories):
    python alignment_stats.py --all --aligned_root data/aligned/ --stats_root data/stats/

The script infers {system}_{band}[_{mode}] from the directory name and uses
the correct file suffix for each system:
    pipeline  → {name}_chunks.jsonl  / {name}_meta.jsonl
    baseline  → {name}_baseline_chunks.jsonl / {name}_baseline_meta.jsonl
    vecalign  → {name}_vecalign_chunks.jsonl / {name}_vecalign_meta.jsonl
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# ── File-suffix conventions ──────────────────────────────────────────────────

SYSTEM_SUFFIXES = {
    "pipeline": ("_chunks.jsonl", "_meta.jsonl"),
    "baseline": ("_baseline_chunks.jsonl", "_baseline_meta.jsonl"),
    "vecalign": ("_vecalign_chunks.jsonl", "_vecalign_meta.jsonl"),
}

# ── Helpers ──────────────────────────────────────────────────────────────────

def parse_dir_name(dirname):
    """Parse a directory name like 'pipeline_band1_parallel' into components.

    Returns (system, band, mode) where mode may be None for baseline/vecalign.
    Returns (None, None, None) if the name doesn't match.
    """
    m = re.match(r'^(pipeline|baseline|vecalign)_(band[123])(?:_(.+))?$', dirname)
    if m:
        return m.group(1), m.group(2), m.group(3)
    return None, None, None


def infer_alignment_type(sp):
    """Infer alignment type (e.g. '1:1', '1:2') from sentence pair spans."""
    src_span = sp["src_idx_end"] - sp["src_idx_start"] + 1
    tgt_span = sp["tgt_idx_end"] - sp["tgt_idx_start"] + 1
    return f"{src_span}:{tgt_span}"


def count_raw_paragraphs(raw_root, band, doc_name):
    """Count paragraphs in raw input files for coverage calculation.

    Returns (n_A, n_B) or (None, None) if files not found.
    """
    doc_dir = Path(raw_root) / band / doc_name
    if not doc_dir.is_dir():
        return None, None
    jsonl_files = sorted(doc_dir.glob("*.jsonl"))
    if len(jsonl_files) != 2:
        return None, None
    counts = []
    for f in jsonl_files:
        with open(f) as fh:
            counts.append(sum(1 for line in fh if line.strip()))
    return counts[0], counts[1]


# ── Per-document statistics ──────────────────────────────────────────────────

def compute_doc_stats(doc_dir, chunks_suffix, meta_suffix, raw_root=None, band=None):
    """Compute stats for one document. Returns (stats_dict, error_string)."""
    doc_dir = Path(doc_dir)
    name = doc_dir.name
    chunks_file = doc_dir / f"{name}{chunks_suffix}"
    meta_file = doc_dir / f"{name}{meta_suffix}"

    if not chunks_file.exists():
        return None, f"chunks file not found: {chunks_file}"
    if chunks_file.stat().st_size == 0:
        return None, f"chunks file empty: {chunks_file}"

    chunks = []
    with open(chunks_file) as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))

    if not chunks:
        return None, f"no chunks parsed: {chunks_file}"

    # Coverage: count unique paragraphs on each side
    # paragraph_pairs[i] = [A_indices, B_indices]
    covered_A = set()
    covered_B = set()
    for chunk in chunks:
        for pair in chunk.get("paragraph_pairs", []):
            for idx in pair[0]:
                covered_A.add(idx)
            for idx in pair[1]:
                covered_B.add(idx)

    # Get total paragraph counts from raw input for coverage %
    coverage = None
    if raw_root and band:
        n_A, n_B = count_raw_paragraphs(raw_root, band, name)
        if n_A is not None and n_B is not None:
            total = max(n_A, n_B)
            covered = max(len(covered_A), len(covered_B))
            coverage = covered / total * 100 if total > 0 else 0.0

    # Chunk stats
    n_chunks = len(chunks)
    src_words = [c["src_words"] for c in chunks]
    tgt_words = [c["tgt_words"] for c in chunks]
    avg_scores = [c["avg_score"] for c in chunks]

    # Alignment types from meta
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
        "doc_name": name,
        "coverage": coverage,
        "n_chunks": n_chunks,
        "src_words_per_chunk": float(np.mean(src_words)),
        "tgt_words_per_chunk": float(np.mean(tgt_words)),
        "mean_avg_score": float(np.mean(avg_scores)),
        "type_pcts": type_pcts,
        "total_alignments": total_alignments,
    }, None


# ── Aggregate ────────────────────────────────────────────────────────────────

def aggregate(doc_stats_list):
    """Aggregate per-document stats into a summary dict."""
    if not doc_stats_list:
        return None

    coverage_vals = [d["coverage"] for d in doc_stats_list if d["coverage"] is not None]
    n_chunks = np.array([d["n_chunks"] for d in doc_stats_list])
    scores = np.array([d["mean_avg_score"] for d in doc_stats_list])
    src_words = np.array([d["src_words_per_chunk"] for d in doc_stats_list])

    type_1_1 = np.array([d["type_pcts"]["1:1"] for d in doc_stats_list])

    result = {
        "n_docs": len(doc_stats_list),
        "n_chunks_mean": float(np.mean(n_chunks)),
        "n_chunks_std": float(np.std(n_chunks)),
        "score_mean": float(np.mean(scores)),
        "score_std": float(np.std(scores)),
        "src_words_mean": float(np.mean(src_words)),
        "src_words_std": float(np.std(src_words)),
        "type_1_1_mean": float(np.mean(type_1_1)),
    }
    if coverage_vals:
        result["coverage_mean"] = float(np.mean(coverage_vals))
        result["coverage_std"] = float(np.std(coverage_vals))
    else:
        result["coverage_mean"] = None
        result["coverage_std"] = None

    return result


# ── Process one directory ────────────────────────────────────────────────────

def process_directory(input_dir, system=None, band=None, raw_root=None):
    """Process all doc subdirs in an aligned output directory.

    Returns (summary_dict, doc_stats_list, failures_list).
    """
    input_dir = Path(input_dir)
    dirname = input_dir.name

    if system is None:
        system, band_inferred, _ = parse_dir_name(dirname)
        if band is None:
            band = band_inferred

    if system is None:
        system = "pipeline"  # fallback

    chunks_suffix, meta_suffix = SYSTEM_SUFFIXES.get(system, SYSTEM_SUFFIXES["pipeline"])

    subdirs = sorted([d for d in input_dir.iterdir() if d.is_dir()])
    doc_stats_list = []
    failures = []

    for doc_dir in subdirs:
        stats, err = compute_doc_stats(doc_dir, chunks_suffix, meta_suffix,
                                       raw_root=raw_root, band=band)
        if stats is None:
            failures.append({"doc_name": doc_dir.name, "error": err})
        else:
            doc_stats_list.append(stats)

    summary = aggregate(doc_stats_list)
    return summary, doc_stats_list, failures


# ── Print table ──────────────────────────────────────────────────────────────

def fmt(val, decimals=1):
    if val is None:
        return "n/a"
    return f"{val:.{decimals}f}"


def print_summary_table(rows):
    """Print a formatted table from a list of row dicts."""
    headers = ["system", "band", "mode", "docs_ok", "docs_failed",
               "coverage_mean", "score_mean"]
    col_widths = {h: len(h) for h in headers}
    formatted_rows = []

    for r in rows:
        vals = {
            "system": r.get("system") or "?",
            "band": r.get("band") or "?",
            "mode": r.get("mode") or "-",
            "docs_ok": str(r.get("docs_ok", 0)),
            "docs_failed": str(r.get("docs_failed", 0)),
            "coverage_mean": fmt(r.get("coverage_mean")),
            "score_mean": fmt(r.get("score_mean"), decimals=3),
        }
        formatted_rows.append(vals)
        for h in headers:
            col_widths[h] = max(col_widths[h], len(vals[h]))

    header_line = " | ".join(h.ljust(col_widths[h]) for h in headers)
    print(header_line)
    print("-+-".join("-" * col_widths[h] for h in headers))
    for vals in formatted_rows:
        print(" | ".join(vals[h].ljust(col_widths[h]) for h in headers))
    print()


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Compute alignment statistics from output directories")

    # Single-directory mode
    parser.add_argument("--input_dir",
                        help="Single aligned output directory to analyse")
    parser.add_argument("--output",
                        help="Output JSON path (single-dir mode)")

    # Batch mode
    parser.add_argument("--all", action="store_true",
                        help="Batch mode: iterate over all subdirs of --aligned_root")
    parser.add_argument("--aligned_root", default="data/aligned/",
                        help="Root of aligned output directories (default: data/aligned/)")
    parser.add_argument("--stats_root", default="data/stats/",
                        help="Where to write stats JSON files (default: data/stats/)")

    # Shared
    parser.add_argument("--raw_root", default="data/raw/",
                        help="Root of raw input data for coverage (default: data/raw/)")

    args = parser.parse_args()

    if not args.all and not args.input_dir:
        parser.error("Either --input_dir or --all is required")

    if args.all:
        aligned_root = Path(args.aligned_root)
        stats_root = Path(args.stats_root)
        stats_root.mkdir(parents=True, exist_ok=True)

        table_rows = []

        for subdir in sorted(aligned_root.iterdir()):
            if not subdir.is_dir() or subdir.is_symlink():
                continue
            dirname = subdir.name
            system, band, mode = parse_dir_name(dirname)
            if system is None:
                continue  # skip non-matching dirs (apdcat, conselh, etc.)

            print(f"Processing {dirname} ...", flush=True)
            summary, doc_stats, failures = process_directory(
                subdir, system=system, band=band, raw_root=args.raw_root)

            out_path = stats_root / f"{dirname}_stats.json"
            output = {
                "directory": dirname,
                "system": system,
                "band": band,
                "mode": mode,
                "summary": summary,
                "per_document": doc_stats,
                "failures": failures,
            }
            with open(out_path, "w") as f:
                json.dump(output, f, indent=2, ensure_ascii=False)

            n_ok = len(doc_stats)
            n_fail = len(failures)
            print(f"  {n_ok} ok, {n_fail} failed -> {out_path}")

            table_rows.append({
                "system": system,
                "band": band,
                "mode": mode or "-",
                "docs_ok": n_ok,
                "docs_failed": n_fail,
                "coverage_mean": summary["coverage_mean"] if summary else None,
                "score_mean": summary["score_mean"] if summary else None,
            })

        print()
        print("=" * 80)
        print("  SUMMARY")
        print("=" * 80)
        print()
        print_summary_table(table_rows)

    else:
        input_dir = Path(args.input_dir)
        dirname = input_dir.name
        system, band, mode = parse_dir_name(dirname)

        print(f"Processing {dirname} (system={system}, band={band}, mode={mode})")
        summary, doc_stats, failures = process_directory(
            input_dir, system=system, band=band, raw_root=args.raw_root)

        n_ok = len(doc_stats)
        n_fail = len(failures)
        print(f"  {n_ok} ok, {n_fail} failed")

        if summary:
            cov = fmt(summary.get("coverage_mean"))
            score = fmt(summary["score_mean"], decimals=3)
            print(f"  Coverage: {cov}%  Score: {score}")

        output = {
            "directory": dirname,
            "system": system,
            "band": band,
            "mode": mode,
            "summary": summary,
            "per_document": doc_stats,
            "failures": failures,
        }

        out_path = args.output
        if out_path is None:
            out_path = f"data/stats/{dirname}_stats.json"

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        print(f"\nWritten to {out_path}")


if __name__ == "__main__":
    main()
