#!/usr/bin/env python3
"""Fast aligner-score band distribution across the full dataset.

Only reads the 'alignment' column from parquet (skips heavy text columns),
making it much faster than the full inspect script.

Usage:
    python score_distribution.py --input-dir hplt-preprocessing/data/ca-en
"""

import argparse
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

BANDS = [
    ("below_0.25", 0.0, 0.25),
    ("0.25-0.50",  0.25, 0.50),
    ("0.50-0.75",  0.50, 0.75),
    ("0.75_up",    0.75, 1.001),
]


def band_for_value(val):
    for label, lo, hi in BANDS:
        if lo <= val < hi:
            return label
    return BANDS[-1][0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=str, required=True)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    log_dir = Path(__file__).resolve().parent / "logs"
    log_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"score_dist_{input_dir.name}_{timestamp}.log"

    files = sorted(input_dir.glob("*.parquet"))
    if not files:
        print(f"No parquet files in {input_dir}")
        sys.exit(1)

    doc_means = []
    total_docs = 0
    total_alignments = 0
    entry_band_counts = defaultdict(int)

    for fi, fpath in enumerate(files):
        # Read ONLY the alignment column — skips src_doc/tgt_doc text entirely
        table = pq.read_table(fpath, columns=["alignment"])
        alignments_col = table.column("alignment").to_pylist()

        for alignment in alignments_col:
            total_docs += 1
            if not alignment:
                continue

            scores = []
            for a in alignment:
                val = a.get("aligner-score")
                if val is not None:
                    scores.append(val)
                    total_alignments += 1
                    entry_band_counts[band_for_value(val)] += 1

            if scores:
                doc_means.append(sum(scores) / len(scores))

        print(f"  [{fi+1}/{len(files)}] {fpath.name}  "
              f"(docs: {total_docs:,})", flush=True)

    # Compute results
    doc_means_arr = np.array(doc_means, dtype=np.float64)
    doc_band_counts = defaultdict(int)
    for m in doc_means:
        doc_band_counts[band_for_value(m)] += 1

    # Build output
    lines = []
    lines.append(f"Dataset: {input_dir}")
    lines.append(f"Files: {len(files)}")
    lines.append(f"Total documents: {total_docs:,}")
    lines.append(f"Docs with alignments: {len(doc_means):,}")
    lines.append(f"Total alignment entries: {total_alignments:,}")
    lines.append("")
    lines.append("=" * 60)
    lines.append("  PER-ALIGNMENT-ENTRY BANDS (aligner-score)")
    lines.append("=" * 60)
    lines.append(f"  {'Band':<12s} {'Count':>12s} {'%':>8s}")
    lines.append(f"  {'-'*12} {'-'*12} {'-'*8}")
    for label, lo, hi in BANDS:
        c = entry_band_counts.get(label, 0)
        pct = 100 * c / total_alignments if total_alignments else 0
        lines.append(f"  {label:<12s} {c:>12,d} {pct:>7.1f}%")
    lines.append("")
    lines.append("=" * 60)
    lines.append("  PER-DOCUMENT MEAN BANDS (aligner-score)")
    lines.append("=" * 60)
    lines.append(f"  {'Band':<12s} {'Count':>12s} {'%':>8s}")
    lines.append(f"  {'-'*12} {'-'*12} {'-'*8}")
    for label, lo, hi in BANDS:
        c = doc_band_counts.get(label, 0)
        pct = 100 * c / len(doc_means) if doc_means else 0
        lines.append(f"  {label:<12s} {c:>12,d} {pct:>7.1f}%")
    lines.append("")
    lines.append("=" * 60)
    lines.append("  DOC-LEVEL MEAN STATISTICS")
    lines.append("=" * 60)
    lines.append(f"  min    : {doc_means_arr.min():.6f}")
    lines.append(f"  max    : {doc_means_arr.max():.6f}")
    lines.append(f"  mean   : {doc_means_arr.mean():.6f}")
    lines.append(f"  median : {np.median(doc_means_arr):.6f}")
    lines.append(f"  std    : {doc_means_arr.std():.6f}")
    for p in [5, 10, 25, 50, 75, 90, 95]:
        lines.append(f"  p{p:<3d}   : {np.percentile(doc_means_arr, p):.6f}")

    output = "\n".join(lines)
    print("\n" + output)

    with open(log_path, "w") as f:
        f.write(output + "\n")
    print(f"\nLog written to: {log_path}")


if __name__ == "__main__":
    main()
