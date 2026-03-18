#!/usr/bin/env python3
"""Fast paragraph-count distribution across the full dataset.

Reads only src_doc.ids and tgt_doc.ids (skips all text), counts unique
paragraph numbers per document using the X.Y ID convention.

Usage:
    python paragraph_counts.py --input-dir hplt-preprocessing/data/ca-en
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def count_paragraphs(ids):
    """Count unique paragraph numbers from IDs like '3.2' -> paragraph 3."""
    return len(set(sid.split(".")[0] for sid in ids))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=str, required=True)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    log_dir = Path(__file__).resolve().parent / "logs"
    log_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"para_counts_{input_dir.name}_{timestamp}.log"

    files = sorted(input_dir.glob("*.parquet"))
    if not files:
        print(f"No parquet files in {input_dir}")
        sys.exit(1)

    src_para_counts = []
    tgt_para_counts = []

    for fi, fpath in enumerate(files):
        # Read ONLY the nested ids fields — no text loaded
        table = pq.read_table(fpath, columns=["src_doc.ids", "tgt_doc.ids"])
        src_col = table.column(0)
        tgt_col = table.column(1)

        for i in range(len(table)):
            src_ids = src_col[i].as_py()
            tgt_ids = tgt_col[i].as_py()
            src_para_counts.append(count_paragraphs(src_ids))
            tgt_para_counts.append(count_paragraphs(tgt_ids))

        print(f"  [{fi+1}/{len(files)}] {fpath.name}  "
              f"(docs: {len(src_para_counts):,})", flush=True)

    src = np.array(src_para_counts)
    tgt = np.array(tgt_para_counts)

    lines = []
    lines.append(f"Dataset: {input_dir}")
    lines.append(f"Files: {len(files)}")
    lines.append(f"Total documents: {len(src):,}")

    for label, arr in [("Source paragraphs per doc", src),
                        ("Target paragraphs per doc", tgt)]:
        lines.append("")
        lines.append("=" * 60)
        lines.append(f"  {label}")
        lines.append("=" * 60)
        lines.append(f"  min    : {arr.min()}")
        lines.append(f"  max    : {arr.max()}")
        lines.append(f"  mean   : {arr.mean():.1f}")
        lines.append(f"  median : {np.median(arr):.0f}")
        lines.append(f"  std    : {arr.std():.1f}")
        for p in [5, 10, 25, 50, 75, 90, 95]:
            lines.append(f"  p{p:<3d}   : {np.percentile(arr, p):.0f}")

        # Distribution buckets
        lines.append("")
        lines.append(f"  {'Paragraphs':<14s} {'Count':>12s} {'%':>8s}")
        lines.append(f"  {'-'*14} {'-'*12} {'-'*8}")
        buckets = [(1, 1), (2, 3), (4, 5), (6, 10), (11, 20),
                   (21, 50), (51, 100), (101, None)]
        for lo, hi in buckets:
            if hi is None:
                mask = arr >= lo
                label_b = f"{lo}+"
            else:
                mask = (arr >= lo) & (arr <= hi)
                label_b = f"{lo}-{hi}" if lo != hi else str(lo)
            c = int(mask.sum())
            pct = 100 * c / len(arr)
            lines.append(f"  {label_b:<14s} {c:>12,d} {pct:>7.1f}%")

    output = "\n".join(lines)
    print("\n" + output)

    with open(log_path, "w") as f:
        f.write(output + "\n")
    print(f"\nLog written to: {log_path}")


if __name__ == "__main__":
    main()
