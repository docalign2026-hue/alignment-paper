#!/usr/bin/env python3
"""Inspect HPLT DocHPLT parquet files: schema, sample records, and alignment score analysis.

Discovers all alignment score fields present in the data, computes distribution
statistics, and groups scores into configurable bands.  Every piece of output
is written to timestamped log files inside  hplt-preprocessing/logs/.

Usage:
    python inspect_hplt.py \
        --input-dir hplt-preprocessing/data/ca-en \
        --num-docs 5 \
        --stats-sample 5000 \
        --max-files 20
"""

import argparse
import json
import sys
import textwrap
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_log_dir(base: Path) -> Path:
    """Create (if needed) and return the logs directory."""
    log_dir = base / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir


class Logger:
    """Tee: writes simultaneously to a file and to stdout."""

    def __init__(self, path: Path):
        self.path = path
        self.fh = open(path, "w", encoding="utf-8")

    def print(self, *args, **kwargs):
        import io
        buf = io.StringIO()
        print(*args, file=buf, **kwargs)
        text = buf.getvalue()
        sys.stdout.write(text)
        self.fh.write(text)
        self.fh.flush()

    def close(self):
        self.fh.close()


def separator(logger, title=""):
    logger.print(f"\n{'=' * 70}")
    if title:
        logger.print(f"  {title}")
        logger.print(f"{'=' * 70}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Inspect HPLT DocHPLT parquet files and analyse alignment scores"
    )
    parser.add_argument(
        "--input-dir", type=str, required=True,
        help="Path to language-pair directory containing parquet files",
    )
    parser.add_argument(
        "--num-docs", type=int, default=5,
        help="Number of sample documents to print in full (default: 5)",
    )
    parser.add_argument(
        "--stats-sample", type=int, default=5000,
        help="Number of documents to scan for statistics (default: 5000)",
    )
    parser.add_argument(
        "--max-files", type=int, default=20,
        help="Maximum number of parquet files to read (default: 20). "
             "Set to 0 to read all files.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# 1.  Schema inspection
# ---------------------------------------------------------------------------

def inspect_schema(pf, logger):
    separator(logger, "SCHEMA")
    logger.print(pf.schema_arrow)
    logger.print(f"\nNum row groups: {pf.metadata.num_row_groups}")
    logger.print(f"Num rows (this file): {pf.metadata.num_rows}")


# ---------------------------------------------------------------------------
# 2.  Sample documents
# ---------------------------------------------------------------------------

def inspect_sample_docs(pf, num_docs, logger):
    separator(logger, f"SAMPLE DOCUMENTS (first {num_docs})")

    if num_docs <= 0:
        logger.print("  (skipped)")
        return

    batch = next(pf.iter_batches(batch_size=num_docs))
    table = batch.to_pydict()
    n_rows = min(num_docs, len(table["src_doc_id"]))

    for i in range(n_rows):
        logger.print(f"\n--- Document {i} ---")
        logger.print(f"  src_doc_id: {table['src_doc_id'][i]}")
        logger.print(f"  tgt_doc_id: {table['tgt_doc_id'][i]}")
        logger.print(f"  lang_pair:  {table['lang_pair'][i]}")

        src_doc = table["src_doc"][i]
        tgt_doc = table["tgt_doc"][i]

        logger.print(f"\n  src_doc keys: {list(src_doc.keys())}")
        logger.print(f"  tgt_doc keys: {list(tgt_doc.keys())}")

        src_sents = src_doc.get("sentences", [])
        tgt_sents = tgt_doc.get("sentences", [])
        src_ids = src_doc.get("ids", [])
        tgt_ids = tgt_doc.get("ids", [])

        logger.print(f"\n  src sentences: {len(src_sents)}")
        logger.print(f"  tgt sentences: {len(tgt_sents)}")
        logger.print(f"  src ids:       {len(src_ids)}")
        logger.print(f"  tgt ids:       {len(tgt_ids)}")

        # Print sentences (abbreviated for large docs)
        max_show = 10
        for side, ids, sents in [("src", src_ids, src_sents),
                                  ("tgt", tgt_ids, tgt_sents)]:
            if len(sents) <= max_show:
                for j, (sid, sent) in enumerate(zip(ids, sents)):
                    logger.print(f"    {side}[{j}] id={sid}: "
                                 f"{sent[:120]}{'...' if len(sent) > 120 else ''}")
            else:
                for j in range(3):
                    sid, sent = ids[j], sents[j]
                    logger.print(f"    {side}[{j}] id={sid}: "
                                 f"{sent[:120]}{'...' if len(sent) > 120 else ''}")
                logger.print(f"    ... ({len(sents) - 6} more) ...")
                for j in range(len(sents) - 3, len(sents)):
                    sid, sent = ids[j], sents[j]
                    logger.print(f"    {side}[{j}] id={sid}: "
                                 f"{sent[:120]}{'...' if len(sent) > 120 else ''}")

        # Newlines / empty sentences
        src_with_nl = sum(1 for s in src_sents if "\n" in s)
        tgt_with_nl = sum(1 for s in tgt_sents if "\n" in s)
        if src_with_nl or tgt_with_nl:
            logger.print(f"\n  ** Sentences with newlines: src={src_with_nl}, tgt={tgt_with_nl}")
        src_empty = sum(1 for s in src_sents if not s.strip())
        tgt_empty = sum(1 for s in tgt_sents if not s.strip())
        if src_empty or tgt_empty:
            logger.print(f"  ** Empty sentences: src={src_empty}, tgt={tgt_empty}")

        # Alignment preview
        alignment = table["alignment"][i]
        logger.print(f"\n  alignments: {len(alignment)} entries")
        if alignment:
            logger.print(f"  alignment keys: {list(alignment[0].keys())}")
            for j, a in enumerate(alignment[:5]):
                parts = [f"src={a['src']} tgt={a['tgt']}"]
                for k, v in a.items():
                    if k not in ("src", "tgt"):
                        parts.append(f"{k}={v:.4f}")
                logger.print(f"    align[{j}]: {' '.join(parts)}")
            if len(alignment) > 5:
                logger.print(f"    ... ({len(alignment) - 5} more alignments)")

        # ID patterns
        if src_ids:
            logger.print(f"\n  src id pattern: first={src_ids[0]}, last={src_ids[-1]}")
        if tgt_ids:
            logger.print(f"  tgt id pattern: first={tgt_ids[0]}, last={tgt_ids[-1]}")


# ---------------------------------------------------------------------------
# 3.  Collect alignment scores across the dataset
# ---------------------------------------------------------------------------

def collect_alignment_scores(parquet_files, stats_sample, max_files, logger):
    """Iterate across parquet files and collect all alignment score values.

    Returns
    -------
    scores : dict[str, list[float]]
        Mapping from score field name to list of values.
    doc_level : dict[str, list[float]]
        Per-document mean of each score field.
    total_docs : int
    total_alignments : int
    """
    separator(logger, f"COLLECTING ALIGNMENT SCORES  "
              f"(sample={stats_sample} docs, max_files={max_files})")

    scores = defaultdict(list)       # field -> [all values]
    doc_means = defaultdict(list)    # field -> [per-doc mean]
    total_docs = 0
    total_alignments = 0
    score_fields = None

    files_to_read = parquet_files[:max_files] if max_files else parquet_files
    logger.print(f"\nReading {len(files_to_read)} of {len(parquet_files)} parquet files ...")

    for fi, fpath in enumerate(files_to_read):
        pf = pq.ParquetFile(fpath)
        for batch in pf.iter_batches(batch_size=256):
            table = batch.to_pydict()
            for i in range(len(table["src_doc_id"])):
                if total_docs >= stats_sample:
                    break

                alignment = table["alignment"][i]
                if not alignment:
                    total_docs += 1
                    continue

                # Discover score fields from the first non-empty alignment
                if score_fields is None:
                    score_fields = [k for k in alignment[0].keys()
                                    if k not in ("src", "tgt")]
                    logger.print(f"\nDiscovered score fields: {score_fields}")

                doc_scores = defaultdict(list)
                for a in alignment:
                    total_alignments += 1
                    for field in score_fields:
                        val = a.get(field)
                        if val is not None:
                            scores[field].append(val)
                            doc_scores[field].append(val)

                for field in score_fields:
                    if doc_scores[field]:
                        doc_means[field].append(
                            sum(doc_scores[field]) / len(doc_scores[field])
                        )

                total_docs += 1

            if total_docs >= stats_sample:
                break

        logger.print(f"  file {fi+1}/{len(files_to_read)}: "
                     f"{fpath.name}  (docs so far: {total_docs})")
        if total_docs >= stats_sample:
            break

    logger.print(f"\nTotal documents scanned : {total_docs}")
    logger.print(f"Total alignment entries : {total_alignments}")

    return dict(scores), dict(doc_means), total_docs, total_alignments, score_fields or []


# ---------------------------------------------------------------------------
# 4.  Score distribution statistics
# ---------------------------------------------------------------------------

def report_score_statistics(scores, doc_means, total_docs, total_alignments,
                            score_fields, logger):
    separator(logger, "ALIGNMENT SCORE STATISTICS (per alignment entry)")

    for field in score_fields:
        vals = scores.get(field, [])
        if not vals:
            logger.print(f"\n{field}: no values collected")
            continue

        arr = np.array(vals, dtype=np.float64)
        logger.print(f"\n--- {field} ({len(arr):,} values) ---")
        logger.print(f"  min    : {arr.min():.6f}")
        logger.print(f"  max    : {arr.max():.6f}")
        logger.print(f"  mean   : {arr.mean():.6f}")
        logger.print(f"  median : {np.median(arr):.6f}")
        logger.print(f"  std    : {arr.std():.6f}")
        for p in [5, 10, 25, 50, 75, 90, 95]:
            logger.print(f"  p{p:<3d}   : {np.percentile(arr, p):.6f}")

        # How many are exactly 0 or exactly 1?
        n_zero = int((arr == 0.0).sum())
        n_one = int((arr == 1.0).sum())
        logger.print(f"  #exact 0: {n_zero:,} ({100*n_zero/len(arr):.1f}%)")
        logger.print(f"  #exact 1: {n_one:,} ({100*n_one/len(arr):.1f}%)")

    # Per-document means
    separator(logger, "PER-DOCUMENT MEAN SCORES")

    for field in score_fields:
        vals = doc_means.get(field, [])
        if not vals:
            continue
        arr = np.array(vals, dtype=np.float64)
        logger.print(f"\n--- {field} (doc-level mean, {len(arr):,} docs) ---")
        logger.print(f"  min    : {arr.min():.6f}")
        logger.print(f"  max    : {arr.max():.6f}")
        logger.print(f"  mean   : {arr.mean():.6f}")
        logger.print(f"  median : {np.median(arr):.6f}")
        logger.print(f"  std    : {arr.std():.6f}")
        for p in [5, 10, 25, 50, 75, 90, 95]:
            logger.print(f"  p{p:<3d}   : {np.percentile(arr, p):.6f}")


# ---------------------------------------------------------------------------
# 5.  Band analysis
# ---------------------------------------------------------------------------

# Default bands for each known score type.  Each band is (label, low, high)
# where the range is [low, high).  The last band's upper bound is inclusive.
DEFAULT_BANDS = {
    "aligner-score": [
        ("below_0.25", 0.0, 0.25),
        ("0.25-0.50",  0.25, 0.50),
        ("0.50-0.75",  0.50, 0.75),
        ("0.75_up",    0.75, 1.001),  # inclusive of 1.0
    ],
    "bicleaner-score": [
        ("zero",      0.0, 0.001),  # captures exact-0 entries
        ("very_low",  0.001, 0.2),
        ("low",       0.2, 0.4),
        ("moderate",  0.4, 0.6),
        ("high",      0.6, 0.8),
        ("very_high", 0.8, 1.001),
    ],
    "bifixer-score": [
        ("very_low",  0.0, 0.2),
        ("low",       0.2, 0.4),
        ("moderate",  0.4, 0.6),
        ("high",      0.6, 0.8),
        ("very_high", 0.8, 1.001),
    ],
}

# Generic fallback for any unknown score
GENERIC_BANDS = [
    ("very_low",  0.0, 0.2),
    ("low",       0.2, 0.4),
    ("moderate",  0.4, 0.6),
    ("high",      0.6, 0.8),
    ("very_high", 0.8, 1.001),
]


def band_for_value(val, bands):
    for label, lo, hi in bands:
        if lo <= val < hi:
            return label
    return bands[-1][0]  # fallback to last band


def report_band_analysis(scores, doc_means, score_fields, logger):
    separator(logger, "BAND ANALYSIS (per alignment entry)")

    for field in score_fields:
        vals = scores.get(field, [])
        if not vals:
            continue

        bands = DEFAULT_BANDS.get(field, GENERIC_BANDS)
        counts = defaultdict(int)
        for v in vals:
            counts[band_for_value(v, bands)] += 1

        logger.print(f"\n--- {field} ---")
        logger.print(f"  {'Band':<12s} {'Range':<16s} {'Count':>10s} {'%':>8s}")
        logger.print(f"  {'-'*12} {'-'*16} {'-'*10} {'-'*8}")
        for label, lo, hi in bands:
            c = counts.get(label, 0)
            pct = 100 * c / len(vals) if vals else 0
            hi_display = min(hi, 1.0)
            logger.print(f"  {label:<12s} [{lo:.3f}, {hi_display:.3f}{']' if hi > 1 else ')'}"
                         f"  {c:>10,d} {pct:>7.1f}%")

    separator(logger, "BAND ANALYSIS (per-document mean)")

    for field in score_fields:
        vals = doc_means.get(field, [])
        if not vals:
            continue

        bands = DEFAULT_BANDS.get(field, GENERIC_BANDS)
        counts = defaultdict(int)
        for v in vals:
            counts[band_for_value(v, bands)] += 1

        logger.print(f"\n--- {field} (doc-level mean) ---")
        logger.print(f"  {'Band':<12s} {'Range':<16s} {'Count':>10s} {'%':>8s}")
        logger.print(f"  {'-'*12} {'-'*16} {'-'*10} {'-'*8}")
        for label, lo, hi in bands:
            c = counts.get(label, 0)
            pct = 100 * c / len(vals) if vals else 0
            hi_display = min(hi, 1.0)
            logger.print(f"  {label:<12s} [{lo:.3f}, {hi_display:.3f}{']' if hi > 1 else ')'}"
                         f"  {c:>10,d} {pct:>7.1f}%")


# ---------------------------------------------------------------------------
# 6.  General document-level statistics (original functionality)
# ---------------------------------------------------------------------------

def compute_doc_stats(parquet_files, stats_sample, max_files, logger):
    separator(logger, f"DOCUMENT STRUCTURE STATS (sample={stats_sample} docs)")

    src_sent_counts = []
    tgt_sent_counts = []
    alignment_counts = []
    src_newline_docs = 0
    tgt_newline_docs = 0
    src_empty_sent_docs = 0
    tgt_empty_sent_docs = 0
    all_src_keys = set()
    all_tgt_keys = set()
    total_scanned = 0

    files_to_read = parquet_files[:max_files] if max_files else parquet_files

    for fpath in files_to_read:
        pf = pq.ParquetFile(fpath)
        for batch in pf.iter_batches(batch_size=256):
            table = batch.to_pydict()
            for i in range(len(table["src_doc_id"])):
                if total_scanned >= stats_sample:
                    break

                src_doc = table["src_doc"][i]
                tgt_doc = table["tgt_doc"][i]

                all_src_keys.update(src_doc.keys())
                all_tgt_keys.update(tgt_doc.keys())

                src_sents = src_doc.get("sentences", [])
                tgt_sents = tgt_doc.get("sentences", [])

                src_sent_counts.append(len(src_sents))
                tgt_sent_counts.append(len(tgt_sents))
                alignment_counts.append(len(table["alignment"][i]))

                if any("\n" in s for s in src_sents):
                    src_newline_docs += 1
                if any("\n" in s for s in tgt_sents):
                    tgt_newline_docs += 1
                if any(not s.strip() for s in src_sents):
                    src_empty_sent_docs += 1
                if any(not s.strip() for s in tgt_sents):
                    tgt_empty_sent_docs += 1

                total_scanned += 1

            if total_scanned >= stats_sample:
                break
        if total_scanned >= stats_sample:
            break

    logger.print(f"\nDocuments scanned: {total_scanned}")
    logger.print(f"\nAll src_doc keys: {sorted(all_src_keys)}")
    logger.print(f"All tgt_doc keys: {sorted(all_tgt_keys)}")

    for label, counts in [("Source sentences", src_sent_counts),
                           ("Target sentences", tgt_sent_counts),
                           ("Alignments per doc", alignment_counts)]:
        if counts:
            arr = np.array(counts)
            logger.print(f"\n{label}:")
            logger.print(f"  min={arr.min()}, max={arr.max()}, "
                         f"mean={arr.mean():.1f}, median={np.median(arr):.0f}")

    logger.print(f"\nDocs with newlines in sentences: "
                 f"src={src_newline_docs}, tgt={tgt_newline_docs}")
    logger.print(f"Docs with empty sentences:       "
                 f"src={src_empty_sent_docs}, tgt={tgt_empty_sent_docs}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    input_dir = Path(args.input_dir)

    # Resolve project root so that logs/ sits inside hplt-preprocessing/
    script_dir = Path(__file__).resolve().parent
    log_dir = make_log_dir(script_dir)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    lang_pair = input_dir.name  # e.g. "ca-en"
    log_path = log_dir / f"inspect_{lang_pair}_{timestamp}.log"
    logger = Logger(log_path)

    logger.print(f"Log file: {log_path}")
    logger.print(f"Timestamp: {timestamp}")
    logger.print(f"Input dir: {input_dir}")

    # Find parquet files
    parquet_files = sorted(input_dir.glob("*.parquet"))
    if not parquet_files:
        parquet_files = sorted(input_dir.glob("**/*.parquet"))
    if not parquet_files:
        logger.print(f"Error: no parquet files found in {input_dir}")
        logger.close()
        sys.exit(1)

    logger.print(f"\nFound {len(parquet_files)} parquet file(s)")
    for f in parquet_files[:5]:
        logger.print(f"  {f.name}")
    if len(parquet_files) > 5:
        logger.print(f"  ... and {len(parquet_files) - 5} more")

    max_files = args.max_files if args.max_files > 0 else len(parquet_files)

    # --- Schema ---
    pf = pq.ParquetFile(parquet_files[0])
    inspect_schema(pf, logger)

    # --- Sample documents ---
    pf = pq.ParquetFile(parquet_files[0])
    inspect_sample_docs(pf, args.num_docs, logger)

    # --- Document structure stats ---
    compute_doc_stats(parquet_files, args.stats_sample, max_files, logger)

    # --- Alignment score collection ---
    scores, doc_means, total_docs, total_aligns, score_fields = \
        collect_alignment_scores(parquet_files, args.stats_sample,
                                 max_files, logger)

    # --- Score statistics ---
    report_score_statistics(scores, doc_means, total_docs, total_aligns,
                            score_fields, logger)

    # --- Band analysis ---
    report_band_analysis(scores, doc_means, score_fields, logger)

    # --- Summary ---
    separator(logger, "DONE")
    logger.print(f"\nFull log written to: {log_path}")
    logger.close()


if __name__ == "__main__":
    main()
