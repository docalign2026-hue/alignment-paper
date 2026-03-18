#!/usr/bin/env python3
"""Extract a random sample of multi-paragraph documents from HPLT data.

Two-pass approach for efficiency:
  Pass 1 — Read only IDs (no text). Filter to docs with >= min_paragraphs
            on both sides. Use reservoir sampling to select sample_size docs.
  Pass 2 — Re-read only the parquet files containing selected docs and
            collect full text + alignments.

Output: JSONL with paragraphs clearly grouped, plus a metadata JSON file.

Usage:
    python extract_sample.py \
        --input-dir hplt-preprocessing/data/ca-en \
        --sample-size 3000 \
        --min-paragraphs 20 \
        --seed 42
"""

import argparse
import json
import random
import sys
from collections import defaultdict, OrderedDict
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def count_paragraphs(ids):
    """Count unique paragraph numbers from IDs like '3.2' -> paragraph 3."""
    return len(set(sid.split(".")[0] for sid in ids))


def group_sentences_into_paragraphs(ids, sentences):
    """Group sentences by paragraph using the X.Y ID convention.

    Returns a list of {"para_id": str, "sentences": [str, ...]}.
    """
    paras = OrderedDict()
    for sid, sent in zip(ids, sentences):
        para_id = sid.split(".")[0]
        if para_id not in paras:
            paras[para_id] = []
        paras[para_id].append(sent)
    return [{"para_id": pid, "sentences": sents}
            for pid, sents in paras.items()]


# ---------------------------------------------------------------------------
# Pass 1: Reservoir sampling on IDs only
# ---------------------------------------------------------------------------

def pass1_reservoir_sample(parquet_files, sample_size, min_paragraphs, seed):
    """Scan all files reading only IDs. Return selected (file_idx, row_idx) pairs."""
    rng = random.Random(seed)

    # Reservoir: list of (file_idx, row_idx) tuples
    reservoir = []
    total_qualifying = 0

    for fi, fpath in enumerate(parquet_files):
        table = pq.read_table(fpath, columns=["src_doc.ids", "tgt_doc.ids"])
        src_col = table.column(0)
        tgt_col = table.column(1)

        for row_idx in range(len(table)):
            src_ids = src_col[row_idx].as_py()
            tgt_ids = tgt_col[row_idx].as_py()

            if (count_paragraphs(src_ids) >= min_paragraphs and
                    count_paragraphs(tgt_ids) >= min_paragraphs):
                total_qualifying += 1

                # Algorithm R reservoir sampling
                if len(reservoir) < sample_size:
                    reservoir.append((fi, row_idx))
                else:
                    j = rng.randint(0, total_qualifying - 1)
                    if j < sample_size:
                        reservoir[j] = (fi, row_idx)

        print(f"  Pass 1 [{fi+1}/{len(parquet_files)}] {fpath.name}  "
              f"qualifying: {total_qualifying:,}", flush=True)

    return reservoir, total_qualifying


# ---------------------------------------------------------------------------
# Pass 2: Collect full data for selected rows
# ---------------------------------------------------------------------------

def pass2_collect(parquet_files, selected, min_paragraphs):
    """Read full data for the selected (file_idx, row_idx) pairs."""
    # Group selections by file for efficient reading
    by_file = defaultdict(list)
    for fi, row_idx in selected:
        by_file[fi].append(row_idx)

    docs = []
    files_to_read = sorted(by_file.keys())
    print(f"\n  Pass 2: reading {len(files_to_read)} files for "
          f"{len(selected)} selected docs ...", flush=True)

    for fi in files_to_read:
        row_indices = set(by_file[fi])
        fpath = parquet_files[fi]
        table = pq.read_table(fpath)
        table_dict = table.to_pydict()

        for row_idx in sorted(row_indices):
            src_doc = table_dict["src_doc"][row_idx]
            tgt_doc = table_dict["tgt_doc"][row_idx]

            src_paras = group_sentences_into_paragraphs(
                src_doc["ids"], src_doc["sentences"])
            tgt_paras = group_sentences_into_paragraphs(
                tgt_doc["ids"], tgt_doc["sentences"])

            # Serialise alignment entries
            raw_alignment = table_dict["alignment"][row_idx]
            alignments = []
            for a in raw_alignment:
                entry = {"src": a["src"], "tgt": a["tgt"]}
                for k, v in a.items():
                    if k not in ("src", "tgt"):
                        entry[k] = round(float(v), 6) if v is not None else None
                alignments.append(entry)

            docs.append({
                "src_doc_id": table_dict["src_doc_id"][row_idx],
                "tgt_doc_id": table_dict["tgt_doc_id"][row_idx],
                "src_paragraphs": src_paras,
                "tgt_paragraphs": tgt_paras,
                "num_src_paragraphs": len(src_paras),
                "num_tgt_paragraphs": len(tgt_paras),
                "existing_alignments": alignments,
            })

        print(f"    file {fi}: {fpath.name}  "
              f"({len(row_indices)} docs collected)", flush=True)

    return docs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Extract a random sample of multi-paragraph HPLT documents"
    )
    parser.add_argument("--input-dir", type=str, required=True)
    parser.add_argument("--sample-size", type=int, default=3000)
    parser.add_argument("--min-paragraphs", type=int, default=20,
                        help="Minimum paragraphs on BOTH sides (default: 20)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    script_dir = Path(__file__).resolve().parent
    log_dir = script_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    sample_dir = script_dir / "data" / "sample"
    sample_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    lang_pair = input_dir.name

    parquet_files = sorted(input_dir.glob("*.parquet"))
    if not parquet_files:
        print(f"No parquet files in {input_dir}")
        sys.exit(1)

    print(f"Input: {input_dir} ({len(parquet_files)} files)")
    print(f"Sample size: {args.sample_size}")
    print(f"Min paragraphs (both sides): {args.min_paragraphs}")
    print(f"Seed: {args.seed}")
    print()

    # --- Pass 1: reservoir sample ---
    print("=== PASS 1: Reservoir sampling (IDs only) ===")
    selected, total_qualifying = pass1_reservoir_sample(
        parquet_files, args.sample_size, args.min_paragraphs, args.seed)

    actual_sample = len(selected)
    print(f"\nTotal qualifying docs: {total_qualifying:,}")
    print(f"Selected for sample:   {actual_sample:,}")

    if actual_sample == 0:
        print("No qualifying documents found. Exiting.")
        sys.exit(1)

    # --- Pass 2: collect full data ---
    print("\n=== PASS 2: Collecting full document data ===")
    docs = pass2_collect(parquet_files, selected, args.min_paragraphs)

    # --- Write JSONL ---
    jsonl_name = f"{lang_pair}_sample_{actual_sample}.jsonl"
    jsonl_path = sample_dir / jsonl_name
    print(f"\nWriting {len(docs)} documents to {jsonl_path} ...")

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for i, doc in enumerate(docs):
            doc["doc_index"] = i
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    # --- Write metadata ---
    src_para_counts = [d["num_src_paragraphs"] for d in docs]
    tgt_para_counts = [d["num_tgt_paragraphs"] for d in docs]
    src_arr = np.array(src_para_counts)
    tgt_arr = np.array(tgt_para_counts)

    meta = {
        "timestamp": timestamp,
        "input_dir": str(input_dir),
        "lang_pair": lang_pair,
        "total_docs_in_dataset": sum(
            pq.read_metadata(f).num_rows for f in parquet_files),
        "total_qualifying_docs": total_qualifying,
        "sample_size": actual_sample,
        "min_paragraphs": args.min_paragraphs,
        "seed": args.seed,
        "src_paragraphs": {
            "min": int(src_arr.min()), "max": int(src_arr.max()),
            "mean": round(float(src_arr.mean()), 1),
            "median": round(float(np.median(src_arr)), 0),
        },
        "tgt_paragraphs": {
            "min": int(tgt_arr.min()), "max": int(tgt_arr.max()),
            "mean": round(float(tgt_arr.mean()), 1),
            "median": round(float(np.median(tgt_arr)), 0),
        },
        "jsonl_file": jsonl_name,
    }

    meta_path = sample_dir / f"{lang_pair}_sample_{actual_sample}_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"Metadata written to {meta_path}")

    # --- Log ---
    log_path = log_dir / f"extract_sample_{lang_pair}_{timestamp}.log"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"Log written to {log_path}")

    # --- Summary ---
    print(f"\n{'='*60}")
    print(f"  EXTRACTION COMPLETE")
    print(f"{'='*60}")
    print(f"  Total dataset:      {meta['total_docs_in_dataset']:,} docs")
    print(f"  Qualifying (>={args.min_paragraphs} paras both sides): "
          f"{total_qualifying:,} docs")
    print(f"  Sampled:            {actual_sample:,} docs")
    print(f"  Src paragraphs:     min={src_arr.min()}, max={src_arr.max()}, "
          f"mean={src_arr.mean():.1f}, median={np.median(src_arr):.0f}")
    print(f"  Tgt paragraphs:     min={tgt_arr.min()}, max={tgt_arr.max()}, "
          f"mean={tgt_arr.mean():.1f}, median={np.median(tgt_arr):.0f}")
    print(f"  Output: {jsonl_path}")


if __name__ == "__main__":
    main()
