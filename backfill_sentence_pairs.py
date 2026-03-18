#!/usr/bin/env python3
"""Backfill _sentence_pairs.jsonl from existing _meta.jsonl for DocAlign outputs.

DocAlign docs were processed before _sentence_pairs.jsonl writing was added to
output_builder.py.  This script reads the sentence_alignments already stored in
each *_meta.jsonl and writes the flat per-pair JSONL alongside it.

Safe to re-run: skips any doc that already has a _sentence_pairs.jsonl.

Usage (from project root):
    python backfill_sentence_pairs.py
"""

import json
from pathlib import Path

DIRS = [
    "data/paper/docalign_orig/band1_parallel",
    "data/paper/docalign_orig/band1_comparable",
    "data/paper/docalign_orig/band2_parallel",
    "data/paper/docalign_orig/band2_comparable",
    "data/paper/docalign_orig/band3_parallel",
    "data/paper/docalign_orig/band3_comparable",
    "data/paper/docalign_nofilter/band1",
    "data/paper/docalign_nofilter/band2",
    "data/paper/docalign_nofilter/band3",
]


def write_sentence_pairs(sent_alignments, out_path, doc_id):
    with open(out_path, "w", encoding="utf-8") as f:
        for entry in sent_alignments:
            src_para_idx = list(entry["paragraph_A"])
            tgt_para_idx = list(entry["paragraph_B"])
            for sp in entry["sentence_pairs"]:
                src_span = sp["src_idx_end"] - sp["src_idx_start"] + 1
                tgt_span = sp["tgt_idx_end"] - sp["tgt_idx_start"] + 1
                record = {
                    "doc_id": doc_id,
                    "src_text": sp["src_text"],
                    "tgt_text": sp["tgt_text"],
                    "alignment_type": f"{src_span}:{tgt_span}",
                    "src_para_idx": src_para_idx,
                    "tgt_para_idx": tgt_para_idx,
                    "score": sp["score"],
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    for d in DIRS:
        base = Path(d)
        if not base.exists():
            print(f"SKIP (missing): {d}")
            continue

        written = skipped = errors = 0
        for doc_dir in sorted(base.iterdir()):
            if not doc_dir.is_dir():
                continue
            name = doc_dir.name

            meta_files = list(doc_dir.glob("*_meta.jsonl"))
            if not meta_files:
                continue

            sp_files = list(doc_dir.glob("*_sentence_pairs.jsonl"))
            if sp_files:
                skipped += 1
                continue

            try:
                meta = json.loads(meta_files[0].read_text(encoding="utf-8"))
                sent_alignments = meta.get("sentence_alignments", [])
                out = doc_dir / f"{name}_sentence_pairs.jsonl"
                write_sentence_pairs(sent_alignments, out, name)
                written += 1
            except Exception as e:
                print(f"  ERROR {name}: {e}")
                errors += 1

        print(f"{d}: wrote {written}, skipped {skipped}" +
              (f", errors {errors}" if errors else ""))


if __name__ == "__main__":
    main()
