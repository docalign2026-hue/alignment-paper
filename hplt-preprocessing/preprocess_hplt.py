#!/usr/bin/env python3
"""Convert HPLT DocHPLT parquet files to MT-aligner-pipeline JSONL input format.

Reads local parquet files from a language-pair directory and writes one
subdirectory per document pair, each containing two JSONL files (one per
language) in the format expected by the MT-aligner-pipeline.

Usage:
    python preprocess_hplt.py \
        --input-dir /path/to/dochplt_px_20251016/en-fi \
        --output-dir /path/to/MT-aligner-pipeline/data/raw/hplt_en_fi \
        --limit 100
"""

import argparse
import json
import sys
from glob import glob
from pathlib import Path

import pyarrow.parquet as pq
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(
        description="Preprocess HPLT DocHPLT parquet files into MT-aligner-pipeline JSONL format"
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        required=True,
        help="Path to language-pair directory containing parquet files "
             "(e.g. .../dochplt_px_20251016/en-fi/)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Root output directory. One subdirectory per document pair will be created.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of document pairs to process. Default: all.",
    )
    return parser.parse_args()


def sanitize_dirname(name: str) -> str:
    """Make a string safe for use as a directory name."""
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
    return safe[:80]


def write_jsonl(entries: list, path: Path):
    """Write a list of dicts as JSONL."""
    with open(path, "w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def group_sentences_into_paragraphs(sentences: list, ids: list) -> list:
    """Group sentences into paragraphs using the ID prefix.

    HPLT sentence IDs follow the pattern '{para_num}.{sent_num}' (e.g. '3.1',
    '3.2').  Sentences sharing the same prefix before the first '.' belong to
    the same paragraph.  When IDs don't contain a '.', each sentence is treated
    as its own paragraph.
    """
    paragraphs = []
    current_para_prefix = None
    current_sents = []

    for sent_id, sent_text in zip(ids, sentences):
        prefix = str(sent_id).split(".")[0] if "." in str(sent_id) else None

        if prefix is not None and prefix == current_para_prefix:
            current_sents.append(sent_text)
        else:
            if current_sents:
                paragraphs.append(" ".join(current_sents))
            current_sents = [sent_text]
            current_para_prefix = prefix

    if current_sents:
        paragraphs.append(" ".join(current_sents))

    return paragraphs


def process_row(row: dict, src_lang: str, tgt_lang: str, output_dir: Path, index: int) -> bool:
    """Convert one HPLT record into a subdirectory with two JSONL files.

    Returns True if written successfully, False if skipped.
    """
    src_doc = row["src_doc"]
    tgt_doc = row["tgt_doc"]

    src_sentences = src_doc["sentences"]
    tgt_sentences = tgt_doc["sentences"]

    if not src_sentences or not tgt_sentences:
        return False

    src_ids = src_doc.get("ids", [])
    tgt_ids = tgt_doc.get("ids", [])

    # Group sentences into paragraphs using the ID structure (e.g. '3.1', '3.2' -> paragraph 3)
    src_paragraphs = group_sentences_into_paragraphs(src_sentences, src_ids)
    tgt_paragraphs = group_sentences_into_paragraphs(tgt_sentences, tgt_ids)

    src_doc_id = row.get("src_doc_id", f"hplt_{index}.{src_lang}")
    tgt_doc_id = row.get("tgt_doc_id", f"hplt_{index}.{tgt_lang}")

    safe_id = sanitize_dirname(str(src_doc_id))
    subdir = output_dir / f"{index:06d}_{safe_id}"
    subdir.mkdir(parents=True, exist_ok=True)

    src_entries = [
        {"doc_id": src_doc_id, "para_id": i, "lang": src_lang, "text": para}
        for i, para in enumerate(src_paragraphs)
    ]
    tgt_entries = [
        {"doc_id": tgt_doc_id, "para_id": i, "lang": tgt_lang, "text": para}
        for i, para in enumerate(tgt_paragraphs)
    ]

    write_jsonl(src_entries, subdir / f"{src_lang}.jsonl")
    write_jsonl(tgt_entries, subdir / f"{tgt_lang}.jsonl")

    return True


def infer_languages(input_dir: Path, parquet_files: list) -> tuple:
    """Infer src and tgt language codes.

    First tries the directory name (e.g. 'en-fi'), then falls back to reading
    the lang_pair column from the first parquet file.
    """
    dir_name = input_dir.name
    parts = dir_name.split("-")
    if len(parts) == 2 and all(len(p) >= 2 for p in parts):
        return parts[0], parts[1]

    # Fallback: read from parquet metadata
    pf = pq.ParquetFile(parquet_files[0])
    batch = next(pf.iter_batches(batch_size=1, columns=["lang_pair"]))
    lang_pair = batch.column("lang_pair")[0].as_py()
    parts = lang_pair.split("-")
    if len(parts) == 2:
        return parts[0], parts[1]

    print(f"Error: could not infer languages from directory name '{dir_name}' "
          f"or lang_pair column '{lang_pair}'")
    sys.exit(1)


def main():
    args = parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Discover parquet files
    parquet_files = sorted(input_dir.glob("*.parquet"))
    if not parquet_files:
        # Check for subdirectories (e.g. train/ or partial-train/)
        parquet_files = sorted(input_dir.glob("**/*.parquet"))
    if not parquet_files:
        print(f"Error: no parquet files found in {input_dir}")
        sys.exit(1)

    print(f"Found {len(parquet_files)} parquet file(s) in {input_dir}")

    # Infer language codes
    src_lang, tgt_lang = infer_languages(input_dir, parquet_files)
    print(f"Languages: src={src_lang}, tgt={tgt_lang}")

    # Process all parquet files
    written = 0
    skipped = 0
    global_index = 0

    for pq_path in parquet_files:
        pf = pq.ParquetFile(pq_path)

        for batch in tqdm(
            pf.iter_batches(batch_size=256),
            desc=f"Processing {pq_path.name}",
            unit="batch",
        ):
            table = batch.to_pydict()
            n_rows = len(table["src_doc_id"])

            for i in range(n_rows):
                if args.limit is not None and written >= args.limit:
                    break

                row = {col: table[col][i] for col in table}
                success = process_row(row, src_lang, tgt_lang, output_dir, global_index)

                if success:
                    written += 1
                else:
                    skipped += 1

                global_index += 1

            if args.limit is not None and written >= args.limit:
                break

        if args.limit is not None and written >= args.limit:
            break

    print(f"\nDone. Wrote {written} document pairs to {output_dir}")
    if skipped:
        print(f"Skipped {skipped} empty documents.")


if __name__ == "__main__":
    main()
