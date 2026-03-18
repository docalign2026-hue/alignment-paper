#!/usr/bin/env python3
"""Flat greedy 1:1 sentence baseline alignment.

Skips paragraph-level DTW entirely.  All source and target paragraphs are
sentence-split, embedded, and aligned with a position-monotonic greedy
1:1 matcher.  Aligned pairs are then grouped by (src_para_id, tgt_para_id)
so the output can be fed through the same rebuild / chunk-building path as
the main pipeline.

Usage (from project root):
    python baselines/run_sentence_baseline.py --config configs/hplt_band1.yaml
    python baselines/run_sentence_baseline.py --config configs/hplt_band1.yaml --threshold 0.5
"""

import os
import sys

# Ensure the project root is on sys.path so `src.*` imports resolve
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import argparse
import hashlib
import json
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np
import tqdm
import yaml

from src.align.thresholds import resolve_thresholds
from src.encode.embed_sentences import get_sentence_embeddings, load_model
from src.postprocess.rebuild import build_paragraph_blocks, build_chunks
from src.utils.io import load_jsonl, save_jsonl, _make_json_safe, load_embeddings, save_embeddings
from src.utils.sentence_split import sentence_splitter

# Main pipeline's sentence embedding cache (content-addressed by paragraph text)
_EMBED_CACHE_DIR = Path(".embed_cache")


# ── Sentence inventory ───────────────────────────────────────────────────────

def build_sentence_inventory(paragraphs):
    """Sentence-split every paragraph text, returning:
    - inventory: [(para_id, local_sent_idx, text), ...]
    - texts: flat list of sentence strings
    - para_groups: list of (para_id, [sentence_texts]) for cache lookups
    """
    inventory = []
    texts = []
    para_groups = []
    for para in paragraphs:
        sents = sentence_splitter(para["text"])
        para_groups.append((para["para_id"], sents))
        for local_idx, s in enumerate(sents):
            inventory.append((para["para_id"], local_idx, s))
            texts.append(s)
    return inventory, texts, para_groups


def _pipeline_cache_path(sentences, model="labse"):
    """Reproduce the main pipeline's EmbeddingCache key scheme."""
    key = hashlib.md5("\n".join(sentences).encode()).hexdigest()
    return _EMBED_CACHE_DIR / f"{model}_{key}.npy"


def load_or_compute_sent_embeddings(texts, para_groups, cache_path,
                                    model, model_path):
    """Load sentence embeddings, trying three sources in order:
    1. Per-document .sent.npy cache (fast path)
    2. Main pipeline's .embed_cache/ (reassemble paragraph by paragraph)
    3. Compute from scratch (slow path)
    """
    cache_path = Path(cache_path)

    # 1. Per-document cache
    if cache_path.exists():
        emb = load_embeddings(cache_path)
        if emb.shape[0] == len(texts):
            print(f"  Loaded {cache_path.name} from cache "
                  f"({emb.shape[0]} sentences)", flush=True)
            return emb

    # 2. Try to reassemble from main pipeline's .embed_cache/
    if _EMBED_CACHE_DIR.is_dir():
        parts = []
        all_hit = True
        for _, sents in para_groups:
            cp = _pipeline_cache_path(sents, model)
            if cp.exists():
                para_emb = np.load(cp)
                if para_emb.shape[0] == len(sents):
                    parts.append(para_emb)
                    continue
            all_hit = False
            break

        if all_hit and parts:
            emb = np.concatenate(parts, axis=0)
            if emb.shape[0] == len(texts):
                save_embeddings(cache_path, emb)
                print(f"  Reassembled {cache_path.name} from pipeline cache "
                      f"({emb.shape[0]} sentences)", flush=True)
                return emb

    # 3. Compute from scratch
    print(f"  Computing {cache_path.name} ({len(texts)} sentences)", flush=True)
    emb = get_sentence_embeddings(texts, model=model, model_path=model_path)
    save_embeddings(cache_path, emb)
    return emb


# ── Greedy 1:1 alignment ────────────────────────────────────────────────────

def greedy_align(emb_src, emb_tgt, window=15, threshold=0.3):
    """Position-monotonic greedy 1:1 sentence alignment.

    For each source sentence (left to right), find the highest-similarity
    unmatched target sentence within *window* positions of the
    position-proportional index in the target.

    Returns list of (src_idx, tgt_idx, score) for accepted pairs.
    """
    n_src = len(emb_src)
    n_tgt = len(emb_tgt)
    if n_src == 0 or n_tgt == 0:
        return []

    # Normalise for cosine similarity via dot product
    src_norm = emb_src / (np.linalg.norm(emb_src, axis=1, keepdims=True) + 1e-9)
    tgt_norm = emb_tgt / (np.linalg.norm(emb_tgt, axis=1, keepdims=True) + 1e-9)

    matched_tgt = set()
    pairs = []

    for si in range(n_src):
        # Position-proportional centre in target
        centre = int(round(si * (n_tgt - 1) / max(n_src - 1, 1)))
        lo = max(0, centre - window)
        hi = min(n_tgt, centre + window + 1)

        best_score = -1.0
        best_tj = -1

        for tj in range(lo, hi):
            if tj in matched_tgt:
                continue
            score = float(src_norm[si] @ tgt_norm[tj])
            if score > best_score:
                best_score = score
                best_tj = tj

        if best_tj >= 0 and best_score >= threshold:
            pairs.append((si, best_tj, best_score))
            matched_tgt.add(best_tj)

    return pairs


# ── Reconstruct paragraph structure ─────────────────────────────────────────

def pairs_to_pipeline_structures(pairs, src_inv, tgt_inv):
    """Convert flat (src_idx, tgt_idx, score) pairs into the paragraph-grouped
    structures expected by rebuild.py.

    Returns (all_paragraph_alignments_sorted, sentence_alignment_index,
             sentence_alignments_list).
    """
    # Group pairs by (src_para_id, tgt_para_id)
    groups = defaultdict(list)
    for si, ti, score in pairs:
        src_para_id = src_inv[si][0]
        tgt_para_id = tgt_inv[ti][0]
        groups[(src_para_id, tgt_para_id)].append({
            "src_idx_start": src_inv[si][1],
            "src_idx_end": src_inv[si][1],
            "tgt_idx_start": tgt_inv[ti][1],
            "tgt_idx_end": tgt_inv[ti][1],
            "src_text": src_inv[si][2],
            "tgt_text": tgt_inv[ti][2],
            "score": score,
        })

    # Sort groups by (src_para_id, tgt_para_id)
    sorted_keys = sorted(groups.keys())

    all_para_alignments = []
    sent_align_index = {}
    sent_alignments_list = []

    for src_pid, tgt_pid in sorted_keys:
        src_key = (src_pid,)
        tgt_key = (tgt_pid,)

        sp_list = sorted(groups[(src_pid, tgt_pid)],
                         key=lambda x: (x["src_idx_start"], x["tgt_idx_start"]))

        all_para_alignments.append({"src_idx": src_key, "tgt_idx": tgt_key})
        sent_align_index[(src_key, tgt_key)] = sp_list
        sent_alignments_list.append({
            "paragraph_A": src_key,
            "paragraph_B": tgt_key,
            "sentence_pairs": sp_list,
        })

    return all_para_alignments, sent_align_index, sent_alignments_list


# ── Flat sentence-pair output ────────────────────────────────────────────────

def _save_sentence_pairs(sent_alignments, out_subdir, name, suffix=""):
    """Write one JSONL record per aligned sentence pair."""
    outfile = out_subdir / f"{name}{suffix}_sentence_pairs.jsonl"
    with open(outfile, "w", encoding="utf-8") as f:
        for entry in sent_alignments:
            src_para_idx = list(entry["paragraph_A"])
            tgt_para_idx = list(entry["paragraph_B"])
            for sp in entry["sentence_pairs"]:
                src_span = sp["src_idx_end"] - sp["src_idx_start"] + 1
                tgt_span = sp["tgt_idx_end"] - sp["tgt_idx_start"] + 1
                record = {
                    "doc_id": name,
                    "src_text": sp["src_text"],
                    "tgt_text": sp["tgt_text"],
                    "alignment_type": f"{src_span}:{tgt_span}",
                    "src_para_idx": src_para_idx,
                    "tgt_para_idx": tgt_para_idx,
                    "score": sp["score"],
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ── Process one document pair ────────────────────────────────────────────────

def process_document(subdir, model, model_path, threshold, window,
                     output_dir, input_type, min_chunk_score):
    """Align one document pair and save output."""
    subdir = Path(subdir)
    name = subdir.name

    jsonl_files = sorted(subdir.glob("*.jsonl"))
    if len(jsonl_files) != 2:
        raise ValueError(f"Expected 2 JSONL files in {subdir}, found {len(jsonl_files)}")

    path_a, path_b = jsonl_files  # alphabetical: ca.jsonl, en.jsonl
    lang_a, lang_b = path_a.stem, path_b.stem
    paras_a = load_jsonl(path_a)
    paras_b = load_jsonl(path_b)

    # Build sentence inventories
    inv_a, texts_a, pg_a = build_sentence_inventory(paras_a)
    inv_b, texts_b, pg_b = build_sentence_inventory(paras_b)

    if not texts_a or not texts_b:
        raise ValueError(f"Empty sentences: {len(texts_a)} src, {len(texts_b)} tgt")

    # Embed (with per-document sentence cache alongside input files)
    cache_a = subdir / f"{lang_a}.sent.npy"
    cache_b = subdir / f"{lang_b}.sent.npy"
    emb_a = load_or_compute_sent_embeddings(texts_a, pg_a, cache_a, model, model_path)
    emb_b = load_or_compute_sent_embeddings(texts_b, pg_b, cache_b, model, model_path)

    # Greedy align
    pairs = greedy_align(emb_a, emb_b, window=window, threshold=threshold)

    # Reconstruct paragraph structure
    all_para_aligns, sent_index, sent_alignments = \
        pairs_to_pipeline_structures(pairs, inv_a, inv_b)

    # Build chunks via rebuild.py
    blocks = build_paragraph_blocks(all_para_aligns, sent_index)
    chunks = build_chunks(blocks, input_type=input_type,
                          min_chunk_score=min_chunk_score)

    # Save
    out_subdir = Path(output_dir) / name
    out_subdir.mkdir(parents=True, exist_ok=True)

    save_jsonl(chunks, out_subdir / f"{name}_baseline_chunks.jsonl")

    meta = {
        "lang_A": lang_a,
        "input_A": str(path_a),
        "lang_B": lang_b,
        "input_B": str(path_b),
        "method": "sentence_baseline",
        "threshold": threshold,
        "window": window,
        "sentence_alignments": sent_alignments,
    }
    save_jsonl([_make_json_safe(meta)], out_subdir / f"{name}_baseline_meta.jsonl")

    # Flat sentence pairs
    _save_sentence_pairs(sent_alignments, out_subdir, name, "_baseline")

    return len(chunks), len(pairs)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Flat greedy 1:1 sentence baseline alignment")
    parser.add_argument("--config", required=True, help="YAML config (same as run_pipeline.py)")
    parser.add_argument("--threshold", type=float, default=0.3,
                        help="Minimum cosine similarity for a sentence match (default: 0.3)")
    parser.add_argument("--window", type=int, default=15,
                        help="Search window around position-proportional index (default: 15)")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    input_dir = Path(config["input"])
    output_dir = Path(config["output"])
    model = config.get("model", "labse")
    model_path = config.get("model_path")
    input_type = config.get("input_type", "paragraph")

    data_mode = config.get("data_mode", "parallel")
    thresholds = resolve_thresholds(data_mode, config.get("thresholds", {}))
    min_chunk_score = thresholds.get("min_chunk_score", 0.0)

    # Eagerly load the model once
    print(f"Loading model '{model}'...", flush=True)
    load_model(model, model_path)

    subdirs = sorted([d for d in input_dir.iterdir() if d.is_dir()])
    print(f"Found {len(subdirs)} document pairs in {input_dir}")
    print(f"Threshold: {args.threshold}, Window: ±{args.window}\n")

    results = []
    for subdir in tqdm.tqdm(subdirs, desc="Aligning"):
        try:
            n_chunks, n_pairs = process_document(
                subdir, model, model_path, args.threshold, args.window,
                output_dir, input_type, min_chunk_score)
            results.append((subdir.name, "success", n_chunks, n_pairs))
        except Exception as e:
            print(f"\n  FAILED {subdir.name}: {e}", flush=True)
            traceback.print_exc()
            results.append((subdir.name, "failed", 0, 0))

    # Summary
    ok = [r for r in results if r[1] == "success"]
    fail = [r for r in results if r[1] == "failed"]
    print(f"\nDone: {len(ok)} succeeded, {len(fail)} failed")
    if fail:
        print("Failed documents:")
        for name, _, _, _ in fail:
            print(f"  - {name}")


if __name__ == "__main__":
    main()
