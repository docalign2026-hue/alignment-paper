#!/usr/bin/env python3
"""Vecalign-based sentence alignment wrapper.

Converts each document pair to Vecalign's expected format (one sentence per
line), calls Vecalign via subprocess, parses its output, computes LaBSE
cosine similarity scores for each aligned pair, and feeds the result through
the same rebuild / chunk-building path as the main pipeline.

Vecalign must be installed separately.  This script expects the ``vecalign``
directory (containing ``vecalign.py`` and ``overlap.py``) to be available
either on PATH or specified via --vecalign_dir.

Usage (from project root):
    python baselines/run_vecalign.py --config configs/hplt_band1.yaml --vecalign_dir /path/to/vecalign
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
import shutil
import subprocess
import tempfile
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


# ── Embedding cache ──────────────────────────────────────────────────────────

_EMBED_CACHE_DIR = Path(".embed_cache")


def _pipeline_cache_path(sentences, model="labse"):
    """Replicate the content-addressed key used by the main pipeline's EmbeddingCache."""
    key = hashlib.md5("\n".join(sentences).encode()).hexdigest()
    return _EMBED_CACHE_DIR / f"{model}_{key}.npy"


def load_or_compute_sent_embeddings(texts, para_groups, cache_path, model, model_path):
    """Load sentence embeddings with 3-tier cache fallback.

    1. Per-document flat cache  (``{lang}.sent.npy``)
    2. Reassemble from main pipeline's ``.embed_cache/`` (per-paragraph MD5 keys)
    3. Compute from scratch and save the flat cache
    """
    cache_path = Path(cache_path)

    # 1. Per-document cache
    if cache_path.exists():
        emb = load_embeddings(cache_path)
        if emb.shape[0] == len(texts):
            print(f"  Loaded {cache_path.name} from cache ({emb.shape[0]} sentences)", flush=True)
            return emb

    # 2. Reassemble from .embed_cache/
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
                print(f"  Reassembled {cache_path.name} from pipeline cache ({emb.shape[0]} sentences)", flush=True)
                return emb

    # 3. Compute from scratch
    print(f"  Computing {cache_path.name} ({len(texts)} sentences)", flush=True)
    emb = get_sentence_embeddings(texts, model=model, model_path=model_path)
    save_embeddings(cache_path, emb)
    return emb


# ── Vecalign I/O ─────────────────────────────────────────────────────────────

def write_vecalign_input(inventory, tmpdir, prefix):
    """Write one-sentence-per-line file for Vecalign.

    Returns path to the written file.
    """
    path = os.path.join(tmpdir, f"{prefix}.txt")
    with open(path, "w", encoding="utf-8") as f:
        for _, _, text in inventory:
            f.write(text + "\n")
    return path


def _preprocess_line(line):
    """Replicate Vecalign's preprocess_line."""
    line = line.strip()
    if len(line) == 0:
        line = "BLANK_LINE"
    return line


def _layer(lines, num_overlaps, comb=" "):
    """Replicate Vecalign's layer(): front-padded overlapping sentences."""
    out = ["PAD"] * min(num_overlaps - 1, len(lines))
    for ii in range(len(lines) - num_overlaps + 1):
        out.append(comb.join(lines[ii:ii + num_overlaps]))
    return out


def write_vecalign_overlaps(texts, tmpdir, prefix, model, model_path,
                            num_overlaps=4):
    """Write overlap text + embedding files required by Vecalign.

    Replicates the exact logic of Vecalign's ``overlap.py``:
    preprocess lines, generate front-padded overlaps for sizes 1..num_overlaps,
    **deduplicate** via set, **sort alphabetically**, then embed and save in
    raw float32 binary format.

    Returns (overlap_text_path, overlap_emb_path).
    """
    text_path = os.path.join(tmpdir, f"{prefix}.overlap")
    emb_path = os.path.join(tmpdir, f"{prefix}.overlap.emb")

    # Replicate yield_overlaps from dp_utils
    preprocessed = [_preprocess_line(t) for t in texts]
    all_overlaps = set()
    for overlap_size in range(1, num_overlaps + 1):
        for out_line in _layer(preprocessed, overlap_size):
            all_overlaps.add(out_line[:10000])

    sorted_overlaps = sorted(all_overlaps)

    with open(text_path, "w", encoding="utf-8") as f:
        for line in sorted_overlaps:
            f.write(line + "\n")

    # Embed deduplicated+sorted overlap lines and save as raw float32 binary
    overlap_embs = get_sentence_embeddings(sorted_overlaps, model=model,
                                           model_path=model_path)
    overlap_embs.astype(np.float32).tofile(emb_path)

    return text_path, emb_path


def run_vecalign_subprocess(src_file, tgt_file,
                            src_overlap, src_overlap_emb,
                            tgt_overlap, tgt_overlap_emb,
                            vecalign_dir, num_overlaps=4):
    """Call Vecalign and return its stdout as a string."""
    vecalign_script = os.path.join(vecalign_dir, "vecalign.py")
    if not os.path.isfile(vecalign_script):
        raise FileNotFoundError(
            f"vecalign.py not found at {vecalign_script}\n"
            f"Please install Vecalign: git clone https://github.com/thompsonb/vecalign.git\n"
            f"Then pass --vecalign_dir /path/to/vecalign"
        )

    cmd = [
        sys.executable, vecalign_script,
        "--alignment_max_size", str(num_overlaps),
        "--src", src_file,
        "--tgt", tgt_file,
        "--src_embed", src_overlap, src_overlap_emb,
        "--tgt_embed", tgt_overlap, tgt_overlap_emb,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        raise RuntimeError(
            f"Vecalign failed (exit {result.returncode}):\n{result.stderr}")
    return result.stdout


def parse_vecalign_output(output_text):
    """Parse Vecalign's output.

    Each line: ``[src_indices]:[tgt_indices]:score``
    e.g. ``[0]:[0]:0.123456`` or ``[0, 1]:[2]:0.345678`` or ``[]:[]:0.000000``

    Returns list of (src_indices_list, tgt_indices_list, score).
    """
    alignments = []
    for line in output_text.strip().splitlines():
        parts = line.split(":")
        if len(parts) < 2:
            continue
        src_part = parts[0].strip().strip("[]")
        tgt_part = parts[1].strip().strip("[]")
        score = float(parts[2].strip()) if len(parts) >= 3 else 0.0

        src_indices = [int(x.strip()) for x in src_part.split(",") if x.strip()] if src_part else []
        tgt_indices = [int(x.strip()) for x in tgt_part.split(",") if x.strip()] if tgt_part else []

        # Skip deletions/insertions (one side empty)
        if src_indices and tgt_indices:
            alignments.append((src_indices, tgt_indices, score))

    return alignments


# ── Build sentence inventories ───────────────────────────────────────────────

def build_sentence_inventory(paragraphs):
    """Sentence-split every paragraph, returning (inventory, flat_texts, para_groups).

    inventory:   [(para_id, local_sent_idx, text), ...]
    para_groups: [(para_id, [sentence_texts]), ...]  — for cache lookups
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


# ── Compute cosine similarity scores ─────────────────────────────────────────

def compute_pair_scores(alignments, emb_src, emb_tgt):
    """Replace Vecalign's internal scores with LaBSE cosine similarity."""
    src_norm = emb_src / (np.linalg.norm(emb_src, axis=1, keepdims=True) + 1e-9)
    tgt_norm = emb_tgt / (np.linalg.norm(emb_tgt, axis=1, keepdims=True) + 1e-9)

    scored = []
    for src_indices, tgt_indices, _ in alignments:
        # Mean embedding for multi-sentence spans
        src_emb = np.mean(src_norm[src_indices], axis=0)
        tgt_emb = np.mean(tgt_norm[tgt_indices], axis=0)
        score = float(src_emb @ tgt_emb)
        scored.append((src_indices, tgt_indices, score))
    return scored


# ── Reconstruct paragraph structure ──────────────────────────────────────────

def alignments_to_pipeline_structures(alignments, src_inv, tgt_inv, texts_src, texts_tgt):
    """Convert Vecalign alignments into rebuild.py-compatible structures.

    Each alignment can be 1:1, 1:N, or N:1 at the sentence level.
    Group by (src_para_id, tgt_para_id) using the first source and first
    target sentence's para_id.
    """
    groups = defaultdict(list)

    for src_indices, tgt_indices, score in alignments:
        # Use first sentence's para_id as the group key
        src_para_id = src_inv[src_indices[0]][0]
        tgt_para_id = tgt_inv[tgt_indices[0]][0]

        src_text = " ".join(texts_src[i] for i in src_indices)
        tgt_text = " ".join(texts_tgt[i] for i in tgt_indices)

        # Local sentence indices within the paragraph
        src_local_start = src_inv[src_indices[0]][1]
        src_local_end = src_inv[src_indices[-1]][1]
        tgt_local_start = tgt_inv[tgt_indices[0]][1]
        tgt_local_end = tgt_inv[tgt_indices[-1]][1]

        groups[(src_para_id, tgt_para_id)].append({
            "src_idx_start": src_local_start,
            "src_idx_end": src_local_end,
            "tgt_idx_start": tgt_local_start,
            "tgt_idx_end": tgt_local_end,
            "src_text": src_text,
            "tgt_text": tgt_text,
            "score": score,
        })

    sorted_keys = sorted(groups.keys())
    all_para_aligns = []
    sent_index = {}
    sent_alignments_list = []

    for src_pid, tgt_pid in sorted_keys:
        src_key = (src_pid,)
        tgt_key = (tgt_pid,)
        sp_list = sorted(groups[(src_pid, tgt_pid)],
                         key=lambda x: (x["src_idx_start"], x["tgt_idx_start"]))
        all_para_aligns.append({"src_idx": src_key, "tgt_idx": tgt_key})
        sent_index[(src_key, tgt_key)] = sp_list
        sent_alignments_list.append({
            "paragraph_A": src_key,
            "paragraph_B": tgt_key,
            "sentence_pairs": sp_list,
        })

    return all_para_aligns, sent_index, sent_alignments_list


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

def process_document(subdir, model, model_path, vecalign_dir,
                     output_dir, input_type, min_chunk_score,
                     num_overlaps=4):
    subdir = Path(subdir)
    name = subdir.name

    jsonl_files = sorted(subdir.glob("*.jsonl"))
    if len(jsonl_files) != 2:
        raise ValueError(f"Expected 2 JSONL files in {subdir}, found {len(jsonl_files)}")

    path_a, path_b = jsonl_files
    lang_a, lang_b = path_a.stem, path_b.stem
    paras_a = load_jsonl(path_a)
    paras_b = load_jsonl(path_b)

    inv_a, texts_a, pg_a = build_sentence_inventory(paras_a)
    inv_b, texts_b, pg_b = build_sentence_inventory(paras_b)

    if not texts_a or not texts_b:
        raise ValueError(f"Empty sentences: {len(texts_a)} src, {len(texts_b)} tgt")

    # Embed with LaBSE (with per-document sentence cache alongside input files)
    cache_a = subdir / f"{lang_a}.sent.npy"
    cache_b = subdir / f"{lang_b}.sent.npy"
    emb_a = load_or_compute_sent_embeddings(texts_a, pg_a, cache_a, model, model_path)
    emb_b = load_or_compute_sent_embeddings(texts_b, pg_b, cache_b, model, model_path)

    # Run Vecalign in a temp directory
    with tempfile.TemporaryDirectory() as tmpdir:
        src_file = write_vecalign_input(inv_a, tmpdir, "src")
        tgt_file = write_vecalign_input(inv_b, tmpdir, "tgt")

        src_overlap, src_overlap_emb = write_vecalign_overlaps(
            texts_a, tmpdir, "src", model, model_path,
            num_overlaps=num_overlaps)
        tgt_overlap, tgt_overlap_emb = write_vecalign_overlaps(
            texts_b, tmpdir, "tgt", model, model_path,
            num_overlaps=num_overlaps)

        output_text = run_vecalign_subprocess(
            src_file, tgt_file,
            src_overlap, src_overlap_emb,
            tgt_overlap, tgt_overlap_emb,
            vecalign_dir, num_overlaps=num_overlaps)

    raw_alignments = parse_vecalign_output(output_text)

    # Re-score with LaBSE cosine similarity
    scored_alignments = compute_pair_scores(raw_alignments, emb_a, emb_b)

    # Reconstruct paragraph structure
    all_para_aligns, sent_index, sent_alignments = \
        alignments_to_pipeline_structures(scored_alignments, inv_a, inv_b,
                                          texts_a, texts_b)

    # Build chunks
    blocks = build_paragraph_blocks(all_para_aligns, sent_index)
    chunks = build_chunks(blocks, input_type=input_type,
                          min_chunk_score=min_chunk_score)

    # Save
    out_subdir = Path(output_dir) / name
    out_subdir.mkdir(parents=True, exist_ok=True)

    save_jsonl(chunks, out_subdir / f"{name}_vecalign_chunks.jsonl")

    meta = {
        "lang_A": lang_a,
        "input_A": str(path_a),
        "lang_B": lang_b,
        "input_B": str(path_b),
        "method": "vecalign",
        "sentence_alignments": sent_alignments,
    }
    save_jsonl([_make_json_safe(meta)], out_subdir / f"{name}_vecalign_meta.jsonl")

    _save_sentence_pairs(sent_alignments, out_subdir, name, "_vecalign")

    return len(chunks), len(scored_alignments)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Vecalign sentence alignment wrapper")
    parser.add_argument("--config", required=True,
                        help="YAML config (same as run_pipeline.py)")
    parser.add_argument("--vecalign_dir", required=True,
                        help="Path to Vecalign directory (containing vecalign.py)")
    parser.add_argument("--num_overlaps", type=int, default=4,
                        help="Max alignment size / overlap size (default: 4)")
    args = parser.parse_args()

    # Check vecalign exists early
    vecalign_script = os.path.join(args.vecalign_dir, "vecalign.py")
    if not os.path.isfile(vecalign_script):
        print(
            f"ERROR: vecalign.py not found at {vecalign_script}\n\n"
            f"Vecalign must be installed separately:\n"
            f"  git clone https://github.com/thompsonb/vecalign.git\n"
            f"Then pass: --vecalign_dir /path/to/vecalign\n",
            file=sys.stderr)
        sys.exit(1)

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

    # Eagerly load the embedding model once
    print(f"Loading model '{model}'...", flush=True)
    load_model(model, model_path)

    subdirs = sorted([d for d in input_dir.iterdir() if d.is_dir()])
    print(f"Found {len(subdirs)} document pairs in {input_dir}")
    print(f"Vecalign dir: {args.vecalign_dir}\n")

    results = []
    for subdir in tqdm.tqdm(subdirs, desc="Aligning"):
        try:
            n_chunks, n_pairs = process_document(
                subdir, model, model_path, args.vecalign_dir,
                output_dir, input_type, min_chunk_score,
                num_overlaps=args.num_overlaps)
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
