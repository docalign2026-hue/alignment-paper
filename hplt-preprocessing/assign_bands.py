#!/usr/bin/env python3
"""Assign document pairs to parallelism bands based on LaBSE paragraph cosine similarity.

Reads a JSONL file of document pairs (output of extract_sample.py), embeds all
paragraphs with LaBSE, computes a mean-max cosine similarity score for each
pair, and assigns bands:

    Band 1 (parallel):   score > 0.75
    Band 2 (moderate):   0.50 <= score <= 0.75
    Band 3 (comparable): 0.30 <= score < 0.50

Outputs:
    band_scores.jsonl      — All docs with scores and band assignments
    band_distribution.json — Summary statistics per band
    final_300.jsonl        — 100-per-band sample with full doc content

Usage:
    python assign_bands.py \
        --input data/sample/ca-en_sample_3000.jsonl \
        --output_dir data/bands/
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

# Add project root so we can import from src.*
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, _PROJECT_ROOT)

from src.encode.embed_paragraphs import load_model
from src.utils.io import load_jsonl, save_jsonl


# ---------------------------------------------------------------------------
# Paragraph reconstruction
# ---------------------------------------------------------------------------

def reconstruct_paragraphs(paragraphs):
    """Join sentences within each paragraph dict into a single text string.

    Args:
        paragraphs: list of {"para_id": str, "sentences": [str, ...]}

    Returns:
        list of non-empty paragraph text strings
    """
    texts = [" ".join(p["sentences"]) for p in paragraphs]
    return [t for t in texts if t.strip()]


# ---------------------------------------------------------------------------
# Similarity scoring
# ---------------------------------------------------------------------------

def compute_mean_max_sim(emb_src, emb_tgt):
    """Mean-max cosine similarity between two sets of L2-normalised embeddings.

    For each source paragraph, find its max cosine similarity to any target
    paragraph, then average these maxima.

    Args:
        emb_src: numpy array (n_src, dim), L2-normalised
        emb_tgt: numpy array (n_tgt, dim), L2-normalised

    Returns:
        float in [0, 1]
    """
    sim_matrix = emb_src @ emb_tgt.T          # (n_src, n_tgt)
    max_sims = sim_matrix.max(axis=1)          # (n_src,)
    return float(max_sims.mean())


def assign_band(score):
    """Map a mean-max similarity score to a parallelism band.

    Returns:
        int (1, 2, 3) or None if below threshold
    """
    if score > 0.75:
        return 1
    elif score >= 0.50:
        return 2
    elif score >= 0.30:
        return 3
    else:
        return None


BAND_LABELS = {1: "parallel", 2: "moderate", 3: "comparable", None: "below_threshold"}


# ---------------------------------------------------------------------------
# Main processing loop
# ---------------------------------------------------------------------------

def process_documents(input_path, model_path=None, batch_size=256):
    """Load docs, embed paragraphs, compute scores, assign bands.

    Returns:
        (results, docs)
        - results: list of score dicts (one per document)
        - docs: list of original JSONL records (mutated with band/score fields)
    """
    # 1. Load documents
    print(f"Loading documents from {input_path} ...")
    docs = load_jsonl(input_path)
    print(f"Loaded {len(docs)} documents")

    # 2. Collect all paragraph texts, tracking per-doc offsets
    print("Reconstructing paragraph texts ...")
    all_src_texts, all_tgt_texts = [], []
    src_offsets, tgt_offsets = [], []
    n_src_paras_list, n_tgt_paras_list = [], []

    for doc in docs:
        src_texts = reconstruct_paragraphs(doc["src_paragraphs"])
        tgt_texts = reconstruct_paragraphs(doc["tgt_paragraphs"])

        src_offsets.append((len(all_src_texts), len(all_src_texts) + len(src_texts)))
        tgt_offsets.append((len(all_tgt_texts), len(all_tgt_texts) + len(tgt_texts)))

        all_src_texts.extend(src_texts)
        all_tgt_texts.extend(tgt_texts)

        n_src_paras_list.append(len(src_texts))
        n_tgt_paras_list.append(len(tgt_texts))

    print(f"Total paragraphs: {len(all_src_texts)} src + {len(all_tgt_texts)} tgt")

    # 3. Batch-encode all paragraphs
    print("Loading LaBSE model ...")
    model = load_model("labse", model_path)

    print(f"Encoding {len(all_src_texts)} source paragraphs ...")
    all_src_emb = model.encode(
        all_src_texts, batch_size=batch_size,
        show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True,
    )

    print(f"Encoding {len(all_tgt_texts)} target paragraphs ...")
    all_tgt_emb = model.encode(
        all_tgt_texts, batch_size=batch_size,
        show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True,
    )

    # 4. Compute per-document scores
    print("Computing mean-max similarity scores ...")
    results = []

    for i, doc in enumerate(docs):
        src_s, src_e = src_offsets[i]
        tgt_s, tgt_e = tgt_offsets[i]

        n_src = n_src_paras_list[i]
        n_tgt = n_tgt_paras_list[i]

        if n_src == 0 or n_tgt == 0:
            score = 0.0
        else:
            score = compute_mean_max_sim(all_src_emb[src_s:src_e],
                                         all_tgt_emb[tgt_s:tgt_e])

        band = assign_band(score)

        results.append({
            "src_doc_id": doc["src_doc_id"],
            "tgt_doc_id": doc["tgt_doc_id"],
            "mean_max_sim": round(score, 6),
            "band": band,
            "n_src_paras": n_src,
            "n_tgt_paras": n_tgt,
        })

        # Enrich original doc for final_300 output
        doc["mean_max_sim"] = round(score, 6)
        doc["band"] = band

        if (i + 1) % 100 == 0:
            print(f"  Scored {i + 1}/{len(docs)} documents", flush=True)

    # Free large embedding arrays
    del all_src_emb, all_tgt_emb

    print(f"Scored all {len(docs)} documents")
    return results, docs


# ---------------------------------------------------------------------------
# Band statistics
# ---------------------------------------------------------------------------

def compute_band_stats(results):
    """Compute summary statistics per band.

    Returns:
        dict suitable for JSON serialisation
    """
    all_scores = np.array([r["mean_max_sim"] for r in results])

    stats = {
        "total_documents": len(results),
        "overall": {
            "mean":   round(float(all_scores.mean()), 6),
            "median": round(float(np.median(all_scores)), 6),
            "std":    round(float(all_scores.std()), 6),
            "min":    round(float(all_scores.min()), 6),
            "max":    round(float(all_scores.max()), 6),
        },
        "bands": {},
    }

    for band_num in [1, 2, 3, None]:
        label = BAND_LABELS[band_num]
        band_scores = np.array([r["mean_max_sim"] for r in results
                                if r["band"] == band_num])

        key = f"band_{band_num}" if band_num is not None else "below_threshold"
        entry = {
            "label":      label,
            "count":      len(band_scores),
            "percentage": round(100 * len(band_scores) / len(results), 2),
        }
        if len(band_scores) > 0:
            entry.update({
                "mean":   round(float(band_scores.mean()), 6),
                "median": round(float(np.median(band_scores)), 6),
                "std":    round(float(band_scores.std()), 6),
                "p5":     round(float(np.percentile(band_scores, 5)), 6),
                "p25":    round(float(np.percentile(band_scores, 25)), 6),
                "p75":    round(float(np.percentile(band_scores, 75)), 6),
                "p95":    round(float(np.percentile(band_scores, 95)), 6),
            })
        stats["bands"][key] = entry

    return stats


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def sample_per_band(docs, n_per_band=100, seed=42):
    """Random sample of n_per_band documents from each band (1, 2, 3).

    Returns:
        list of sampled document dicts (with full content)
    """
    rng = random.Random(seed)
    sampled = []

    for band_num in [1, 2, 3]:
        band_docs = [d for d in docs if d["band"] == band_num]

        if len(band_docs) < n_per_band:
            print(f"  WARNING: Band {band_num} ({BAND_LABELS[band_num]}) has only "
                  f"{len(band_docs)} documents (requested {n_per_band})")
            sampled.extend(band_docs)
        else:
            sampled.extend(rng.sample(band_docs, n_per_band))

    return sampled


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Assign document pairs to parallelism bands via LaBSE cosine similarity",
    )
    p.add_argument("--input", required=True,
                   help="Path to input JSONL (e.g. data/sample/ca-en_sample_3000.jsonl)")
    p.add_argument("--output_dir", required=True,
                   help="Directory for output files")
    p.add_argument("--model_path", default=None,
                   help="Local path to LaBSE model (downloads from HF if omitted)")
    p.add_argument("--batch_size", type=int, default=256,
                   help="Batch size for LaBSE encoding (default: 256)")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed for sampling (default: 42)")
    return p.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Score all documents ---
    results, docs = process_documents(args.input, args.model_path, args.batch_size)

    # --- band_scores.jsonl ---
    scores_path = output_dir / "band_scores.jsonl"
    save_jsonl(results, scores_path)
    print(f"Wrote {scores_path}")

    # --- band_distribution.json ---
    dist_path = output_dir / "band_distribution.json"
    stats = compute_band_stats(results)
    with open(dist_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"Wrote {dist_path}")

    # --- Sample 100 per band ---
    print("Sampling 100 documents per band ...")
    sampled = sample_per_band(docs, n_per_band=100, seed=args.seed)

    # --- final_300.jsonl ---
    final_path = output_dir / "final_300.jsonl"
    save_jsonl(sampled, final_path)
    print(f"Wrote {final_path} ({len(sampled)} documents)")

    # --- Summary ---
    print(f"\n{'=' * 60}")
    print("  BAND ASSIGNMENT COMPLETE")
    print(f"{'=' * 60}")
    for band_num in [1, 2, 3]:
        count = sum(1 for r in results if r["band"] == band_num)
        label = BAND_LABELS[band_num]
        print(f"  Band {band_num} ({label:>15s}): {count:>5d} documents")
    below = sum(1 for r in results if r["band"] is None)
    print(f"  Below threshold:        {below:>5d} documents")
    print(f"  Total:                  {len(results):>5d} documents")
    print(f"  Sampled:                {len(sampled):>5d} documents")
    print(f"  Output directory:       {output_dir}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
