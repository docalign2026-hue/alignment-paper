"""
Extract band data from final_300.jsonl:
1. Sample 5 random documents per band for human-readable inspection
2. Split all documents by band into pipeline input format (data/raw/)
"""
import json
import os
import random
import hashlib
import textwrap
from collections import defaultdict

BANDS_FILE = "data/bands/final_300.jsonl"
INSPECTION_DIR = "data/bands/inspection"
PIPELINE_RAW_BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw")

BAND_LABELS = {1: "parallel", 2: "moderate", 3: "comparable"}
SEED = 42


def load_by_band(path):
    bands = defaultdict(list)
    with open(path) as f:
        for line in f:
            doc = json.loads(line)
            bands[doc["band"]].append(doc)
    return bands


def make_doc_hash(doc):
    """Create a short hash from both doc IDs for directory naming."""
    combined = f"{doc['src_doc_id']}|{doc['tgt_doc_id']}"
    return hashlib.sha1(combined.encode()).hexdigest()[:16]


def paragraphs_to_text(paragraphs):
    """Join sentences within each paragraph, return list of paragraph strings."""
    result = []
    for p in paragraphs:
        text = " ".join(p["sentences"])
        result.append(text)
    return result


# ── Task 1: Human-readable inspection samples ──

def write_inspection_file(docs, band_num, band_label, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"band_{band_num}_{band_label}.txt")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"{'='*80}\n")
        f.write(f"  BAND {band_num} — {band_label.upper()}\n")
        f.write(f"  Similarity range: {_band_range(band_num)}\n")
        f.write(f"  5 randomly sampled documents for inspection\n")
        f.write(f"{'='*80}\n\n")

        for i, doc in enumerate(docs, 1):
            f.write(f"{'─'*80}\n")
            f.write(f"  Document {i}/5\n")
            f.write(f"  Mean-max similarity: {doc['mean_max_sim']:.4f}\n")
            f.write(f"  Source ID: {doc['src_doc_id']}\n")
            f.write(f"  Target ID: {doc['tgt_doc_id']}\n")
            f.write(f"  Source paragraphs: {doc['num_src_paragraphs']}  |  "
                    f"Target paragraphs: {doc['num_tgt_paragraphs']}\n")
            f.write(f"{'─'*80}\n\n")

            src_paras = paragraphs_to_text(doc["src_paragraphs"])
            tgt_paras = paragraphs_to_text(doc["tgt_paragraphs"])

            # Show first 10 paragraphs of each side
            max_show = 10

            f.write("  ┌─ SOURCE (Catalan) " + "─"*58 + "┐\n")
            for j, para in enumerate(src_paras[:max_show]):
                wrapped = textwrap.fill(para, width=76, initial_indent="  │ ",
                                        subsequent_indent="  │ ")
                f.write(f"{wrapped}\n")
                if j < min(len(src_paras), max_show) - 1:
                    f.write("  │\n")
            if len(src_paras) > max_show:
                f.write(f"  │ ... ({len(src_paras) - max_show} more paragraphs)\n")
            f.write("  └" + "─"*78 + "┘\n\n")

            f.write("  ┌─ TARGET (English) " + "─"*58 + "┐\n")
            for j, para in enumerate(tgt_paras[:max_show]):
                wrapped = textwrap.fill(para, width=76, initial_indent="  │ ",
                                        subsequent_indent="  │ ")
                f.write(f"{wrapped}\n")
                if j < min(len(tgt_paras), max_show) - 1:
                    f.write("  │\n")
            if len(tgt_paras) > max_show:
                f.write(f"  │ ... ({len(tgt_paras) - max_show} more paragraphs)\n")
            f.write("  └" + "─"*78 + "┘\n\n\n")

    print(f"  Wrote {out_path}")
    return out_path


def _band_range(band_num):
    return {1: "> 0.75", 2: "0.50 – 0.75", 3: "0.30 – 0.50"}[band_num]


# ── Task 2: Pipeline input format ──

def write_pipeline_input(docs, band_num, band_label, base_dir):
    """Write documents in pipeline input format: one subdirectory per doc pair."""
    band_dir = os.path.join(base_dir, f"hplt_band{band_num}_{band_label}")
    os.makedirs(band_dir, exist_ok=True)

    for idx, doc in enumerate(docs):
        doc_hash = make_doc_hash(doc)
        subdir_name = f"{idx:06d}_{doc_hash}"
        doc_dir = os.path.join(band_dir, subdir_name)
        os.makedirs(doc_dir, exist_ok=True)

        src_paras = paragraphs_to_text(doc["src_paragraphs"])
        tgt_paras = paragraphs_to_text(doc["tgt_paragraphs"])

        doc_id_base = doc_hash

        # Write ca.jsonl
        ca_path = os.path.join(doc_dir, "ca.jsonl")
        with open(ca_path, "w", encoding="utf-8") as f:
            for para_id, text in enumerate(src_paras):
                record = {
                    "doc_id": f"{doc_id_base}.ca",
                    "para_id": para_id,
                    "lang": "ca",
                    "text": text,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        # Write en.jsonl
        en_path = os.path.join(doc_dir, "en.jsonl")
        with open(en_path, "w", encoding="utf-8") as f:
            for para_id, text in enumerate(tgt_paras):
                record = {
                    "doc_id": f"{doc_id_base}.en",
                    "para_id": para_id,
                    "lang": "en",
                    "text": text,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"  Wrote {len(docs)} document pairs to {band_dir}/")
    return band_dir


# ── Main ──

def main():
    random.seed(SEED)
    bands = load_by_band(BANDS_FILE)

    print(f"Loaded {sum(len(v) for v in bands.values())} documents across {len(bands)} bands\n")

    for band_num in sorted(bands.keys()):
        label = BAND_LABELS[band_num]
        docs = bands[band_num]
        print(f"Band {band_num} ({label}): {len(docs)} documents")

        # Task 1: sample 5 for inspection
        sample = random.sample(docs, min(5, len(docs)))
        write_inspection_file(sample, band_num, label, INSPECTION_DIR)

        # Task 2: write all docs to pipeline input
        write_pipeline_input(docs, band_num, label, PIPELINE_RAW_BASE)

    print(f"\nDone! Inspection files in: {INSPECTION_DIR}/")
    print(f"Pipeline inputs in: {PIPELINE_RAW_BASE}/hplt_band*")


if __name__ == "__main__":
    main()
