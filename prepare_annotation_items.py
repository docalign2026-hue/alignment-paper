#!/usr/bin/env python3
"""Prepare annotation items for human evaluation.

Samples items from 4 alignment systems × 3 bands (12 cells).
Per-cell pool = min(docs_with_valid_pairs, 100).
IAA per cell  = max(5, round(0.10 × pool_size)).
Main per cell = pool_size − IAA_per_cell.

Output (annotation/ directory):
  iaa_items.json           — IAA items (for annotator B)
  annotator_A_items.json   — ~37.5 % of MAIN + all IAA, shuffled
  annotator_C_items.json   — ~62.5 % of MAIN + all IAA, shuffled
  item_metadata.csv        — one row per unique item

Usage (from project root):
    python prepare_annotation_items.py
"""

import csv
import json
import random
from pathlib import Path

# ── Configuration ─────────────────────────────────────────────────────────────

SEED = 42
VALID_TYPES = {"1:1", "1:2", "2:1"}
DATA_ROOT = Path("data/paper")
OUT_DIR = Path("annotation")

IAA_FRACTION = 0.10
IAA_MIN = 5
# Annotator A gets this fraction of main items; C gets the rest
A_MAIN_FRAC = 450 / 1080  # ≈ 5/12

SYSTEMS = [
    {
        "label": "DocAlign",
        "bands": {
            1: DATA_ROOT / "docalign_orig/band1_parallel",
            2: DATA_ROOT / "docalign_orig/band2_parallel",
            3: DATA_ROOT / "docalign_orig/band3_parallel",
        },
        "suffix": "_sentence_pairs.jsonl",
    },
    {
        "label": "DocAlign-NF",
        "bands": {
            1: DATA_ROOT / "docalign_nofilter/band1",
            2: DATA_ROOT / "docalign_nofilter/band2",
            3: DATA_ROOT / "docalign_nofilter/band3",
        },
        "suffix": "_sentence_pairs.jsonl",
    },
    {
        "label": "Baseline",
        "bands": {
            1: DATA_ROOT / "baseline/band1",
            2: DATA_ROOT / "baseline/band2",
            3: DATA_ROOT / "baseline/band3",
        },
        "suffix": "_baseline_sentence_pairs.jsonl",
    },
    {
        "label": "Vecalign",
        "bands": {
            1: DATA_ROOT / "vecalign/band1",
            2: DATA_ROOT / "vecalign/band2",
            3: DATA_ROOT / "vecalign/band3",
        },
        "suffix": "_vecalign_sentence_pairs.jsonl",
    },
]

# IAA tertile split: 3 from low, 3 from mid, 4 from high  (for 10-item cells)
# For smaller cells the tertile sizes are computed dynamically.
# Main tertile: equal thirds (remainder goes to high).


# ── Helpers ───────────────────────────────────────────────────────────────────

def iaa_count(n: int) -> int:
    return max(IAA_MIN, round(n * IAA_FRACTION))


def load_cell(cell_dir: Path, suffix: str) -> dict[str, list[dict]]:
    """Load all filtered sentence pairs grouped by doc_id (≤100 docs)."""
    by_doc: dict[str, list[dict]] = {}
    for doc_dir in sorted(cell_dir.iterdir()):
        if not doc_dir.is_dir():
            continue
        if len(by_doc) >= 100:
            break
        sp_files = list(doc_dir.glob(f"*{suffix}"))
        if not sp_files:
            continue
        pairs = []
        for line in sp_files[0].read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("alignment_type") in VALID_TYPES:
                pairs.append(rec)
        if pairs:
            by_doc[doc_dir.name] = pairs
    return by_doc


def pick_one_per_doc(by_doc: dict, rng: random.Random) -> list[dict]:
    """Return one randomly selected item per document."""
    result = []
    for doc_id in sorted(by_doc):
        result.append(rng.choice(by_doc[doc_id]))
    return result


def tertile_sample_n(items: list[dict], n: int, rng: random.Random) -> list[dict]:
    """Draw n items from items via stratified score-tertile sampling.

    Splits items into 3 equal(ish) tertiles by score.  Distributes n across
    tertiles as evenly as possible; remainder goes to the largest (high) bucket.
    """
    sorted_items = sorted(items, key=lambda x: x["score"])
    total = len(sorted_items)
    cut1 = total // 3
    cut2 = 2 * total // 3
    tertiles = [
        sorted_items[:cut1],
        sorted_items[cut1:cut2],
        sorted_items[cut2:],
    ]
    base = n // 3
    rem = n % 3
    counts = [base, base, base + rem]
    sampled = []
    for pool, k in zip(tertiles, counts):
        sampled.extend(rng.sample(pool, min(k, len(pool))))
    return sampled


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    rng = random.Random(SEED)
    OUT_DIR.mkdir(exist_ok=True)

    # ── Step 0: Count available docs per cell and print table ────────────────
    print("\n── Cell pool sizes (docs with valid alignment pairs) ──────────────")
    print(f"  {'System':<14} {'Band':>4}  {'Pool':>5}  {'IAA':>4}  {'Main':>5}")
    print(f"  {'-'*14} {'-'*4}  {'-'*5}  {'-'*4}  {'-'*5}")

    cell_meta: dict[tuple, dict] = {}
    for sys in SYSTEMS:
        for band in (1, 2, 3):
            cell_dir = sys["bands"][band]
            if not cell_dir.exists():
                raise FileNotFoundError(f"Missing cell directory: {cell_dir}")
            # Count docs quickly
            n_docs = sum(
                1 for d in cell_dir.iterdir()
                if d.is_dir() and any(d.glob(f"*{sys['suffix']}"))
                and any(
                    json.loads(ln).get("alignment_type") in VALID_TYPES
                    for sp in d.glob(f"*{sys['suffix']}")
                    for ln in sp.read_text().splitlines() if ln.strip()
                )
            )
            pool_size = min(n_docs, 100)
            n_iaa = iaa_count(pool_size)
            n_main = pool_size - n_iaa
            cell_meta[(sys["label"], band)] = {
                "pool": pool_size,
                "iaa": n_iaa,
                "main": n_main,
            }
            print(f"  {sys['label']:<14} {band:>4}  {pool_size:>5}  {n_iaa:>4}  {n_main:>5}")

    total_pool = sum(v["pool"] for v in cell_meta.values())
    total_iaa = sum(v["iaa"] for v in cell_meta.values())
    total_main = sum(v["main"] for v in cell_meta.values())
    print(f"  {'TOTAL':<14} {'':>4}  {total_pool:>5}  {total_iaa:>4}  {total_main:>5}")
    print()

    # ── Sampling ─────────────────────────────────────────────────────────────

    all_iaa: list[dict] = []
    all_main: list[dict] = []

    for sys in SYSTEMS:
        for band in (1, 2, 3):
            cell_dir = sys["bands"][band]
            meta = cell_meta[(sys["label"], band)]
            n_iaa = meta["iaa"]
            n_main = meta["main"]

            by_doc = load_cell(cell_dir, sys["suffix"])
            pool = pick_one_per_doc(by_doc, rng)

            # Truncate to pool_size if needed (should match already)
            pool = pool[: meta["pool"]]

            # IAA: stratified sample of n_iaa from the full pool
            iaa_items = tertile_sample_n(pool, n_iaa, rng)
            iaa_doc_ids = {item["doc_id"] for item in iaa_items}

            # Main: all remaining docs (pool already sized to n_main + n_iaa)
            main_items = [x for x in pool if x["doc_id"] not in iaa_doc_ids]

            for item in iaa_items:
                item["system"] = sys["label"]
                item["band"] = band
            for item in main_items:
                item["system"] = sys["label"]
                item["band"] = band

            all_iaa.extend(iaa_items)
            all_main.extend(main_items)

    # ── Assign stable IDs ────────────────────────────────────────────────────

    rng.shuffle(all_main)  # shuffle before assigning IDs

    for i, item in enumerate(all_iaa, start=1):
        item["item_id"] = f"IAA_{i:04d}"
    for i, item in enumerate(all_main, start=1):
        item["item_id"] = f"MAIN_{i:04d}"

    # ── Build annotator files ────────────────────────────────────────────────

    a_main_count = round(len(all_main) * A_MAIN_FRAC)
    a_main = all_main[:a_main_count]
    c_main = all_main[a_main_count:]

    a_items = a_main + all_iaa
    c_items = c_main + all_iaa

    rng.shuffle(a_items)
    rng.shuffle(c_items)

    # ── Serialise ────────────────────────────────────────────────────────────

    ANNOTATION_FIELDS = ["item_id", "alignment_type", "src_text", "tgt_text"]

    def to_annotation(item: dict) -> dict:
        return {k: item[k] for k in ANNOTATION_FIELDS}

    (OUT_DIR / "iaa_items.json").write_text(
        json.dumps([to_annotation(x) for x in all_iaa], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (OUT_DIR / "annotator_A_items.json").write_text(
        json.dumps([to_annotation(x) for x in a_items], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (OUT_DIR / "annotator_C_items.json").write_text(
        json.dumps([to_annotation(x) for x in c_items], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # ── item_metadata.csv ────────────────────────────────────────────────────

    all_items = all_iaa + all_main
    meta_fields = ["item_id", "system", "band", "doc_id", "alignment_type", "auto_score"]
    with open(OUT_DIR / "item_metadata.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=meta_fields)
        writer.writeheader()
        for item in all_items:
            writer.writerow({
                "item_id":         item["item_id"],
                "system":          item["system"],
                "band":            item["band"],
                "doc_id":          item["doc_id"],
                "alignment_type":  item["alignment_type"],
                "auto_score":      item["score"],
            })

    # ── Sanity checks ────────────────────────────────────────────────────────

    print("── Sanity checks ──────────────────────────────────────────────────")

    iaa_ids = {x["item_id"] for x in all_iaa}
    main_ids = {x["item_id"] for x in all_main}
    assert len(iaa_ids) == total_iaa, \
        f"Expected {total_iaa} IAA IDs, got {len(iaa_ids)}"
    assert len(main_ids) == total_main, \
        f"Expected {total_main} MAIN IDs, got {len(main_ids)}"
    assert iaa_ids.isdisjoint(main_ids), "IAA and MAIN ID sets overlap!"
    print(f"  Unique IAA IDs:  {len(iaa_ids):>5}  ✓")
    print(f"  Unique MAIN IDs: {len(main_ids):>5}  ✓")

    a_iaa_count = sum(1 for x in a_items if x["item_id"].startswith("IAA_"))
    c_iaa_count = sum(1 for x in c_items if x["item_id"].startswith("IAA_"))
    assert a_iaa_count == total_iaa, f"A file: expected {total_iaa} IAA, got {a_iaa_count}"
    assert c_iaa_count == total_iaa, f"C file: expected {total_iaa} IAA, got {c_iaa_count}"
    print(f"  annotator_A: {len(a_items):>5} items  "
          f"({len(a_items)-total_iaa} MAIN + {total_iaa} IAA)  ✓")
    print(f"  annotator_C: {len(c_items):>5} items  "
          f"({len(c_items)-total_iaa} MAIN + {total_iaa} IAA)  ✓")

    iaa_cells = {(x["system"], x["band"]) for x in all_iaa}
    main_cells = {(x["system"], x["band"]) for x in all_main}
    assert len(iaa_cells) == 12, f"IAA covers {len(iaa_cells)}/12 cells"
    assert len(main_cells) == 12, f"MAIN covers {len(main_cells)}/12 cells"
    print(f"  All 12 cells covered in IAA and MAIN  ✓")

    # IAA not clustered at start/end of A and C
    a_iaa_pos = [i for i, x in enumerate(a_items) if x["item_id"].startswith("IAA_")]
    c_iaa_pos = [i for i, x in enumerate(c_items) if x["item_id"].startswith("IAA_")]
    print(f"  IAA in first 10 pos of A file: "
          f"{sum(1 for p in a_iaa_pos if p < 10)}  (expect ~2)")
    print(f"  IAA in first 10 pos of C file: "
          f"{sum(1 for p in c_iaa_pos if p < 10)}  (expect ~2)")

    print()
    print("── Output files written ───────────────────────────────────────────")
    for fname in ["iaa_items.json", "annotator_A_items.json",
                  "annotator_C_items.json", "item_metadata.csv"]:
        p = OUT_DIR / fname
        print(f"  {p}  ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
