"""
build_failure_workfile.py

Merges annotation ratings, item metadata, and source/target text,
then filters to low-rated pairs for failure mode coding.

For main items (one annotator each), score is used directly.
For IAA items (three annotators each), mean score is used.

Output: failure_coding_workfile.tsv — one row per item, sorted by
system → band → score, with a blank failure_type column to fill in.

Usage:
    python build_failure_workfile.py
"""

import pandas as pd

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE = "./annotation"
RATINGS_PATH  = f"{BASE}/annotations_ratings.tsv"
METADATA_PATH = f"{BASE}/item_metadata.csv"
ITEMS_PATH    = f"{BASE}/items_for_sheet.tsv"
IAA_ITEMS_PATH = f"{BASE}/items_for_iaa.tsv"
OUTPUT_PATH   = "failure_coding_workfile.tsv"

SCORE_THRESHOLD = 2.5  # keep items at or below this score

# ── Load ──────────────────────────────────────────────────────────────────────
ratings  = pd.read_csv(RATINGS_PATH, sep="\t")
metadata = pd.read_csv(METADATA_PATH)
items    = pd.concat([
    pd.read_csv(ITEMS_PATH, sep="\t"),
    pd.read_csv(IAA_ITEMS_PATH, sep="\t"),
], ignore_index=True)

ratings["score"] = pd.to_numeric(ratings["score"], errors="coerce")

print(f"Ratings rows:  {len(ratings)}")
print(f"Unique items:  {ratings['item_id'].nunique()}")
print(f"Annotators:    {sorted(ratings['annotator_id'].unique())}")

# ── Build one score per item ───────────────────────────────────────────────────
# Main items have one annotator → mean is just that value.
# IAA items have three annotators → mean is informative.
# We track both cases transparently.
counts = ratings.groupby("item_id")["score"].count()
iaa_items = set(counts[counts > 1].index)

scores = (
    ratings
    .groupby("item_id")["score"]
    .agg(
        score="mean",
        n_annotators="count",
        scores_raw=lambda x: "/".join(str(int(v)) for v in sorted(x))
    )
    .reset_index()
)
scores["is_iaa"] = scores["item_id"].isin(iaa_items)

# ── Filter ─────────────────────────────────────────────────────────────────────
failures = scores[scores["score"] <= SCORE_THRESHOLD].copy()
print(f"\nItems at or below threshold ({SCORE_THRESHOLD}): {len(failures)}")
print(f"  of which IAA items: {failures['is_iaa'].sum()}")

# ── Merge ──────────────────────────────────────────────────────────────────────
failures = failures.merge(metadata, on="item_id", how="left")
text_cols = items[["item_id", "src_text", "tgt_text"]].drop_duplicates("item_id")
failures = failures.merge(text_cols, on="item_id", how="left")

missing_meta = failures["system"].isna().sum()
missing_text = failures["src_text"].isna().sum()
if missing_meta: print(f"WARNING: {missing_meta} items missing metadata")
if missing_text: print(f"WARNING: {missing_text} items missing text")

# ── Mark items that were flagged during annotation ─────────────────────────────
flagged_ids = set(
    ratings.loc[ratings["flag"].astype(str).str.upper() == "TRUE", "item_id"]
)
failures["any_flag"] = failures["item_id"].isin(flagged_ids)

# ── Sort: system → band → score ────────────────────────────────────────────────
system_order = {"DocAlign": 0, "DocAlign-NoFilter": 1, "Vecalign": 2, "LaBSE baseline": 3}
failures["_sys_sort"] = failures["system"].map(system_order).fillna(99)
failures = failures.sort_values(["_sys_sort", "band", "score"]).drop(columns="_sys_sort")

# ── Summary ────────────────────────────────────────────────────────────────────
print("\nFailures by system and band:")
print(
    failures.groupby(["system", "band"])["item_id"]
    .count()
    .rename("n_failures")
    .to_string()
)

# ── Write ──────────────────────────────────────────────────────────────────────
failures.insert(0, "failure_type", "")

cols = [
    "failure_type", "item_id", "system", "band",
    "score", "scores_raw", "n_annotators", "is_iaa",
    "alignment_type", "auto_score", "doc_id", "any_flag",
    "src_text", "tgt_text",
]
cols = [c for c in cols if c in failures.columns]

failures[cols].to_csv(OUTPUT_PATH, sep="\t", index=False)
print(f"\nWritten: {OUTPUT_PATH}  ({len(failures)} rows)")
print("\nCodes: A=para boundary confusion  B=topical false positive")
print("       C=pre-filter over-rejection  D=over-merging  X=unclear")