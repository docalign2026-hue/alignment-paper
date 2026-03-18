
import csv
import json
from pathlib import Path

ANNOTATION_DIR = Path("annotation")
METADATA_CSV   = ANNOTATION_DIR / "item_metadata.csv"
A_ITEMS_JSON   = ANNOTATION_DIR / "annotator_A_items.json"
C_ITEMS_JSON   = ANNOTATION_DIR / "annotator_C_items.json"
OUT_CSV        = ANNOTATION_DIR / "items_for_sheet.tsv"
IAA_TSV        = ANNOTATION_DIR / "items_for_iaa.tsv"

SHEET_COLUMNS = ["item_id", "system", "band", "alignment_type", "src_text", "tgt_text", "auto_score"]


def main():
    # Load metadata (system, band, doc_id, auto_score per item_id)
    metadata = {}
    with open(METADATA_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            metadata[row["item_id"]] = row

    # Load text content from both annotator JSONs, keyed by item_id
    texts = {}
    for path in [A_ITEMS_JSON, C_ITEMS_JSON]:
        for item in json.loads(path.read_text(encoding="utf-8")):
            if item["item_id"] not in texts:
                texts[item["item_id"]] = item

    # Join and write — MAIN_ items only, ordered by item_id
    main_ids = sorted(
        (iid for iid in metadata if iid.startswith("MAIN_")),
        key=lambda x: int(x.split("_")[1])
    )

    iaa_ids = sorted(
        (iid for iid in metadata if iid.startswith("IAA_")),
        key=lambda x: int(x.split("_")[1])
    )

    missing_text = [iid for iid in main_ids if iid not in texts]
    if missing_text:
        print(f"WARNING: {len(missing_text)} MAIN items have no text in the annotation JSONs:")
        for iid in missing_text[:10]:
            print(f"  {iid}")
        if len(missing_text) > 10:
            print(f"  ... and {len(missing_text) - 10} more")

    rows_written = 0
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SHEET_COLUMNS, delimiter='\t')
        writer.writeheader()
        for iid in main_ids:
            meta = metadata[iid]
            text = texts.get(iid, {})
            writer.writerow({
                "item_id":        iid,
                "system":         meta["system"],
                "band":           meta["band"],
                "alignment_type": text.get("alignment_type", meta.get("alignment_type", "")),
                "src_text":       text.get("src_text", ""),
                "tgt_text":       text.get("tgt_text", ""),
                "auto_score":     meta["auto_score"],
            })
            rows_written += 1

    print(f"Written {rows_written} MAIN items to {OUT_CSV}")
    with open(IAA_TSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SHEET_COLUMNS, delimiter='\t')
        writer.writeheader()
        for iid in iaa_ids:
            meta = metadata[iid]
            text = texts.get(iid, {})
            writer.writerow({
                "item_id":        iid,
                "system":         meta["system"],
                "band":           meta["band"],
                "alignment_type": text.get("alignment_type", meta.get("alignment_type", "")),
                "src_text":       text.get("src_text", ""),
                "tgt_text":       text.get("tgt_text", ""),
                "auto_score":     meta["auto_score"],
            })
            rows_written += 1
    print()
    print("Next steps:")
    print("  1. Open your Google Sheet and click on the 'Items' tab")
    print("  2. File → Import → Upload → select annotation/items_for_sheet.tsv")
    print("  3. Import location: Replace current sheet")
    print("  4. Separator type: Tab")
    print("  5. Click Import data")


if __name__ == "__main__":
    main()