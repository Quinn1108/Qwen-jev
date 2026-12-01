"""Audit source-schema completeness and write non-predictive data quality reports."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from features import select_primary_text

LABEL_MAP = {"yes": "climate", "no": "non-climate", "unsure": "not sufficient context to determine"}
EXPECTED_METADATA = (
    "url country text translation timestamp tweet_id account created_at metadata_match source_file "
    "author_name author_username author_verified bio link joined_date followers_count following_count "
    "total_posts is_reply reply_to media_type photo_count quoted_author quoted_text replies reposts likes "
    "bookmarks views note is_climate_change_related is_climate_policy_related"
).split()


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        rows = list(reader)
    return fields, rows


def duplicate_summary(rows, field):
    values = [str(row.get(field) or "").strip() for row in rows]
    values = [v for v in values if v]
    counts = Counter(values)
    return {"nonempty": len(values), "duplicate_values": sum(n > 1 for n in counts.values()),
            "rows_in_duplicate_sets": sum(n for n in counts.values() if n > 1)}


def audit_dataset(path, output="results/dataset_audit.json"):
    fields, rows = read_csv(path)
    actual_fields = [f for f in fields if f]
    label_column = "new_label" if "new_label" in fields else "label" if "label" in fields else None
    if not label_column:
        raise ValueError("Dataset needs a new_label or label column")
    normalized_labels = [LABEL_MAP.get((r.get(label_column) or "").strip().lower(),
                                       (r.get(label_column) or "").strip().lower()) for r in rows]
    counts = Counter(normalized_labels)
    missing = {}
    missing_by_class = {}
    for field in actual_fields:
        miss = [not str(r.get(field) or "").strip() for r in rows]
        missing[field] = {"missing": sum(miss), "coverage": 1 - sum(miss) / max(1, len(rows))}
        missing_by_class[field] = {}
        for label in sorted(counts):
            group = [m for m, y in zip(miss, normalized_labels) if y == label]
            missing_by_class[field][label] = {"missing": sum(group), "total": len(group)}
    absent = [f for f in EXPECTED_METADATA if f not in fields]
    timestamp_fields = [f for f in ("timestamp", "created_at", "joined_date") if f in fields]
    timestamp_report = {f: {"present": 0, "valid_iso": 0, "invalid": 0} for f in timestamp_fields}
    from datetime import datetime
    for row in rows:
        for field in timestamp_fields:
            value = str(row.get(field) or "").strip()
            if value:
                timestamp_report[field]["present"] += 1
                try:
                    datetime.fromisoformat(value.replace("Z", "+00:00"))
                    timestamp_report[field]["valid_iso"] += 1
                except ValueError:
                    timestamp_report[field]["invalid"] += 1
    timestamp_pairs = {"both_present": 0, "same_instant": 0, "same_date_only": 0, "different": 0, "unparseable": 0}
    if "timestamp" in fields and "created_at" in fields:
        for row in rows:
            left, right = str(row.get("timestamp") or "").strip(), str(row.get("created_at") or "").strip()
            if not left or not right: continue
            timestamp_pairs["both_present"] += 1
            try:
                a = datetime.fromisoformat(left.replace("Z", "+00:00")); b = datetime.fromisoformat(right.replace("Z", "+00:00"))
                if a == b: timestamp_pairs["same_instant"] += 1
                elif a.date() == b.date(): timestamp_pairs["same_date_only"] += 1
                else: timestamp_pairs["different"] += 1
            except ValueError: timestamp_pairs["unparseable"] += 1
    translations_by_class = {}
    for label in sorted(counts):
        group = [r for r, y in zip(rows, normalized_labels) if y == label]
        translations_by_class[label] = {"rows": len(group), "translation_available": sum(bool(str(r.get("translation") or "").strip()) for r in group)}
    near_duplicate_pairs = []
    if len(rows) <= 5000:
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
            texts = [str(r.get("text") or "") for r in rows]
            matrix = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=1).fit_transform(texts)
            sims = cosine_similarity(matrix, dense_output=False).tocoo()
            near_duplicate_pairs = [{"row_a": int(a + 2), "row_b": int(b + 2), "similarity": float(s)}
                                    for a, b, s in zip(sims.row, sims.col, sims.data) if a < b and s >= 0.95]
        except ValueError:
            pass
    metadata_match_meaning = (
        "Column is absent; its semantics and post-to-metadata alignment cannot be verified."
        if "metadata_match" not in fields else
        "Column exists; meaning must be confirmed from the data provider's documentation before use."
    )
    audit = {
        "source": str(path), "row_count": len(rows), "actual_columns": actual_fields,
        "blank_or_duplicate_header_count": len(fields) - len(actual_fields),
        "label_column": label_column, "class_distribution": dict(counts),
        "additional_annotation_or_target_derived_columns": [c for c in
            ("new_label", "note", "is_climate_change_related", "is_climate_policy_related") if c in fields],
        "predictor_safety": "Annotation and target-derived columns are retained for provenance and excluded from model inputs/features.",
        "missingness": missing, "missingness_by_class": missing_by_class,
        "expected_but_absent_columns": absent, "translation_coverage_by_class": translations_by_class,
        "duplicate_urls": duplicate_summary(rows, "url"),
        "duplicate_tweet_ids": duplicate_summary(rows, "tweet_id"),
        "duplicate_texts": duplicate_summary(rows, "text"),
        "near_duplicate_pairs_char_tfidf_cosine_ge_0_95": near_duplicate_pairs,
        "timestamp_validation": timestamp_report,
        "timestamp_created_at_value_comparison": timestamp_pairs,
        "timestamp_created_at_same_event": "Cannot determine: one or both columns are absent or lack source documentation.",
        "metadata_collection_time_relative_to_post": "Cannot determine from available fields/source documentation.",
        "metadata_match_interpretation": metadata_match_meaning,
        "metadata_match_value_counts": dict(Counter(str(r.get("metadata_match") or "<missing>").strip() for r in rows)) if "metadata_match" in fields else {},
        "alignment_check": "No separate metadata table or tweet_id was supplied; cross-table alignment could not be independently checked.",
    }
    target = Path(output); target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return audit


def write_language_report(path, output):
    _, rows = read_csv(path)
    fields = ["row_id", "detected_language", "language_detection_confidence", "selected_text", "text_source",
              "translation_required", "translation_available", "text_selection_status"]
    target = Path(output); target.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for idx, row in enumerate(rows, start=1):
            selection = select_primary_text(row)
            counts[selection.text_selection_status] += 1
            writer.writerow({"row_id": row.get("id") or row.get("url") or idx, **selection.as_dict()})
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/complete ground truth - full_ground_truth_with_labels.csv")
    p.add_argument("--audit-output", default="results/dataset_audit.json")
    p.add_argument("--language-data", default="data/climate_dev.csv")
    p.add_argument("--language-output", default="results/language_selection_report.csv")
    args = p.parse_args()
    audit = audit_dataset(args.data, args.audit_output)
    counts = write_language_report(args.language_data, args.language_output)
    print(json.dumps({"rows": audit["row_count"], "classes": audit["class_distribution"],
                      "language_selection_status_counts_dev_only": counts}, indent=2))


if __name__ == "__main__": main()
