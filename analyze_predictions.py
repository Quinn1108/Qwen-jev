"""Create binary confusion matrices and FP/FN review files from predictions."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


LABEL_MAP = {
    "climate": "climate", "yes": "climate", "1": "climate",
    "non-climate": "non-climate", "non climate": "non-climate", "no": "non-climate", "0": "non-climate",
    "unsure": "unsure", "not sufficient context to determine": "unsure",
}
IDENTIFIERS = ("tweet_id", "url", "id")


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader.fieldnames), list(reader)


def canonical_label(value):
    value = str(value or "").strip().lower()
    if value not in LABEL_MAP:
        raise ValueError(f"Unsupported label {value!r}; expected climate/non-climate/unsure or yes/no")
    return LABEL_MAP[value]


def row_aliases(row):
    return [str(row.get(column) or "").strip() for column in IDENTIFIERS
            if str(row.get(column) or "").strip()]


def alias_index(rows, description, allow_missing=False):
    index = {}
    for position, row in enumerate(rows):
        aliases = row_aliases(row)
        if not aliases:
            if allow_missing:
                continue
            raise ValueError(f"{description} row {position + 2} has no tweet_id, url, or id to join on")
        for alias in aliases:
            previous = index.get(alias)
            if previous is not None and previous != position:
                raise ValueError(f"Duplicate/ambiguous identifier {alias!r} in {description}")
            index[alias] = position
    return index


def join_by_alias(source_rows, other_rows, source_name, other_name):
    index = alias_index(source_rows, source_name)
    matches = []
    used = set()
    for position, row in enumerate(other_rows):
        found = {index[a] for a in row_aliases(row) if a in index}
        if len(found) != 1:
            raise ValueError(f"Could not uniquely match {other_name} row {position + 2} to {source_name}")
        source_position = found.pop()
        if source_position in used:
            raise ValueError(f"Multiple {other_name} rows match the same {source_name} post")
        used.add(source_position)
        matches.append(source_position)
    return matches


def confusion(rows):
    # Rows are true labels; columns are predicted labels. Positive class is climate.
    counts = Counter((row["ground_truth"], row["predicted_label"]) for row in rows)
    return {
        "labels": ["non-climate", "climate"],
        "matrix_rows_true_columns_predicted": [
            [counts[("non-climate", "non-climate")], counts[("non-climate", "climate")]],
            [counts[("climate", "non-climate")], counts[("climate", "climate")]],
        ],
        "true_negative": counts[("non-climate", "non-climate")],
        "false_positive": counts[("non-climate", "climate")],
        "false_negative": counts[("climate", "non-climate")],
        "true_positive": counts[("climate", "climate")],
        "evaluated_binary_posts": len(rows),
    }


def write_rows(path, rows):
    path = Path(path)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    if not fields:
        fields = ["ground_truth", "predicted_label"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def analyze_validation(development_path, predictions_path):
    _, development = read_csv(development_path)
    _, predictions = read_csv(predictions_path)
    dev_index = alias_index(development, "development CSV", allow_missing=True)
    analyzed = []
    for position, prediction in enumerate(predictions):
        truth = canonical_label(prediction.get("ground_truth"))
        if str(prediction.get("text") or "").strip():
            # An enriched validation file can carry the exact cache row alongside
            # the prediction, avoiding fragile joins to a later CSV copy.
            source = prediction
        else:
            matches = {dev_index[a] for a in row_aliases(prediction) if a in dev_index}
            if len(matches) == 1:
                source = development[matches.pop()]
            elif not matches and str(prediction.get("id") or "").strip().isdigit():
                # train.read_rows assigns zero-based CSV row ordinals when the source
                # has no id/url. The truth label below verifies this positional join.
                row_index = int(str(prediction["id"]).strip())
                if row_index >= len(development):
                    raise ValueError(f"Validation row ID {row_index} is outside the development CSV")
                source = development[row_index]
            else:
                raise ValueError(f"Could not uniquely match validation prediction row {position + 2} to development CSV. Enrich predictions from the training feature cache first.")
        source_label = source.get("label")
        source_truth = canonical_label(source_label) if str(source_label or "").strip() else truth
        if truth != source_truth:
            raise ValueError("Validation ID/label does not match the development CSV. Use the training feature cache to enrich validation predictions.")
        predicted = canonical_label(prediction.get("predicted_label"))
        if truth == "unsure" or predicted == "unsure":
            raise ValueError("Validation predictions should contain only the two binary classes")
        analyzed.append({**source, "ground_truth": truth, "predicted_label": predicted,
                         "error_type": "FP" if truth == "non-climate" and predicted == "climate"
                         else "FN" if truth == "climate" and predicted == "non-climate" else "correct"})
    return analyzed


def analyze_test(labels_path, predictions_path, label_column):
    label_fields, labeled = read_csv(labels_path)
    _, predictions = read_csv(predictions_path)
    if label_column not in label_fields:
        if label_column == "new_label" and "label" in label_fields:
            label_column = "label"
        else:
            raise ValueError(f"Test labels CSV lacks label column {label_column!r}")
    matches = join_by_alias(labeled, predictions, "labeled blind-test CSV", "test predictions")
    analyzed, unsure = [], []
    for prediction, source_position in zip(predictions, matches):
        source = labeled[source_position]
        truth = canonical_label(source.get(label_column))
        predicted = canonical_label(prediction.get("predicted_label"))
        row = {**source, "predicted_label": predicted}
        if truth == "unsure":
            unsure.append({**row, "ground_truth": truth, "error_type": "excluded_unsure"})
            continue
        if predicted == "unsure":
            raise ValueError("The binary classifier unexpectedly emitted an unsure prediction")
        row["ground_truth"] = truth
        row["error_type"] = "FP" if truth == "non-climate" and predicted == "climate" else \
                             "FN" if truth == "climate" and predicted == "non-climate" else "correct"
        analyzed.append(row)
    return analyzed, unsure


def save_report(name, rows, output_dir):
    report = confusion(rows)
    (output_dir / f"{name}_confusion_matrix.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for code, filename in (("FP", f"{name}_false_positives.csv"), ("FN", f"{name}_false_negatives.csv")):
        write_rows(output_dir / filename, [row for row in rows if row["error_type"] == code])
    print(f"{name}: {json.dumps(report)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-csv", required=True)
    parser.add_argument("--validation-predictions", required=True)
    parser.add_argument("--test-labels", required=True, help="Keep this labeled file local and outside the training workspace")
    parser.add_argument("--test-predictions", required=True)
    parser.add_argument("--test-label-column", default="new_label")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    validation = analyze_validation(args.development_csv, args.validation_predictions)
    test, unsure = analyze_test(args.test_labels, args.test_predictions, args.test_label_column)
    save_report("validation", validation, out)
    save_report("test", test, out)
    write_rows(out / "validation_false_positives.csv", [r for r in validation if r["error_type"] == "FP"])
    write_rows(out / "validation_false_negatives.csv", [r for r in validation if r["error_type"] == "FN"])
    write_rows(out / "test_false_positives.csv", [r for r in test if r["error_type"] == "FP"])
    write_rows(out / "test_false_negatives.csv", [r for r in test if r["error_type"] == "FN"])
    write_rows(out / "test_unsure_predictions_excluded.csv", unsure)
    print(f"Excluded unsure test posts from binary metrics: {len(unsure)}")
    print(f"Analysis files saved under {out}")


if __name__ == "__main__":
    main()
