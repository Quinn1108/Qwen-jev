"""Create a stratified development split while writing blind-test labels externally."""
import argparse
import csv
import random
from pathlib import Path

from train import split_rows


def stratified_holdout(rows, fraction, seed):
    labels = sorted({r["label"] for r in rows})
    n_holdout = round(len(rows) * fraction)
    buckets = {label: [r for r in rows if r["label"] == label] for label in labels}
    exact = {label: n_holdout * len(group) / len(rows) for label, group in buckets.items()}
    counts = {label: int(value) for label, value in exact.items()}
    remain = n_holdout - sum(counts.values())
    for label in sorted(labels, key=lambda k: (exact[k] - counts[k], k), reverse=True)[:remain]:
        counts[label] += 1
    held, dev = [], []
    for label in labels:
        group = buckets[label][:]; random.Random(f"{seed}:{label}:blind").shuffle(group)
        held.extend(group[:counts[label]]); dev.extend(group[counts[label]:])
    random.Random(seed).shuffle(held); random.Random(seed + 1).shuffle(dev)
    return dev, held


def write_csv(path, rows, columns):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def prepare(args):
    root = Path(__file__).resolve().parent
    source, dev_path, split_dir, test_path = map(Path, (args.input, args.dev_output, args.split_dir, args.test_output))
    if root == test_path.resolve() or root in test_path.resolve().parents:
        raise ValueError("Blind test output must be outside the repository workspace")
    destinations = [dev_path, split_dir / "train.csv", split_dir / "validation.csv",
                    split_dir / "split_assignments.csv", test_path]
    if not args.overwrite and any(p.exists() for p in destinations):
        raise FileExistsError("A requested output exists; select new output paths or pass --overwrite")
    with source.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle); source_columns = [c for c in (reader.fieldnames or []) if c]
        raw_rows = list(reader)
    label_column = args.label_column
    if label_column not in source_columns: raise ValueError(f"Missing label column {label_column!r}")
    rows, excluded_unsure = [], 0
    for line, row in enumerate(raw_rows, start=2):
        raw_label = str(row.get(label_column) or "").strip().lower()
        if raw_label == "unsure": excluded_unsure += 1; continue
        if raw_label in {"yes", "climate"}: label = "climate"
        elif raw_label in {"no", "non-climate"}: label = "non-climate"
        else: raise ValueError(f"Invalid label {raw_label!r} on source row {line}")
        if not str(row.get("text") or "").strip(): raise ValueError(f"Empty post text at source row {line}")
        data = {key: row.get(key, "") or "" for key in source_columns}
        data["label"] = label; rows.append(data)
    dev, held = stratified_holdout(rows, args.test_fraction, args.seed)
    dev_columns = source_columns + ([] if "label" in source_columns else ["label"])
    write_csv(dev_path, dev, dev_columns)
    parts = split_rows(dev, args.seed)
    split_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train", "validation"):
        write_csv(split_dir / f"{name}.csv", parts[name], dev_columns)
    assign = []
    for name in ("train", "validation"):
        assign.extend({"tweet_id": r.get("tweet_id", ""), "url": r.get("url", ""), "split": name} for r in parts[name])
    write_csv(split_dir / "split_assignments.csv", assign, ["tweet_id", "url", "split"])
    # This is the only output containing held-out labels, and must remain external.
    write_csv(test_path, held, dev_columns)
    print(f"Excluded unsure rows: {excluded_unsure}")
    print(f"Development rows: {len(dev)}; train: {len(parts['train'])}; validation: {len(parts['validation'])}")
    print(f"Blind test rows written outside workspace: {len(held)} -> {test_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True); p.add_argument("--label-column", default="new_label")
    p.add_argument("--dev-output", default="data/climate_dev.csv")
    p.add_argument("--split-dir", default="results/splits/dev_run")
    p.add_argument("--test-output", required=True, help="required path outside repository")
    p.add_argument("--test-fraction", type=float, default=0.1); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    prepare(p.parse_args())


if __name__ == "__main__": main()
