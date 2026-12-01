"""Train the climate classification head on a labeled CSV."""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import torch
from torch import nn

from model import (HEAD_PATH, LABELS, MAX_LENGTH, build_jev, count_truncated, encode,
                   save_head, resolve_dtype, MODEL_IDS, model_slug)
from features import format_post, load_codebook, select_primary_text

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "complete ground truth - Sheet1.csv"


def normalize_label(value):
    value = str(value).strip().lower()
    mapping = {
        "non-climate": 0, "no": 0,
        "climate": 1, "yes": 1,
        "not sufficient context to determine": 2,
        "unsure": 2,
    }
    if value not in mapping:
        raise ValueError(f"Unknown label {value!r}; expected yes/no/unsure or supported class names")
    return LABELS[mapping[value]]


def read_rows(path):
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {"text", "label"}.issubset(reader.fieldnames):
            raise ValueError(f"{path} must contain required columns: text, label")
        rows, seen = [], {}
        for line, record in enumerate(reader, start=2):
            text = record.get("text")
            if text is None or not text.strip():
                raise ValueError(f"Missing or empty text at CSV row {line}")
            label = normalize_label(record.get("label", ""))
            key = text.strip()
            if key in seen and seen[key] != label:
                raise ValueError(f"Conflicting labels for duplicate text at CSV row {line}")
            if key in seen:
                raise ValueError(f"Duplicate text at CSV row {line}; deduplicate explicitly")
            seen[key] = label
            identifier = record.get("id") or record.get("url") or str(line - 1)
            row = {k: v for k, v in record.items() if k and v is not None}
            row.update({"id": identifier, "text": text,
                        "translation": record.get("translation") or "", "label": label})
            row.update(select_primary_text(row).as_dict())
            rows.append(row)
    if not rows:
        raise ValueError(f"No data rows in {path}")
    counts = {label: sum(row["label"] == label for row in rows) for label in LABELS}
    print(f"Loaded {len(rows)} rows; class distribution: {counts}")
    return rows


def prepare_dataset(path, output=None):
    """Convert supplied metadata CSV into explicit text/label rows."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"text", "new_label"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path} must contain {sorted(required)}")
        rows = []
        for line, record in enumerate(reader, start=2):
            label_value = record["new_label"].strip().lower()
            row = {k: v for k, v in record.items() if k and v is not None}
            row.update({"id": record.get("url") or str(line - 1), "text": record["text"],
                        "translation": record.get("translation") or "",
                        "label": normalize_label(label_value)})
            row.update(select_primary_text(row).as_dict())
            rows.append(row)
    # Route through the common validator so metadata and normalized CSVs obey
    # identical missing-text, duplicate, and conflicting-label rules.
    import tempfile
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir) / "normalized.csv"
        with temp_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader(); writer.writerows(rows)
        validated = read_rows(temp_path)
    if output:
        out = Path(output); out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in validated for k in row)))
            writer.writeheader(); writer.writerows(validated)
    return validated


def split_rows(rows, seed=0):
    """Split development data into deterministic stratified 8:1 train/validation sets."""
    if len(rows) < 9:
        raise ValueError("At least 9 development rows are required for an 8:1 split")
    val_size = round(len(rows) / 9)
    counts = {}
    for row in rows:
        counts[row["label"]] = counts.get(row["label"], 0) + 1
    if any(count < 2 for count in counts.values()):
        raise ValueError(f"Cannot stratify 8:1 train/validation split; class counts are {counts}")
    exact = {label: val_size * count / len(rows) for label, count in counts.items()}
    val_counts = {label: int(value) for label, value in exact.items()}
    remainder = val_size - sum(val_counts.values())
    for label in sorted(counts, key=lambda key: (exact[key] - val_counts[key], key), reverse=True)[:remainder]:
        val_counts[label] += 1
    buckets = {}
    for row in rows:
        buckets.setdefault(row["label"], []).append(row)
    train_rows, validation_rows = [], []
    for label in sorted(buckets):
        group = buckets[label][:]
        random.Random(f"{seed}:{label}").shuffle(group)
        validation_rows.extend(group[:val_counts[label]])
        train_rows.extend(group[val_counts[label]:])
    random.Random(seed).shuffle(train_rows)
    random.Random(seed + 1).shuffle(validation_rows)
    return {
        "train": train_rows,
        "validation": validation_rows,
    }


def write_splits(splits, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = [output_dir / f"{split_name}.csv" for split_name in splits
                if (output_dir / f"{split_name}.csv").exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite existing split files: " + ", ".join(map(str, existing)))
    for split_name, rows in splits.items():
        path = output_dir / f"{split_name}.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)


def accuracy(model, tokenizer, rows, device, batch_size, max_length, *, codebook_mode="text_only",
             codebook_text=None, short_instruction=None, metadata_groups=()):
    if not rows:
        raise ValueError("Cannot evaluate an empty split")
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            ids, mask = encode(tokenizer, [model_input(r, codebook_mode=codebook_mode,
                codebook_text=codebook_text, short_instruction=short_instruction,
                metadata_groups=metadata_groups) for r in batch], device, max_length)
            targets = torch.tensor([model.labels.index(r["label"]) for r in batch], device=device)
            correct += int((model(ids, mask).argmax(dim=1) == targets).sum().item())
            total += len(batch)
    return correct / total


def model_input(row, *, codebook_mode="text_only", codebook_text=None,
                short_instruction=None, metadata_groups=()):
    selection = select_primary_text(row)
    return format_post(row, selection, codebook_mode=codebook_mode, codebook_text=codebook_text,
                       short_instruction=short_instruction, metadata_groups=metadata_groups)


def train(rows, device, epochs=20, learning_rate=1e-3, batch_size=8,
          max_length=MAX_LENGTH, seed=0, output_path=HEAD_PATH,
          validation_rows=None, labels=LABELS, model_id=None, dtype=None,
          local_files_only=False,
          pooling_strategy="last_non_padding_token", normalize_embeddings=False,
          codebook_mode="text_only", codebook_text=None, short_instruction=None,
          metadata_groups=()):
    random.seed(seed); torch.manual_seed(seed)
    model_id = model_id or MODEL_IDS["1.5b"]
    tokenizer, model = build_jev(device, dtype=dtype, labels=labels, model_id=model_id,
        local_files_only=local_files_only,
        pooling_strategy=pooling_strategy, normalize_embeddings=normalize_embeddings)
    model.score.reset_parameters()
    model.train()
    format_kwargs = dict(codebook_mode=codebook_mode, codebook_text=codebook_text,
                         short_instruction=short_instruction, metadata_groups=metadata_groups)
    model.input_config = {"max_length": max_length, "pooling": pooling_strategy,
        "normalized": normalize_embeddings, "codebook_mode": codebook_mode,
        "codebook_text": codebook_text, "short_instruction": short_instruction,
        "metadata_groups": list(metadata_groups),
        "language_policy": "conservative-script-stopword-v1"}
    formatted = [model_input(r, **format_kwargs) for r in rows]
    truncations = count_truncated(tokenizer, formatted, max_length)
    print(f"Posts truncated at {max_length} tokens: {truncations}/{len(rows)}")
    optimizer = torch.optim.AdamW(model.score.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    best_validation_accuracy = -1.0
    best_state = None
    for epoch in range(epochs):
        order = list(range(len(rows))); random.Random(seed + epoch).shuffle(order)
        total_loss = 0.0
        for start in range(0, len(order), batch_size):
            batch = [rows[i] for i in order[start:start + batch_size]]
            ids, mask = encode(tokenizer, [model_input(r, **format_kwargs) for r in batch], device, max_length)
            targets = torch.tensor([model.labels.index(r["label"]) for r in batch], device=device)
            logits = model(ids, mask); loss = criterion(logits, targets)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total_loss += loss.item()
        message = f"epoch {epoch + 1} loss {total_loss / max(1, (len(rows)+batch_size-1)//batch_size):.4f}"
        if validation_rows is not None:
            val_accuracy = accuracy(model, tokenizer, validation_rows, device, batch_size, max_length, **format_kwargs)
            message += f" validation_accuracy {val_accuracy:.3f}"
            if val_accuracy > best_validation_accuracy:
                best_validation_accuracy = val_accuracy
                best_state = {k: v.detach().cpu().clone() for k, v in model.score.state_dict().items()}
        print(message)
    if best_state is not None:
        model.score.load_state_dict(best_state)
    model.eval(); save_head(model, output_path)
    return model, tokenizer


def smoke_test(model, tokenizer, device, max_length=MAX_LENGTH):
    """Minimal execution check; deliberately does not report accuracy."""
    model.train()
    before = {k: v.detach().clone() for k, v in model.score.state_dict().items()}
    backbone_before = [p.detach().clone() for p in model.backbone.parameters()]
    ids, mask = encode(tokenizer, ["A climate policy post", "An unrelated sports post"], device, max_length)
    assert ids.shape == mask.shape and ids.shape[0] == 2
    features = model.extract_features(ids, mask)
    assert features.shape == (2, model.score.in_features)
    logits = model.classify_features(features)
    assert logits.shape == (2, len(LABELS))
    loss = nn.CrossEntropyLoss()(logits, torch.tensor([1, 0], device=device))
    loss.backward()
    assert torch.isfinite(loss) and model.score.weight.grad is not None
    assert torch.isfinite(model.score.weight.grad).all()
    assert all(p.grad is None for p in model.backbone.parameters())
    opt = torch.optim.AdamW(model.score.parameters(), lr=1e-3)
    opt.step()
    assert any(not torch.equal(before[k], v) for k, v in model.score.state_dict().items())
    assert all(torch.equal(before_p, p.detach()) for before_p, p in zip(backbone_before, model.backbone.parameters()))
    return True


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=str(HEAD_PATH))
    parser.add_argument("--split-dir", default=str(ROOT / "results" / "splits"))
    parser.add_argument("--binary-only", action="store_true",
                        help="exclude insufficient-context rows and train a two-class climate head")
    parser.add_argument("--i-have-held-out-test-externally", action="store_true",
                        help="confirm --data contains development rows only; test rows/labels are external")
    parser.add_argument("--prepare-metadata-csv", action="store_true",
                        help="read metadata schema and map yes/no/unsure to the three classes")
    parser.add_argument("--backbone", choices=["1.5b", "14b"], default="1.5b")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--pooling", choices=["last_non_padding_token", "mean"], default="last_non_padding_token")
    parser.add_argument("--normalize-embeddings", action="store_true")
    parser.add_argument("--codebook-mode", choices=["text_only", "short_task", "full_codebook"], default="text_only")
    parser.add_argument("--codebook", default=None)
    parser.add_argument("--short-instruction-file", default=None)
    parser.add_argument("--metadata-groups", nargs="*", choices=["geotemporal", "author", "quoted", "quoted_author", "conversation_media"], default=[])
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.i_have_held_out_test_externally:
        raise SystemExit(
            "For blind evaluation, hold test posts and labels outside this workspace, pass only "
            "development rows with --data, and confirm with --i-have-held-out-test-externally."
        )
    path = Path(args.data)
    rows = prepare_dataset(path) if args.prepare_metadata_csv else read_rows(path)
    if args.binary_only:
        before = len(rows)
        rows = [row for row in rows if row["label"] != "not sufficient context to determine"]
        print(f"Excluded {before - len(rows)} insufficient-context rows; binary run has {len(rows)} posts")
        labels = ("non-climate", "climate")
    else:
        labels = LABELS
    model_id = MODEL_IDS[args.backbone]
    output_path = Path(args.output) if args.output != str(HEAD_PATH) else ROOT / "artifacts" / model_slug(model_id) / "climate_head.pt"
    splits = split_rows(rows, args.seed)
    split_dir = Path(args.split_dir)
    protected_outputs = [output_path, split_dir / "train.csv", split_dir / "validation.csv",
                         split_dir / "split_assignments.csv", split_dir / "language_selection_report.csv",
                         split_dir / "codebook_overlap_review.csv"]
    existing = [path for path in protected_outputs if path.exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite existing run outputs: " + ", ".join(map(str, existing)))
    write_splits(splits, args.split_dir)
    assignment_path.parent.mkdir(parents=True, exist_ok=True)
    with assignment_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "split"]); writer.writeheader()
        for split_name, split_rows_ in splits.items():
            writer.writerows({"id": row["id"], "split": split_name} for row in split_rows_)
    print(f"Saved development train/validation splits (8:1) to {args.split_dir}; no test data was read or written")
    for split_name, split in splits.items():
        distribution = {label: sum(row["label"] == label for row in split) for label in labels}
        print(f"{split_name}: {len(split)} rows; class distribution {distribution}")
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS requested but unavailable")
    dtype = resolve_dtype(args.dtype, device)
    codebook_text = load_codebook(args.codebook) if args.codebook else None
    instruction = Path(args.short_instruction_file).read_text(encoding="utf-8") if args.short_instruction_file else None
    if args.codebook_mode == "full_codebook" and codebook_text is None:
        raise SystemExit("--codebook-mode full_codebook requires --codebook PATH")
    if args.codebook_mode == "short_task" and instruction is None:
        raise SystemExit("--codebook-mode short_task requires --short-instruction-file with approved codebook wording")
    from features import codebook_overlap_report
    overlaps = codebook_overlap_report(codebook_text, rows)
    if overlaps:
        overlap_path = split_dir / "codebook_overlap_review.csv"
        with overlap_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["id", "overlap_ratio", "review"])
            writer.writeheader(); writer.writerows(overlaps)
        print(f"Flagged {len(overlaps)} possible codebook/example overlaps for review: {overlap_path}")
    language_report = split_dir / "language_selection_report.csv"
    language_report.parent.mkdir(parents=True, exist_ok=True)
    report_fields = ["id", "detected_language", "language_detection_confidence", "text_source",
                     "translation_required", "translation_available", "text_selection_status"]
    with language_report.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=report_fields); writer.writeheader()
        writer.writerows({k: row.get(k, "") for k in report_fields} for row in rows)
    print(f"device: {device}")
    train(splits["train"], device, args.epochs, args.lr, args.batch_size, args.max_length,
          args.seed, output_path,
          validation_rows=splits["validation"], labels=labels, model_id=model_id, dtype=dtype,
          local_files_only=args.local_files_only,
          pooling_strategy=args.pooling, normalize_embeddings=args.normalize_embeddings,
          codebook_mode=args.codebook_mode, codebook_text=codebook_text,
          short_instruction=instruction, metadata_groups=args.metadata_groups)
    print(f"saved classification head to {output_path}")


if __name__ == "__main__":
    main()
