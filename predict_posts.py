"""Classify posts from a CSV while preserving every original input column."""
import argparse
import csv
from pathlib import Path

import torch

from model import (HEAD_PATH, LABELS, MAX_LENGTH, MODEL_IDS, build_jev,
                   count_truncated, load_head, predict, resolve_dtype, read_head_metadata)
from features import format_post, load_codebook, select_primary_text


def read_posts(path, text_column="text"):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or text_column not in reader.fieldnames:
            raise ValueError(f"Input CSV must contain a {text_column!r} column")
        rows = list(reader)
    for line, row in enumerate(rows, start=2):
        if row.get(text_column) is None or not row[text_column].strip():
            raise ValueError(f"Missing or empty post text at CSV row {line}")
    return reader.fieldnames, rows


def write_predictions(input_columns, rows, predictions, output):
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    derived = ["detected_language", "language_detection_confidence", "selected_text", "text_source",
               "translation_required", "translation_available", "text_selection_status",
               "predicted_label", "confidence", "climate_probability", "non_climate_probability",
               "not_sufficient_context_probability"]
    columns = list(dict.fromkeys(list(input_columns) + derived))
    if len(rows) != len(predictions):
        raise ValueError("Prediction count does not match input row count")
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns); writer.writeheader()
        for row, result in zip(rows, predictions):
            writer.writerow({**row, **result})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True); parser.add_argument("--output", required=True)
    parser.add_argument("--head", default=str(HEAD_PATH)); parser.add_argument("--text-column", default="text")
    parser.add_argument("--batch-size", type=int, default=32); parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--backbone", choices=["1.5b", "14b"], default=None)
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--pooling", choices=["last_non_padding_token", "mean"], default=None)
    parser.add_argument("--normalize-embeddings", action="store_true", default=None)
    parser.add_argument("--codebook-mode", choices=["text_only", "short_task", "full_codebook"], default=None)
    parser.add_argument("--codebook", default=None); parser.add_argument("--short-instruction-file", default=None)
    parser.add_argument("--metadata-groups", nargs="*", choices=["geotemporal", "author", "quoted", "quoted_author", "conversation_media"], default=None)
    args = parser.parse_args()
    columns, rows = read_posts(args.input, args.text_column)
    checkpoint = read_head_metadata(args.head)
    saved_config = checkpoint.get("input_config") or {}
    saved_backbone = checkpoint["backbone_id"]
    backbone_key = "14b" if "14B" in saved_backbone else "1.5b"
    if args.backbone is not None and MODEL_IDS[args.backbone] != saved_backbone:
        raise ValueError(f"Head requires {saved_backbone}; --backbone selected {MODEL_IDS[args.backbone]}")
    args.backbone = backbone_key
    args.max_length = args.max_length if args.max_length is not None else saved_config.get("max_length", MAX_LENGTH)
    args.pooling = args.pooling if args.pooling is not None else saved_config.get("pooling", "last_non_padding_token")
    args.normalize_embeddings = (args.normalize_embeddings if args.normalize_embeddings is not None
                                 else saved_config.get("normalized", False))
    args.codebook_mode = args.codebook_mode if args.codebook_mode is not None else saved_config.get("codebook_mode", "text_only")
    args.metadata_groups = args.metadata_groups if args.metadata_groups is not None else saved_config.get("metadata_groups", [])
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available(): raise SystemExit("CUDA requested but unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available(): raise SystemExit("MPS requested but unavailable")
    model_id = saved_backbone; dtype = resolve_dtype(args.dtype, device)
    stored_codebook = saved_config.get("codebook_text")
    codebook_text = load_codebook(args.codebook) if args.codebook else stored_codebook
    stored_instruction = saved_config.get("short_instruction")
    instruction = Path(args.short_instruction_file).read_text(encoding="utf-8") if args.short_instruction_file else stored_instruction
    if args.codebook and stored_codebook is not None and codebook_text != stored_codebook:
        raise ValueError("Inference codebook differs from the codebook used to train this head")
    if args.short_instruction_file and stored_instruction is not None and instruction != stored_instruction:
        raise ValueError("Inference short instruction differs from the text used to train this head")
    if (args.pooling != saved_config.get("pooling", args.pooling)
            or args.max_length != saved_config.get("max_length", args.max_length)
            or args.normalize_embeddings != saved_config.get("normalized", args.normalize_embeddings)
            or args.codebook_mode != saved_config.get("codebook_mode", args.codebook_mode)
            or args.metadata_groups != saved_config.get("metadata_groups", args.metadata_groups)):
        raise ValueError("Inference settings must match the settings stored with the classification head")
    if args.codebook_mode == "full_codebook" and codebook_text is None: raise SystemExit("full_codebook requires --codebook")
    if args.codebook_mode == "short_task" and instruction is None: raise SystemExit("short_task requires approved --short-instruction-file")
    tokenizer, model = build_jev(device, dtype=dtype, labels=tuple(checkpoint["labels"]), model_id=model_id,
        local_files_only=args.local_files_only,
        revision=checkpoint.get("backbone_revision") or "main",
        pooling_strategy=args.pooling, normalize_embeddings=args.normalize_embeddings)
    load_head(model, args.head); model.eval()
    format_kwargs = dict(codebook_mode=args.codebook_mode, codebook_text=codebook_text,
                         short_instruction=instruction, metadata_groups=args.metadata_groups)
    model_rows = []
    selected = []
    for row in rows:
        model_row = dict(row); model_row["text"] = row[args.text_column]
        selection = select_primary_text(model_row)
        selected.append(selection); model_rows.append(model_row)
        row.update(selection.as_dict())
    texts = [format_post(row, selection, **format_kwargs) for row, selection in zip(model_rows, selected)]
    truncated = count_truncated(tokenizer, texts, args.max_length)
    print(f"Posts truncated at {args.max_length} tokens: {truncated}/{len(rows)}")
    write_predictions(columns, rows, predict(model, tokenizer, texts, args.batch_size, args.max_length), args.output)
    print(f"Wrote {len(rows)} predictions to {args.output}; softmax scores are uncalibrated.")


if __name__ == "__main__": main()
