"""HPC stage A: resumable frozen-backbone extraction on development data only."""
import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import torch

from features import format_post, load_codebook, select_primary_text, selection_report, codebook_overlap_report
from model import (LABELS, MODEL_IDS, JevModel, cache_metadata, count_truncated,
                   encode, load_backbone, load_tokenizer, model_slug, resolve_dtype)
from train import read_rows


def fingerprint_dataset(rows, formatted):
    """Fingerprint every persisted row field as well as the exact model input."""
    payload = json.dumps({"rows": rows, "formatted": formatted}, ensure_ascii=False,
                         sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def extract(args):
    rows = read_rows(args.data)
    if args.binary_only:
        rows = [r for r in rows if r["label"] != "not sufficient context to determine"]
    labels = tuple(args.labels.split(",")) if args.labels else tuple(label for label in LABELS if label in {r["label"] for r in rows})
    rows = [r for r in rows if r["label"] in labels]
    codebook = load_codebook(args.codebook) if args.codebook else None
    instruction = Path(args.short_instruction_file).read_text(encoding="utf-8") if args.short_instruction_file else None
    if args.codebook_mode == "full_codebook" and not codebook:
        raise ValueError("full_codebook mode requires --codebook")
    if args.codebook_mode == "short_task" and not instruction:
        raise ValueError("short_task mode requires approved --short-instruction-file")
    model_id = MODEL_IDS[args.backbone]
    device = torch.device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    selections = [select_primary_text(r) for r in rows]
    overlaps = codebook_overlap_report(codebook, rows)
    config = {"language_policy": "conservative-script-stopword-v1", "codebook_mode": args.codebook_mode,
              "metadata_groups": args.metadata_groups, "pooling": args.pooling,
              "normalized": args.normalize_embeddings, "max_length": args.max_length}
    formatted = [format_post(r, s, codebook_mode=args.codebook_mode, codebook_text=codebook,
                 short_instruction=instruction, metadata_groups=args.metadata_groups)
                 for r, s in zip(rows, selections)]
    # Fingerprint all source fields, not only model text: this cache also carries
    # labels/metadata consumed by later fold-local structured-feature pipelines.
    full_fp = fingerprint_dataset(rows, formatted)
    outdir = Path(args.cache_root) / model_slug(model_id) / full_fp[:24]
    outdir.mkdir(parents=True, exist_ok=True)
    if overlaps:
        with (outdir / "codebook_overlap_review.csv").open("w", newline="", encoding="utf-8") as f:
            import csv
            writer=csv.DictWriter(f,fieldnames=["id","overlap_ratio","review"]);writer.writeheader();writer.writerows(overlaps)
    cache_file, partial_file = outdir / "features.pt", outdir / "partial.pt"

    # Tokenizer/config metadata is small; do not load the 14B backbone just to
    # discover that a complete compatible embedding cache already exists.
    tokenizer = load_tokenizer(model_id=model_id, local_files_only=args.local_files_only)
    resolved_revision = (getattr(tokenizer, "init_kwargs", {}) or {}).get("_commit_hash") or "main"
    metadata = cache_metadata(tokenizer, args.max_length, full_fp, preprocessing=config,
        model_id=model_id, revision=resolved_revision, dtype=dtype, pooling=args.pooling,
        normalization=args.normalize_embeddings, codebook_text=codebook,
        metadata_config={"groups": args.metadata_groups, "mode": args.codebook_mode})
    if cache_file.exists():
        saved = torch.load(cache_file, map_location="cpu", weights_only=False)
        if saved.get("metadata") != metadata:
            raise ValueError(f"Incompatible feature cache: {cache_file}")
        print(f"Compatible cache already exists: {cache_file}")
        return cache_file
    completed = {}
    if args.resume and partial_file.exists():
        saved = torch.load(partial_file, map_location="cpu", weights_only=False)
        if saved.get("metadata") != metadata:
            raise ValueError("Partial extraction cache metadata mismatch; refusing resume")
        completed = saved.get("features", {})
        print(f"Resume: {len(completed)}/{len(rows)} cached embeddings")
    missing = [i for i, row in enumerate(rows) if str(i) not in completed]
    truncated = count_truncated(tokenizer, formatted, args.max_length)
    token_lengths = [len(tokenizer(text, add_special_tokens=True, truncation=False,
                                   return_attention_mask=False)["input_ids"]) for text in formatted]
    semantic_fields = {
        "geotemporal": ("country", "created_at", "timestamp"),
        "author": ("bio", "author_verified"),
        "quoted": ("quoted_text", "quoted_translation"),
        "quoted_author": ("quoted_author",),
        "conversation_media": ("is_reply", "parent_text", "reply_context", "media_type", "photo_count"),
    }
    metadata_coverage = {
        group: {field: {"available": sum(bool(str(row.get(field) or "").strip()) for row in rows),
                        "total": len(rows)} for field in semantic_fields[group]}
        for group in args.metadata_groups if group in semantic_fields
    }
    print(f"Posts exceeding {args.max_length} tokens: {truncated}/{len(rows)}")
    backbone = load_backbone(dtype=dtype, local_files_only=args.local_files_only,
                             model_id=model_id, revision=resolved_revision)
    model = JevModel(backbone, labels=labels, pooling_strategy=args.pooling,
                     normalize_embeddings=args.normalize_embeddings,
                     model_id=model_id, revision=resolved_revision).to(device)
    started = time.perf_counter()
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
    model.eval()
    for start in range(0, len(missing), args.batch_size):
        indexes = missing[start:start + args.batch_size]
        ids, mask = encode(tokenizer, [formatted[i] for i in indexes], device, args.max_length)
        with torch.inference_mode(): vectors = model.extract_features(ids, mask).cpu()
        for i, vector in zip(indexes, vectors): completed[str(i)] = vector
        tmp = partial_file.with_suffix(".tmp")
        torch.save({"metadata": metadata, "features": completed}, tmp)
        os.replace(tmp, partial_file)
        print(f"extracted {min(start + len(indexes), len(missing))}/{len(missing)} pending posts")
    feature_matrix = torch.stack([completed[str(i)] for i in range(len(rows))])
    payload = {"metadata": metadata, "ids": [str(r["id"]) for r in rows],
               "labels": [r["label"] for r in rows], "class_labels": list(labels), "features": feature_matrix,
               "rows": rows, "language_selection": [s.as_dict() for s in selections],
               "input_config": {**config, "codebook_text": codebook, "short_instruction": instruction}}
    tmp = cache_file.with_suffix(".tmp"); torch.save(payload, tmp); os.replace(tmp, cache_file)
    if partial_file.exists(): partial_file.unlink()
    runtime = time.perf_counter() - started
    report = {"backbone": model_id, "dtype": str(dtype), "device": str(device),
              "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "runtime_seconds": runtime, "posts_per_second": len(rows) / max(runtime, 1e-9),
              "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
              "python": platform.python_version(), "torch": torch.__version__,
              "transformers": __import__("transformers").__version__, "cache": str(cache_file),
              "truncated_posts": truncated, "language_selection_counts": selection_report(selections),
              "formatted_token_lengths": {"min": min(token_lengths, default=0),
                  "median": float(__import__("numpy").median(token_lengths)) if token_lengths else 0.0,
                  "p95": float(__import__("numpy").percentile(token_lengths, 95)) if token_lengths else 0.0,
                  "max": max(token_lengths, default=0)},
              "semantic_metadata_coverage": metadata_coverage,
              "possible_codebook_overlap_count": len(overlaps)}
    (outdir / "extraction_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    del model
    if device.type == "cuda": torch.cuda.empty_cache()
    return cache_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="development CSV only; never pass blind test")
    p.add_argument("--cache-root", default="cache")
    p.add_argument("--backbone", choices=["1.5b", "14b"], default="14b")
    p.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    p.add_argument("--device", choices=["cuda", "cpu", "mps"], default="cuda")
    p.add_argument("--batch-size", type=int, default=2); p.add_argument("--max-length", type=int, default=192)
    p.add_argument("--resume", action="store_true"); p.add_argument("--binary-only", action="store_true")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--labels", default=None)
    p.add_argument("--pooling", choices=["last_non_padding_token", "mean"], default="last_non_padding_token")
    p.add_argument("--normalize-embeddings", action="store_true")
    p.add_argument("--codebook-mode", choices=["text_only", "short_task", "full_codebook"], default="text_only")
    p.add_argument("--codebook", default=None); p.add_argument("--short-instruction-file", default=None)
    p.add_argument("--metadata-groups", nargs="*", choices=["geotemporal", "author", "quoted", "quoted_author", "conversation_media"], default=[])
    extract(p.parse_args())


if __name__ == "__main__": main()
