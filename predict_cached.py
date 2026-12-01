"""Raw-post inference for classifiers trained from the Stage A embedding cache."""
import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from features import format_post, materialize_structured_rows, select_primary_text
from model import MODEL_IDS, build_jev, encode, predict, resolve_dtype
from predict_posts import read_posts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True); p.add_argument("--output", required=True)
    p.add_argument("--artifact", required=True, help="torch_linear.pt or logistic_pipeline.joblib")
    p.add_argument("--batch-size", type=int, default=8); p.add_argument("--device", choices=["auto", "cuda", "cpu", "mps"], default="auto")
    p.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--climate-threshold", type=float, default=0.5,
                   help="climate cutoff for binary heads; scores are uncalibrated")
    args = p.parse_args()
    artifact_path = Path(args.artifact)
    if artifact_path.suffix == ".joblib":
        import joblib
        payload = joblib.load(artifact_path)
        classifier = payload["classifier"]
        structured = payload.get("preprocessor")
        torch_head = None
    else:
        payload = torch.load(artifact_path, map_location="cpu", weights_only=False)
        torch_head = torch.nn.Linear(payload["input_dim"] - 0, len(payload["labels"]))
        # Metadata feature width is appended at inference; the cached artifact stores total input width.
        torch_head.load_state_dict(payload["head_state"])
        classifier = None
        preprocessor_path = artifact_path.parent / "structured_preprocessor.joblib"
        structured = None
        if payload.get("structured_numeric") or payload.get("structured_categorical"):
            import joblib
            structured = joblib.load(preprocessor_path)
    columns, rows = read_posts(args.input)
    input_config = payload.get("input_config", {})
    labels = tuple(payload["labels"])
    selections = [select_primary_text(row) for row in rows]
    formatted = [format_post(row, selection, codebook_mode=input_config.get("codebook_mode", "text_only"),
        codebook_text=input_config.get("codebook_text"), short_instruction=input_config.get("short_instruction"),
        metadata_groups=input_config.get("metadata_groups", [])) for row, selection in zip(rows, selections)]
    model_id = payload.get("backbone_checkpoint", MODEL_IDS["1.5b"])
    backbone_key = "14b" if "14B" in model_id else "1.5b"
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available(): raise SystemExit("CUDA requested but unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available(): raise SystemExit("MPS requested but unavailable")
    metadata = payload.get("feature_metadata", {})
    if args.dtype == "auto":
        stored_dtype = metadata.get("model_dtype", "")
        dtype_name = "bf16" if "bfloat16" in stored_dtype else "fp16" if "float16" in stored_dtype else "fp32" if "float32" in stored_dtype else "auto"
    else:
        dtype_name = args.dtype
    if device.type == "cpu" and dtype_name in {"bf16", "fp16"}:
        dtype_name = "fp32"
    tokenizer, model = build_jev(device, dtype=resolve_dtype(dtype_name, device), labels=labels,
        model_id=MODEL_IDS[backbone_key], pooling_strategy=input_config.get("pooling", "last_non_padding_token"),
        revision=metadata.get("backbone_revision", "main"), local_files_only=args.local_files_only,
        normalize_embeddings=input_config.get("normalized", False))
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            ids, mask = encode(tokenizer, formatted[start:start + args.batch_size], device,
                               input_config.get("max_length", 192))
            vectors.append(model.extract_features(ids, mask).cpu())
    x = torch.cat(vectors).numpy().astype(np.float32)
    if structured is not None:
        frame = pd.DataFrame(materialize_structured_rows(rows))
        x = np.concatenate([x, structured.transform(frame).astype(np.float32)], axis=1)
    if classifier is not None:
        probabilities = classifier.predict_proba(x)
        predicted = classifier.predict(x)
        classifier_labels = tuple(int(v) for v in classifier.classes_)
        # sklearn receives LabelEncoder indices; convert to the persisted label order.
        probs = np.zeros((len(rows), len(labels)), dtype=np.float32)
        for col, label in enumerate(classifier_labels): probs[:, label] = probabilities[:, col]
        if len(labels) == 2 and "climate" in labels:
            climate_index = labels.index("climate")
            predicted = np.where(probs[:, climate_index] >= args.climate_threshold,
                                 climate_index, 1 - climate_index)
    else:
        if x.shape[1] != torch_head.in_features:
            raise ValueError(f"Feature dimension mismatch: got {x.shape[1]}, expected {torch_head.in_features}")
        with torch.no_grad(): probs = torch_head(torch.from_numpy(x)).softmax(-1).numpy()
        predicted = probs.argmax(axis=1)
        if len(labels) == 2 and "climate" in labels:
            climate_index = labels.index("climate")
            predicted = np.where(probs[:, climate_index] >= args.climate_threshold,
                                 climate_index, 1 - climate_index)
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    output_columns = list(columns) + ["detected_language", "language_detection_confidence", "selected_text",
        "text_source", "translation_required", "translation_available", "text_selection_status",
        "ground_truth", "predicted_label", "confidence", "climate_score", "non_climate_score", "experiment_id",
        "backbone", "fold_id", "enabled_metadata_groups"]
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=output_columns); writer.writeheader()
        for row, selection, pvec, pred in zip(rows, selections, probs, predicted):
            merged = dict(row); merged.update(selection.as_dict())
            merged.update({"ground_truth": row.get("label", ""), "predicted_label": labels[int(pred)],
                "confidence": float(pvec[int(pred)]),
                "climate_score": float(pvec[labels.index("climate")]) if "climate" in labels else 0.0,
                "non_climate_score": float(pvec[labels.index("non-climate")]) if "non-climate" in labels else 0.0,
                "experiment_id": artifact_path.parent.name, "backbone": model_id,
                "fold_id": "inference", "enabled_metadata_groups": ",".join(input_config.get("metadata_groups", []))})
            writer.writerow({key: merged.get(key, "") for key in output_columns})
    print(f"Wrote {len(rows)} rows to {out}; scores are uncalibrated.")


if __name__ == "__main__": main()
