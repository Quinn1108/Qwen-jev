"""Frozen Qwen feature extractor and a small climate classification head."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

MODEL_IDS = {
    "1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "14b": "Qwen/Qwen2.5-14B-Instruct",
}
MODEL_ID = os.environ.get("QWEN_MODEL_ID", MODEL_IDS["1.5b"])
MODEL_REVISION = "main"
CACHE_DIR = None
LABELS = ("non-climate", "climate", "not sufficient context to determine")
MAX_LENGTH = 192
ROOT = Path(__file__).resolve().parent
def model_slug(model_id=MODEL_ID):
    return "qwen2.5-14b" if "14B" in model_id else "qwen2.5-1.5b"


HEAD_PATH = ROOT / "artifacts" / model_slug() / "climate_head.pt"
POOLING = "last_non_padding_token"


def hub_kwargs():
    return {"cache_dir": CACHE_DIR} if CACHE_DIR else {}


def resolve_dtype(name, device):
    choices = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    if name == "auto":
        if device.type == "cuda":
            # Never silently allocate a 14B CUDA backbone in FP32. Prefer BF16
            # when supported and otherwise use FP16; HPC wrappers require an
            # explicit dtype so this fallback is only for non-HPC convenience.
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32
    if name not in choices:
        raise ValueError(f"Unsupported dtype {name}; choose auto, bf16, fp16, or fp32")
    if name == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("Selected CUDA device does not report BF16 support")
    if device.type == "cpu" and name in {"bf16", "fp16"}:
        raise ValueError("Use fp32 on CPU for compatibility")
    return choices[name]


def load_tokenizer(model_id=MODEL_ID, revision=MODEL_REVISION, local_files_only=False):
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=local_files_only, **hub_kwargs())
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_backbone(dtype=torch.float32, local_files_only=False, model_id=MODEL_ID, revision=MODEL_REVISION):
    config = AutoConfig.from_pretrained(
        model_id, revision=revision, local_files_only=local_files_only, **hub_kwargs()
    )
    if hasattr(config, "sliding_window"):
        config.sliding_window = None
    if hasattr(config, "use_cache"):
        config.use_cache = False
    backbone = AutoModel.from_pretrained(
        model_id, revision=revision, config=config, torch_dtype=dtype,
        local_files_only=local_files_only, low_cpu_mem_usage=True, **hub_kwargs()
    )
    backbone.eval()
    return backbone


class JevModel(nn.Module):
    """Frozen backbone with a trainable two-logit linear head."""
    def __init__(self, backbone, labels=LABELS, pooling_strategy=POOLING,
                 normalize_embeddings=False, model_id=MODEL_ID, revision=MODEL_REVISION):
        super().__init__()
        self.backbone = backbone
        self.labels = tuple(labels)
        self.pooling_strategy = pooling_strategy
        self.normalize_embeddings = normalize_embeddings
        self.backbone_id = model_id
        # Prefer the immutable Hub commit hash resolved by Transformers when present.
        self.backbone_revision = getattr(backbone.config, "_commit_hash", None) or revision
        self.input_config = {}
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        hidden_size = getattr(backbone.config, "hidden_size", None)
        if hidden_size is None:
            hidden_size = getattr(backbone.config, "d_model", None)
        if hidden_size is None:
            raise ValueError("Backbone config must expose hidden_size or d_model")
        self.score = nn.Linear(hidden_size, len(self.labels))

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def extract_features(self, input_ids, attention_mask):
        """Return deterministic float32 last-real-token embeddings."""
        self.backbone.eval()
        with torch.no_grad():
            outputs = self.backbone(
                input_ids=input_ids, attention_mask=attention_mask,
                use_cache=False, return_dict=True,
            )
            hidden = outputs.last_hidden_state
            mask = attention_mask.to(hidden.dtype).unsqueeze(-1)
            if self.pooling_strategy in ("last", "last_non_padding_token"):
                positions = torch.arange(attention_mask.size(1), device=attention_mask.device)
                positions = positions.unsqueeze(0).expand_as(attention_mask)
                last_positions = positions.masked_fill(attention_mask == 0, -1).max(dim=1).values.clamp(min=0)
                rows = torch.arange(hidden.size(0), device=hidden.device)
                pooled = hidden[rows, last_positions]
            elif self.pooling_strategy == "mean":
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            else:
                raise ValueError(f"Unsupported pooling strategy {self.pooling_strategy}")
            pooled = pooled.float()
            return nn.functional.normalize(pooled, p=2, dim=-1) if self.normalize_embeddings else pooled

    def classify_features(self, features):
        return self.score(features.float())

    def forward(self, input_ids, attention_mask):
        return self.classify_features(self.extract_features(input_ids, attention_mask))


def build_jev(device, dtype=None, local_files_only=False, labels=LABELS, model_id=MODEL_ID,
              revision=MODEL_REVISION, pooling_strategy=POOLING, normalize_embeddings=False):
    if dtype is None:
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tokenizer = load_tokenizer(model_id=model_id, revision=revision, local_files_only=local_files_only)
    backbone = load_backbone(dtype=dtype, local_files_only=local_files_only, model_id=model_id, revision=revision)
    model = JevModel(backbone, labels=labels, pooling_strategy=pooling_strategy,
                     normalize_embeddings=normalize_embeddings, model_id=model_id, revision=revision).to(device)
    return tokenizer, model


def encode(tokenizer, texts, device, max_length=MAX_LENGTH):
    marker = "Primary social media post:\n"
    sequences = []
    for text in texts:
        if marker not in text:
            encoded = tokenizer(text, truncation=True, max_length=max_length,
                                add_special_tokens=True, return_attention_mask=False)
            sequences.append(encoded["input_ids"])
            continue
        prefix, primary = text.rsplit(marker, 1)
        prefix_ids = tokenizer(prefix, add_special_tokens=False, return_attention_mask=False)["input_ids"] if prefix else []
        header_ids = tokenizer(marker, add_special_tokens=False, return_attention_mask=False)["input_ids"]
        primary_ids = tokenizer(primary, add_special_tokens=False, return_attention_mask=False)["input_ids"]
        specials = tokenizer.num_special_tokens_to_add(pair=False) if hasattr(tokenizer, "num_special_tokens_to_add") else 2
        available = max_length - specials
        if available <= 0: raise ValueError("max_length is too small for the tokenizer's special tokens")
        if len(header_ids) + len(primary_ids) > available:
            # Preserve the post body first. The prompt marker is only retained if space allows.
            keep_header = min(len(header_ids), max(0, available // 32))
            body_budget = available - keep_header
            sequence = header_ids[:keep_header] + primary_ids[:body_budget]
        else:
            context_budget = max(0, available - len(header_ids) - len(primary_ids))
            sequence = prefix_ids[:context_budget] + header_ids + primary_ids
        if hasattr(tokenizer, "build_inputs_with_special_tokens"):
            sequence = tokenizer.build_inputs_with_special_tokens(sequence)
        sequences.append(sequence)
    encoded = tokenizer.pad([{"input_ids": ids} for ids in sequences], padding=True, return_tensors="pt")
    return encoded["input_ids"].to(device), encoded["attention_mask"].to(device)


def count_truncated(tokenizer, texts, max_length):
    counts = tokenizer(list(texts), padding=False, truncation=False, add_special_tokens=True)["input_ids"]
    return sum(len(ids) > max_length for ids in counts)


def predict(model, tokenizer, texts, batch_size=32, max_length=MAX_LENGTH):
    if not texts:
        return []
    device = model.score.weight.device
    results = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            ids, mask = encode(tokenizer, texts[start:start + batch_size], device, max_length)
            probs = model(ids, mask).softmax(dim=-1)
            conf, indices = probs.max(dim=-1)
            for p, c, i in zip(probs.cpu(), conf.cpu(), indices.cpu()):
                label_to_probability = {label: float(p[j]) for j, label in enumerate(model.labels)}
                results.append({
                    "predicted_label": model.labels[int(i)],
                    "confidence": float(c),
                    "climate_probability": label_to_probability.get("climate", 0.0),
                    "non_climate_probability": label_to_probability.get("non-climate", 0.0),
                    "not_sufficient_context_probability": label_to_probability.get(
                        "not sufficient context to determine", 0.0
                    ),
                })
    return results


def cache_metadata(tokenizer, max_length, dataset_fingerprint, preprocessing="identity", *, model_id=MODEL_ID,
                   revision=MODEL_REVISION, dtype=None, pooling=POOLING, normalization=False,
                   codebook_text=None, metadata_config=None):
    tok_cfg = {
        "name_or_path": getattr(tokenizer, "name_or_path", MODEL_ID),
        "padding_side": tokenizer.padding_side,
        "pad_token_id": tokenizer.pad_token_id,
        "truncation_side": tokenizer.truncation_side,
    }
    return {
        "backbone_checkpoint": model_id, "backbone_revision": revision,
        "model_dtype": str(dtype) if dtype is not None else None,
        "transformers_version": __import__("transformers").__version__,
        "tokenizer_configuration": tok_cfg, "max_token_length": max_length,
        "tokenizers_version": __import__("tokenizers").__version__,
        "pooling_strategy": pooling, "normalization": normalization,
        "dataset_content_fingerprint": dataset_fingerprint,
        "codebook_fingerprint": hashlib.sha256((codebook_text or "").encode("utf-8")).hexdigest(),
        "semantic_metadata_config": metadata_config or {},
        "input_preprocessing": preprocessing,
    }


def fingerprint_texts(texts):
    payload = json.dumps(list(texts), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def save_head(model, path=HEAD_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"labels": list(getattr(model, "labels", LABELS)),
                "backbone_id": getattr(model, "backbone_id", MODEL_ID),
                "backbone_revision": getattr(model, "backbone_revision", MODEL_REVISION),
                "input_config": getattr(model, "input_config", {}),
                "state_dict": model.score.state_dict()}, path)


def read_head_metadata(path):
    """Read checkpoint settings before loading a backbone for inference."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing classification head: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "state_dict" not in checkpoint or "backbone_id" not in checkpoint:
        raise ValueError("Legacy head checkpoint lacks backbone/label metadata; retrain before inference")
    return {key: checkpoint.get(key) for key in
            ("labels", "backbone_id", "backbone_revision", "input_config")}


def load_head(model, path=HEAD_PATH):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing classification head: {path}")
    checkpoint = torch.load(path, map_location=model.score.weight.device, weights_only=True)
    if "state_dict" in checkpoint:
        if "backbone_id" not in checkpoint:
            raise ValueError("Head checkpoint does not record its backbone; retrain or explicitly migrate it before use")
        checkpoint_backbone = checkpoint["backbone_id"]
        if checkpoint_backbone != model.backbone_id:
            raise ValueError(f"Head expects {checkpoint_backbone}, model is {model.backbone_id}; refusing incompatible weights")
        checkpoint_revision = checkpoint.get("backbone_revision")
        if checkpoint_revision and checkpoint_revision != model.backbone_revision:
            raise ValueError(f"Head expects backbone revision {checkpoint_revision}, model is {model.backbone_revision}")
        labels = tuple(checkpoint["labels"])
        state = checkpoint["state_dict"]
        if labels != model.labels:
            model.labels = labels
            model.score = nn.Linear(model.score.in_features, len(labels)).to(
                device=model.score.weight.device, dtype=model.score.weight.dtype
            )
    else:
        raise ValueError("Legacy head checkpoint has no label/backbone metadata; refusing unsafe reuse")
    model.score.load_state_dict(state)
    model.input_config = checkpoint.get("input_config", {})
    return model
