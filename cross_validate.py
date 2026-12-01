"""Exploratory deterministic stratified cross-validation for the climate head."""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold

from model import HEAD_PATH, LABELS, MAX_LENGTH, build_jev, encode, save_head
from train import DEFAULT_DATA, read_rows, prepare_dataset, model_input


def run_cv(rows, device, folds=5, epochs=20, learning_rate=1e-3, batch_size=8,
           max_length=MAX_LENGTH, seed=0, cache_dir=None, labels=LABELS):
    y = np.array([labels.index(r["label"]) for r in rows])
    counts = np.bincount(y, minlength=len(labels))
    if counts.min() < folds:
        raise ValueError(f"Cannot run {folds}-fold stratified CV; class counts are {counts.tolist()}")
    # Exact and normalized near duplicates are grouped to prevent cross-fold leakage.
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    texts = [model_input(r) for r in rows]
    groups = list(range(len(rows)))
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=1).fit_transform(texts)
    sim = cosine_similarity(vec, dense_output=False)
    parent = list(range(len(rows)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    coo = sim.tocoo()
    for a, b, value in zip(coo.row, coo.col, coo.data):
        if a < b and value >= 0.95:
            ra, rb = find(a), find(b)
            if ra != rb: parent[rb] = ra
    groups = np.array([find(i) for i in range(len(rows))])
    duplicates = len(set(groups.tolist())) < len(rows)
    if duplicates:
        # StratifiedGroupKFold is used when near-duplicate groups exist.
        from sklearn.model_selection import StratifiedGroupKFold
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
        try:
            splits = list(splitter.split(np.zeros(len(rows)), y, groups))
        except ValueError as exc:
            raise ValueError(f"Grouped {folds}-fold CV is infeasible for these duplicate groups: {exc}") from exc
        for _, val_idx in splits:
            if len(np.unique(y[val_idx])) < len(labels):
                raise ValueError("Grouped split produced a validation fold missing a class; revise folds/groups")
    else:
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        splits = list(splitter.split(np.zeros(len(rows)), y))

    tokenizer, base_model = build_jev(device, labels=labels)
    # Frozen features are independent of labels/folds; compute once and optionally cache.
    from model import cache_metadata, fingerprint_texts
    fingerprint = fingerprint_texts(texts)
    metadata = cache_metadata(tokenizer, max_length, fingerprint)
    cache_file = Path(cache_dir or (Path(__file__).parent / "cache")) / f"features-{fingerprint[:16]}.pt"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    features = None
    meta_file = cache_file.with_suffix(".json")
    if cache_file.exists() and meta_file.exists():
        try:
            if json.loads(meta_file.read_text()) == metadata:
                features = torch.load(cache_file, map_location="cpu", weights_only=True)
        except (OSError, json.JSONDecodeError, RuntimeError):
            features = None
    if features is None:
        chunks = []
        base_model.eval()
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                ids, mask = encode(tokenizer, texts[start:start+batch_size], device, max_length)
                chunks.append(base_model.extract_features(ids, mask).cpu())
        features = torch.cat(chunks)
        torch.save(features, cache_file)
        meta_file.write_text(json.dumps(metadata, indent=2))
    features = features.to(device)

    all_predictions = [None] * len(rows)
    fold_metrics = []
    for fold, (train_idx, val_idx) in enumerate(splits, start=1):
        torch.manual_seed(seed + fold); random.seed(seed + fold)
        head = torch.nn.Linear(features.shape[1], len(labels)).to(device)
        optimizer = torch.optim.AdamW(head.parameters(), lr=learning_rate)
        criterion = torch.nn.CrossEntropyLoss()
        train_targets = torch.as_tensor(y[train_idx], device=device)
        for epoch in range(epochs):
            order = np.random.default_rng(seed + fold * 1000 + epoch).permutation(train_idx)
            head.train()
            for start in range(0, len(order), batch_size):
                idx = order[start:start+batch_size]
                logits = head(features[idx]); loss = criterion(logits, torch.as_tensor(y[idx], device=device))
                optimizer.zero_grad(); loss.backward(); optimizer.step()
        head.eval()
        with torch.no_grad():
            train_pred = head(features[train_idx]).argmax(-1).cpu().numpy()
            probs = head(features[val_idx]).softmax(-1).cpu().numpy()
        pred = probs.argmax(axis=1)
        for idx, p in zip(val_idx, probs):
            label_probs = {label: float(p[j]) for j, label in enumerate(labels)}
            all_predictions[idx] = (
                int(p.argmax()), label_probs.get("climate", 0.0),
                label_probs.get("non-climate", 0.0),
                label_probs.get("not sufficient context to determine", 0.0), fold,
            )
        fold_metrics.append({
            "fold": fold, "training_accuracy": float(accuracy_score(y[train_idx], train_pred)),
            "validation_accuracy": float(accuracy_score(y[val_idx], pred)),
            "climate_precision": float(precision_score(y[val_idx], pred, labels=[labels.index("climate")], average="macro", zero_division=0)),
            "climate_recall": float(recall_score(y[val_idx], pred, labels=[labels.index("climate")], average="macro", zero_division=0)),
            "macro_f1": float(f1_score(y[val_idx], pred, labels=list(range(len(labels))), average="macro", zero_division=0)),
            "cohen_kappa": float(cohen_kappa_score(y[val_idx], pred)),
            "confusion_matrix": confusion_matrix(y[val_idx], pred, labels=list(range(len(labels)))).tolist(),
        })
        save_head(type("HeadModel", (), {"score": head, "labels": labels})(), HEAD_PATH.parent / f"climate_head_fold_{fold}.pt")
    metric_names = [k for k in fold_metrics[0] if k not in ("fold", "confusion_matrix")]
    summary = {k: {"mean": float(np.mean([m[k] for m in fold_metrics])),
                   "std": float(np.std([m[k] for m in fold_metrics], ddof=1))} for k in metric_names}
    out = Path(__file__).parent / "results"; out.mkdir(parents=True, exist_ok=True)
    (out / "cv_metrics.json").write_text(json.dumps({
        "interpretation": "Exploratory development results; not independent final test results.",
        "folds": fold_metrics, "summary": summary, "near_duplicate_grouping_used": duplicates,
    }, indent=2))
    with (out / "cv_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["post_id", "ground_truth", "predicted_label", "confidence", "climate_probability", "non_climate_probability", "not_sufficient_context_probability", "fold"])
        writer.writeheader()
        for row, result in zip(rows, all_predictions):
            pred, climate_p, non_climate_p, insufficient_p, fold = result
            writer.writerow({"post_id": row["id"], "ground_truth": row["label"],
                             "predicted_label": labels[pred], "confidence": max(climate_p, non_climate_p, insufficient_p),
                             "climate_probability": climate_p,
                             "non_climate_probability": non_climate_p,
                             "not_sufficient_context_probability": insufficient_p, "fold": fold})
    print(json.dumps(summary, indent=2))
    return fold_metrics, summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default=str(DEFAULT_DATA)); p.add_argument("--prepare-metadata-csv", action="store_true")
    p.add_argument("--binary-only", action="store_true")
    p.add_argument("--folds", type=int, default=5); p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-length", type=int, default=MAX_LENGTH); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache-dir", default=None); a = p.parse_args()
    rows = prepare_dataset(a.data) if a.prepare_metadata_csv else read_rows(a.data)
    if a.binary_only:
        rows = [r for r in rows if r["label"] != "not sufficient context to determine"]
        labels = ("non-climate", "climate")
    else:
        labels = LABELS
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    run_cv(rows, device, a.folds, a.epochs, a.lr, a.batch_size, a.max_length, a.seed, a.cache_dir, labels)


if __name__ == "__main__": main()
