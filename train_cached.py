"""HPC stage B: train linear classifiers from cached frozen embeddings on CPU."""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.model_selection import ParameterGrid

from features import (CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_structured_preprocessor,
                      materialize_structured_rows)
from model import LABELS, model_slug
from train import split_rows


def load_cache(path):
    cache = torch.load(path, map_location="cpu", weights_only=False)
    required = {"metadata", "ids", "labels", "features", "rows"}
    missing = required - set(cache)
    if missing: raise ValueError(f"Feature cache missing fields: {sorted(missing)}")
    if len(cache["ids"]) != len(cache["rows"]) or cache["features"].shape[0] != len(cache["rows"]):
        raise ValueError("Feature cache row/id/embedding dimensions do not match")
    return cache


def metrics(y_true, y_pred, label_count):
    return {"n": int(len(y_true)), "correct": int((np.asarray(y_true) == np.asarray(y_pred)).sum()),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, labels=list(range(label_count)), average="macro", zero_division=0)),
            "climate_precision": float(precision_score(y_true, y_pred, labels=[1], average="macro", zero_division=0)),
            "climate_recall": float(recall_score(y_true, y_pred, labels=[1], average="macro", zero_division=0)),
            "cohen_kappa": float(cohen_kappa_score(y_true, y_pred, labels=list(range(label_count)))),
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(label_count))).tolist()}


def run(args):
    cache = load_cache(args.cache)
    rows = cache["rows"]
    if args.binary_only:
        keep = [i for i, row in enumerate(rows) if row["label"] in {"non-climate", "climate"}]
        rows = [rows[i] for i in keep]
        vectors = cache["features"][keep].float().numpy()
        labels = ("non-climate", "climate")
    else:
        vectors = cache["features"].float().numpy()
        labels = tuple(cache.get("class_labels", LABELS))
    y = np.asarray([labels.index(r["label"]) for r in rows], dtype=np.int64)
    splits = split_rows(rows, args.seed)
    id_index = {str(row["id"]): i for i, row in enumerate(rows)}
    train_idx = np.asarray([id_index[str(r["id"])] for r in splits["train"]])
    val_idx = np.asarray([id_index[str(r["id"])] for r in splits["validation"]])
    # Metadata transforms are fitted on training rows only, then applied to validation.
    structured_train = structured_val = None
    numeric = tuple(args.numeric_features)
    categorical = tuple(args.categorical_features)
    preprocessor = None
    if numeric or categorical:
        preprocessor = build_structured_preprocessor(numeric, categorical)
        structured_rows = materialize_structured_rows(rows)
        try:
            import pandas as pd
        except ImportError as exc:
            raise RuntimeError("pandas is required when structured metadata features are enabled") from exc
        frame = pd.DataFrame(structured_rows)
        preprocessor.fit(frame.iloc[train_idx])
        structured_train = preprocessor.transform(frame.iloc[train_idx]).astype(np.float32)
        structured_val = preprocessor.transform(frame.iloc[val_idx]).astype(np.float32)
    x_train = vectors[train_idx]
    x_val = vectors[val_idx]
    if structured_train is not None:
        x_train = np.concatenate([x_train, structured_train], axis=1)
        x_val = np.concatenate([x_val, structured_val], axis=1)
    y_train, y_val = y[train_idx], y[val_idx]
    model_label_count = len(labels)
    output_dir = Path(args.output_dir) / model_slug(cache["metadata"].get("backbone_checkpoint", "qwen2.5-1.5b"))
    output_dir.mkdir(parents=True, exist_ok=True)
    expected_outputs = [output_dir / "development_metrics.json"]
    if args.classifier in {"torch", "both"}:
        expected_outputs.extend([output_dir / "torch_linear.pt", output_dir / "torch_validation_predictions.csv"])
    if args.classifier in {"logistic", "both"}:
        expected_outputs.extend([output_dir / "logistic_pipeline.joblib", output_dir / "logistic_validation_predictions.csv"])
    if preprocessor is not None and args.classifier in {"torch", "both"}:
        expected_outputs.append(output_dir / "structured_preprocessor.joblib")
    if not getattr(args, "overwrite", False) and any(path.exists() for path in expected_outputs):
        raise FileExistsError("Refusing to overwrite cached-training artifacts; choose a fresh --output-dir or pass --overwrite")
    summary = {"cache": str(args.cache), "backbone": cache["metadata"].get("backbone_checkpoint"),
               "labels": list(labels), "seed": args.seed, "classifier": args.classifier,
               "structured_numeric": list(numeric), "structured_categorical": list(categorical),
               "train_n": len(train_idx), "validation_n": len(val_idx), "test_data_used": False,
               "train_accuracy": None, "validation_accuracy": None}

    if args.classifier in {"torch", "both"}:
        torch.manual_seed(args.seed); random.seed(args.seed)
        xtr = torch.tensor(x_train, dtype=torch.float32); xva = torch.tensor(x_val, dtype=torch.float32)
        ytr = torch.tensor(y_train, dtype=torch.long)
        head = torch.nn.Linear(xtr.shape[1], model_label_count)
        weights = None
        if args.class_weight == "balanced":
            counts = torch.bincount(ytr, minlength=model_label_count).float()
            weights = (len(ytr) / (model_label_count * counts.clamp_min(1)))
        loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        best_acc, best_state, stale = -1.0, None, 0
        for epoch in range(args.epochs):
            order = torch.randperm(len(xtr)); head.train()
            for start in range(0, len(order), args.batch_size):
                idx = order[start:start + args.batch_size]
                loss = loss_fn(head(xtr[idx]), ytr[idx])
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            head.eval()
            with torch.no_grad():
                val_pred = head(xva).argmax(-1).numpy()
                train_pred = head(xtr).argmax(-1).numpy()
            val_acc = accuracy_score(y_val, val_pred)
            print(f"torch epoch {epoch+1} train_acc={accuracy_score(y_train, train_pred):.4f} val_acc={val_acc:.4f}")
            if val_acc > best_acc:
                best_acc, stale = val_acc, 0
                best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
            else:
                stale += 1
                if args.patience and stale >= args.patience: break
        head.load_state_dict(best_state); head.eval()
        with torch.no_grad():
            yhat = head(xva).argmax(-1).numpy(); train_hat = head(xtr).argmax(-1).numpy()
        summary["train_accuracy"] = float(accuracy_score(y_train, train_hat))
        summary["validation_accuracy"] = float(accuracy_score(y_val, yhat))
        summary["validation_metrics"] = metrics(y_val, yhat, model_label_count)
        artifact = {"labels": list(labels), "backbone_checkpoint": summary["backbone"],
                    "feature_metadata": cache["metadata"], "input_config": cache.get("input_config", {}),
                    "structured_numeric": list(numeric), "structured_categorical": list(categorical),
                    "head_state": head.state_dict(), "input_dim": int(xtr.shape[1]),
                    "feature_cache": str(args.cache)}
        torch.save(artifact, output_dir / "torch_linear.pt")
        if preprocessor is not None:
            import joblib; joblib.dump(preprocessor, output_dir / "structured_preprocessor.joblib")
        write_predictions(splits["validation"], y_val, yhat, labels, output_dir / "torch_validation_predictions.csv")

    if args.classifier in {"logistic", "both"}:
        best = None
        for params in ParameterGrid({"C": [0.01, 0.1, 1.0, 10.0]}):
            clf = LogisticRegression(C=params["C"], max_iter=2000, class_weight=args.class_weight or None,
                                     random_state=args.seed)
            clf.fit(x_train, y_train)
            pred = clf.predict(x_val)
            candidate = (accuracy_score(y_val, pred), params["C"], clf)
            if best is None or candidate[0] > best[0]: best = candidate
        _, best_c, clf = best
        val_hat, train_hat = clf.predict(x_val), clf.predict(x_train)
        summary["logistic_best_C"] = best_c
        summary["logistic_train_accuracy"] = float(accuracy_score(y_train, train_hat))
        summary["logistic_validation_metrics"] = metrics(y_val, val_hat, model_label_count)
        import joblib
        joblib.dump({"classifier": clf, "preprocessor": preprocessor, "labels": list(labels),
                     "backbone_checkpoint": summary["backbone"], "feature_metadata": cache["metadata"],
                     "input_config": cache.get("input_config", {}),
                     "input_dim": int(x_train.shape[1]), "numeric_features": list(numeric),
                     "categorical_features": list(categorical)}, output_dir / "logistic_pipeline.joblib")
        write_predictions(splits["validation"], y_val, val_hat, labels, output_dir / "logistic_validation_predictions.csv")
    (output_dir / "development_metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def write_predictions(rows, truth, prediction, labels, path):
    fields = list(dict.fromkeys([k for row in rows for k in row] + ["ground_truth", "predicted_label", "fold"]))
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for row, y, pred in zip(rows, truth, prediction):
            writer.writerow({"id": row["id"], "ground_truth": labels[int(y)],
                             "predicted_label": labels[int(pred)], "fold": "validation"})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True); p.add_argument("--output-dir", default="artifacts")
    p.add_argument("--classifier", choices=["torch", "logistic", "both"], default="both")
    p.add_argument("--binary-only", action="store_true"); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=100); p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--weight-decay", type=float, default=1e-3); p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--patience", type=int, default=15); p.add_argument("--class-weight", choices=["balanced"], default=None)
    p.add_argument("--numeric-features", nargs="*", default=[])
    p.add_argument("--categorical-features", nargs="*", default=[])
    p.add_argument("--overwrite", action="store_true")
    run(p.parse_args())


if __name__ == "__main__": main()
