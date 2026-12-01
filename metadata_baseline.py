"""Development-only metadata logistic baseline; identifiers are excluded by design."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from features import (CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_structured_preprocessor,
                      materialize_structured_rows)
from model import LABELS
from train import read_rows, split_rows


def run(data, out, seed=0, numeric=(), categorical=()):
    rows = read_rows(data)
    rows = [r for r in rows if r["label"] in {"non-climate", "climate"}]
    split = split_rows(rows, seed)
    all_rows = materialize_structured_rows(rows)
    frame = pd.DataFrame(all_rows)
    index = {str(r["id"]): i for i, r in enumerate(rows)}
    tr = np.asarray([index[str(r["id"])] for r in split["train"]])
    va = np.asarray([index[str(r["id"])] for r in split["validation"]])
    prep = build_structured_preprocessor(numeric, categorical)
    prep.fit(frame.iloc[tr])
    xtr, xva = prep.transform(frame.iloc[tr]), prep.transform(frame.iloc[va])
    label_order = ("non-climate", "climate")
    ytr = np.asarray([label_order.index(rows[i]["label"]) for i in tr])
    yva = np.asarray([label_order.index(rows[i]["label"]) for i in va])
    best = None
    for c in (0.01, 0.1, 1.0, 10.0):
        model = LogisticRegression(C=c, max_iter=2000, class_weight="balanced", random_state=seed)
        model.fit(xtr, ytr); pred = model.predict(xva)
        candidate = (accuracy_score(yva, pred), c, model)
        if best is None or candidate[0] > best[0]: best = candidate
    _, c, model = best; pred = model.predict(xva)
    result = {"interpretation": "development-only metadata diagnostic; not semantic performance",
              "features_numeric": list(numeric), "features_categorical": list(categorical),
              "train_n": int(len(tr)), "validation_n": int(len(va)), "best_C": c,
              "train_accuracy": float(accuracy_score(ytr, model.predict(xtr))),
              "validation_accuracy": float(accuracy_score(yva, pred)),
              "validation_balanced_accuracy": float(balanced_accuracy_score(yva, pred)),
              "validation_macro_f1": float(f1_score(yva, pred, average="macro", zero_division=0)),
              "identifiers_excluded": True, "test_data_used": False}
    output = Path(out); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True); p.add_argument("--output", default="results/metadata_baseline.json")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--numeric", nargs="*", default=[])
    p.add_argument("--categorical", nargs="*", default=[])
    a = p.parse_args(); run(a.data, a.output, a.seed, a.numeric, a.categorical)


if __name__ == "__main__": main()
