"""Nested development-only CV over cached frozen embeddings; never reads a blind test."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold

from features import (build_structured_preprocessor, materialize_structured_rows)
from model import LABELS, model_slug
from train_cached import load_cache


def groups_for(rows, use_account=True, threshold=0.95):
    n = len(rows); parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b):
        a, b = find(a), find(b)
        if a != b: parent[b] = a
    if use_account and any(str(r.get("account") or "").strip() for r in rows):
        first = {}
        for i, row in enumerate(rows):
            key = str(row.get("account") or "").strip()
            if key:
                if key in first: union(i, first[key])
                else: first[key] = i
    texts = [str(r.get("text") or "") for r in rows]
    try:
        matrix = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=1).fit_transform(texts)
        sims = cosine_similarity(matrix, dense_output=False).tocoo()
        for a, b, score in zip(sims.row, sims.col, sims.data):
            if a < b and score >= threshold: union(int(a), int(b))
    except ValueError:
        pass
    return np.asarray([find(i) for i in range(n)])


def feasible_splits(y, groups, requested, seed):
    labels, counts = np.unique(y, return_counts=True)
    max_folds = min(requested, int(counts.min()), len(np.unique(groups)))
    for n_splits in range(max_folds, 1, -1):
        try:
            if len(np.unique(groups)) < len(y):
                splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
                candidate = list(splitter.split(np.zeros(len(y)), y, groups))
            else:
                splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
                candidate = list(splitter.split(np.zeros(len(y)), y))
            if all(set(np.unique(y[va])) == set(labels) for _, va in candidate): return candidate
        except ValueError:
            continue
    raise ValueError("No feasible stratified grouped split with at least two folds; reduce groups or use more data")


def metric_bundle(y, pred, nclasses):
    cm = confusion_matrix(y, pred, labels=list(range(nclasses)))
    supports = cm.sum(axis=1)
    present = supports > 0
    balanced = float(np.mean(np.diag(cm)[present] / supports[present])) if present.any() else 0.0
    if len(np.unique(y)) == 1 and len(np.unique(pred)) == 1 and int(y[0]) == int(pred[0]):
        kappa = None  # Degenerate one-class subgroup: observed and expected agreement are both 1.
    else:
        kappa = float(cohen_kappa_score(y, pred, labels=list(range(nclasses))))
    return {"n": int(len(y)), "correct": int((np.asarray(y) == np.asarray(pred)).sum()),
            "accuracy": float(accuracy_score(y, pred)), "balanced_accuracy": balanced,
            "macro_f1": float(f1_score(y, pred, labels=list(range(nclasses)), average="macro", zero_division=0)),
            "climate_precision": float(precision_score(y, pred, labels=[1], average="macro", zero_division=0)),
            "climate_recall": float(recall_score(y, pred, labels=[1], average="macro", zero_division=0)),
            "cohen_kappa": kappa,
            "confusion_matrix": cm.tolist()}


def run(args):
    cache = load_cache(args.cache); all_rows = cache["rows"]
    keep = [i for i, r in enumerate(all_rows) if r["label"] in {"non-climate", "climate"}] if args.binary_only else list(range(len(all_rows)))
    rows = [all_rows[i] for i in keep]; qwen = cache["features"][keep].numpy().astype(np.float32)
    labels = ("non-climate", "climate") if args.binary_only else tuple(cache.get("class_labels", LABELS))
    y = np.asarray([labels.index(r["label"]) for r in rows])
    group_ids = groups_for(rows, use_account=args.group_by_account)
    outer = feasible_splits(y, group_ids, args.outer_folds, args.seed)
    outpred = [None] * len(rows); outprob = [None] * len(rows)
    pred_folds = [None] * len(rows); fold_metrics = []; assignments = []
    numeric, categorical = tuple(args.numeric_features), tuple(args.categorical_features)
    metadata_rows = materialize_structured_rows(rows); frame = pd.DataFrame(metadata_rows)
    for fold, (outer_train, outer_test) in enumerate(outer, start=1):
        ytr, yte = y[outer_train], y[outer_test]
        inner_groups = group_ids[outer_train]
        inner = feasible_splits(ytr, inner_groups, args.inner_folds, args.seed + fold)
        threshold_values = args.thresholds if len(labels) == 2 and "climate" in labels else [0.5]
        score_by_setting = {(c, t): [] for c in args.C_values for t in threshold_values}
        for inner_train_local, inner_val_local in inner:
            itrain, ival = outer_train[inner_train_local], outer_train[inner_val_local]
            xtr, xva = qwen[itrain], qwen[ival]
            if numeric or categorical:
                prep = build_structured_preprocessor(numeric, categorical)
                prep.fit(frame.iloc[itrain])
                xtr = np.concatenate([xtr, prep.transform(frame.iloc[itrain])], axis=1)
                xva = np.concatenate([xva, prep.transform(frame.iloc[ival])], axis=1)
            for c in args.C_values:
                clf = LogisticRegression(C=c, max_iter=2000, class_weight=args.class_weight or None,
                                         random_state=args.seed)
                clf.fit(xtr, y[itrain]); fold_prob = clf.predict_proba(xva)
                for threshold in threshold_values:
                    if len(labels) == 2 and "climate" in labels:
                        climate_index = labels.index("climate")
                        fold_pred = np.where(fold_prob[:, climate_index] >= threshold,
                                             climate_index, 1 - climate_index)
                    else:
                        fold_pred = fold_prob.argmax(axis=1)
                    score_by_setting[(c, threshold)].append(accuracy_score(y[ival], fold_pred))
        best_c, best_threshold = max(score_by_setting,
            key=lambda setting: (np.mean(score_by_setting[setting]), -abs(setting[1]-0.5), -setting[0]))
        xtr, xte = qwen[outer_train], qwen[outer_test]
        if numeric or categorical:
            outer_prep = build_structured_preprocessor(numeric, categorical)
            outer_prep.fit(frame.iloc[outer_train])
            xtr = np.concatenate([xtr, outer_prep.transform(frame.iloc[outer_train])], axis=1)
            xte = np.concatenate([xte, outer_prep.transform(frame.iloc[outer_test])], axis=1)
        model = LogisticRegression(C=best_c, max_iter=2000, class_weight=args.class_weight or None,
                                   random_state=args.seed)
        model.fit(xtr, ytr); train_pred = model.predict(xtr)
        probabilities = model.predict_proba(xte)
        probability_matrix = np.zeros((len(outer_test), len(labels)), dtype=float)
        for column, class_index in enumerate(model.classes_):
            probability_matrix[:, int(class_index)] = probabilities[:, column]
        if len(labels) == 2 and "climate" in labels:
            climate_index = labels.index("climate")
            pred = np.where(probability_matrix[:, climate_index] >= best_threshold,
                            climate_index, 1 - climate_index)
            train_prob = model.predict_proba(xtr)
            train_matrix = np.zeros((len(outer_train), len(labels)), dtype=float)
            for column, class_index in enumerate(model.classes_):
                train_matrix[:, int(class_index)] = train_prob[:, column]
            train_pred = np.where(train_matrix[:, climate_index] >= best_threshold,
                                  climate_index, 1 - climate_index)
        else:
            pred = probabilities.argmax(axis=1)
        train_acc = float(accuracy_score(ytr, train_pred)); val_acc = float(accuracy_score(yte, pred))
        fold_metrics.append({"fold": fold, "best_C": best_c, "best_climate_threshold": best_threshold,
                             "training_accuracy": train_acc, "generalization_gap": train_acc-val_acc,
                             **{f"validation_{k}": v for k, v in metric_bundle(yte, pred, len(labels)).items()}})
        for idx, guess, prob in zip(outer_test, pred, probability_matrix):
            outpred[idx] = int(guess)
            outprob[idx] = prob.tolist()
            pred_folds[idx] = fold
        assignments.extend([{"id": rows[i].get("id", ""), "outer_fold": fold, "partition": "train"} for i in outer_train])
        assignments.extend([{"id": rows[i].get("id", ""), "outer_fold": fold, "partition": "validation"} for i in outer_test])
    values = [m["validation_accuracy"] for m in fold_metrics]
    numeric_metrics = [k for k,v in fold_metrics[0].items() if isinstance(v,(int,float)) and k not in {"fold","best_C","best_climate_threshold"}]
    summary = {"interpretation": "nested cross-validation on development data only; exploratory, not external validation",
               "experiment_id": getattr(args, "experiment_id", "nested_cv"),
               "backbone": cache["metadata"].get("backbone_checkpoint"), "labels": labels,
               "requested_outer_folds": args.outer_folds, "actual_outer_folds": len(outer),
               "inner_folds_requested": args.inner_folds, "group_by_account": args.group_by_account,
               "group_count": int(len(np.unique(group_ids))), "duplicate_or_account_grouping": len(np.unique(group_ids)) < len(rows),
               "mean_outer_accuracy": float(np.mean(values)), "std_outer_accuracy": float(np.std(values, ddof=1)) if len(values)>1 else 0.0,
               "metric_summary": {k:{"mean":float(np.mean([m[k] for m in fold_metrics])),"std":float(np.std([m[k] for m in fold_metrics],ddof=1)) if len(fold_metrics)>1 else 0.0} for k in numeric_metrics},
               "folds": fold_metrics, "test_data_used": False}
    root = Path(args.output_dir) / model_slug(cache["metadata"].get("backbone_checkpoint", "qwen2.5-1.5b"))
    expected_outputs = [root / name for name in ("nested_cv_metrics.json", "fold_metrics.csv", "split_assignments.csv",
                       "predictions.csv", "error_analysis.csv", "subgroup_metrics.csv", "experiment_summary.csv")]
    if not getattr(args, "overwrite", False) and any(path.exists() for path in expected_outputs):
        raise FileExistsError("Refusing to overwrite CV results; choose a fresh --output-dir or pass --overwrite")
    root.mkdir(parents=True, exist_ok=True)
    (root / "nested_cv_metrics.json").write_text(json.dumps(summary, indent=2))
    with (root / "fold_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(fold_metrics[0])); w.writeheader(); w.writerows(fold_metrics)
    with (root / "split_assignments.csv").open("w", newline="", encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=["id","outer_fold","partition"]); w.writeheader(); w.writerows(assignments)
    with (root / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        fields=list(dict.fromkeys([k for r in rows for k in r]+["ground_truth","predicted_label","confidence","climate_score","non_climate_score","climate_threshold","experiment_id","backbone","fold_id","enabled_metadata_groups"]))
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for i,(row,pred) in enumerate(zip(rows,outpred)):
            probs = outprob[i]
            w.writerow({**row,"ground_truth":row["label"],"predicted_label":labels[pred],
                "confidence":float(probs[pred]),
                "climate_score":probs[labels.index("climate")] if "climate" in labels else 0.0,
                "non_climate_score":probs[labels.index("non-climate")] if "non-climate" in labels else 0.0,
                "climate_threshold":fold_metrics[int(pred_folds[i])-1]["best_climate_threshold"],
                "experiment_id":summary["experiment_id"],"backbone":summary["backbone"],
                "fold_id":pred_folds[i],"enabled_metadata_groups":",".join(args.metadata_groups)})
    with (root / "error_analysis.csv").open("w", newline="", encoding="utf-8") as f:
        cols=list(dict.fromkeys([k for r in rows for k in r]+["predicted_label","correct"]))
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader()
        for row,pred in zip(rows,outpred):
            if pred != labels.index(row["label"]): w.writerow({**row,"predicted_label":labels[pred],"correct":False})
    subgroup=[]
    subgroup_values = {
        "text_source": [str(r.get("text_source") or "missing") for r in rows],
        "country": [str(r.get("country") or "missing") for r in rows],
        "media_type": [str(r.get("media_type") or "missing") for r in rows],
        "account": [str(r.get("account") or "missing") for r in rows],
        "quoted_text_available": ["yes" if str(r.get("quoted_text") or "").strip() else "no" for r in rows],
        "author_bio_available": ["yes" if str(r.get("bio") or "").strip() else "no" for r in rows],
    }
    for field, values_for_field in subgroup_values.items():
        for value in sorted(set(values_for_field)):
            ix=[i for i,v in enumerate(values_for_field) if v==value and outpred[i] is not None]
            if ix:
                metrics = metric_bundle(y[ix], [outpred[i] for i in ix], len(labels))
                subgroup.append({"field":field,"value":value,"n":len(ix),
                    "accuracy":metrics["accuracy"],"balanced_accuracy":metrics["balanced_accuracy"],
                    "macro_f1":metrics["macro_f1"],"climate_precision":metrics["climate_precision"],
                    "climate_recall":metrics["climate_recall"],"cohen_kappa":metrics["cohen_kappa"],
                    "confusion_matrix":json.dumps(metrics["confusion_matrix"])})
    with (root / "subgroup_metrics.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=["field","value","n","accuracy","balanced_accuracy","macro_f1","climate_precision","climate_recall","cohen_kappa","confusion_matrix"]);w.writeheader();w.writerows(subgroup)
    (root / "experiment_summary.csv").write_text("experiment,backbone,outer_folds,mean_accuracy,std_accuracy\n" +
       f"{summary['experiment_id']},{summary['backbone']},{len(outer)},{summary['mean_outer_accuracy']:.6f},{summary['std_outer_accuracy']:.6f}\n")
    print(json.dumps(summary,indent=2))
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--cache",required=True)
    p.add_argument("--output-dir",default="results"); p.add_argument("--binary-only",action="store_true")
    p.add_argument("--outer-folds",type=int,default=5); p.add_argument("--inner-folds",type=int,default=3)
    p.add_argument("--seed",type=int,default=0)
    group=p.add_mutually_exclusive_group(); group.add_argument("--group-by-account",dest="group_by_account",action="store_true"); group.add_argument("--no-group-by-account",dest="group_by_account",action="store_false")
    p.set_defaults(group_by_account=True)
    p.add_argument("--numeric-features",nargs="*",default=[]); p.add_argument("--categorical-features",nargs="*",default=[])
    p.add_argument("--metadata-groups",nargs="*",default=[])
    p.add_argument("--experiment-id",default="nested_cv")
    p.add_argument("--overwrite",action="store_true")
    p.add_argument("--class-weight",choices=["balanced"],default=None); p.add_argument("--C-values",nargs="*",type=float,default=[0.01,0.1,1.0,10.0])
    p.add_argument("--thresholds",nargs="*",type=float,default=[0.3,0.4,0.5,0.6,0.7])
    run(p.parse_args())


if __name__=="__main__":main()
