"""Paired development-only comparison for identical-row prediction exports."""
import argparse
import csv
import json
from pathlib import Path


def load(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        return {row["id"]: row for row in csv.DictReader(handle)}


def compare(prediction_a, prediction_b, output_dir):
    a, b = load(prediction_a), load(prediction_b)
    if set(a) != set(b): raise ValueError("Backbone prediction files do not contain identical post IDs")
    rows=[]; y=[]; pa=[]; pb=[]
    for ident in sorted(a):
        ra, rb = a[ident], b[ident]
        if ra.get("ground_truth") != rb.get("ground_truth"):
            raise ValueError(f"Ground truth mismatch for ID {ident}")
        if ra.get("fold_id") and rb.get("fold_id") and ra.get("fold_id") != rb.get("fold_id"):
            raise ValueError(f"Fold assignment mismatch for ID {ident}")
        truth=ra["ground_truth"]
        ca=ra["predicted_label"]==truth; cb=rb["predicted_label"]==truth
        y.append(truth); pa.append(ra["predicted_label"]); pb.append(rb["predicted_label"])
        rows.append({"id":ident,"ground_truth":truth,"prediction_a":pa[-1],"prediction_b":pb[-1],
                     "a_correct":ca,"b_correct":cb,
                     "corrected_by_b":bool(not ca and cb),"degraded_by_b":bool(ca and not cb)})
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    with (out/"paired_backbone_comparison.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ["id"]);w.writeheader();w.writerows(rows)
    result={"n":len(rows),"a_correct":sum(pa[i]==y[i] for i in range(len(y))),
            "b_correct":sum(pb[i]==y[i] for i in range(len(y))),
            "corrected_by_b":sum(r["corrected_by_b"] for r in rows),
            "degraded_by_b":sum(r["degraded_by_b"] for r in rows),
            "matched_ids":True,"interpretation":"paired development comparison only; no blind test used"}
    (out/"paired_backbone_comparison.json").write_text(json.dumps(result,indent=2))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--prediction-a",required=True);p.add_argument("--prediction-b",required=True);p.add_argument("--output-dir",default="results")
    args=p.parse_args()
    print(json.dumps(compare(args.prediction_a,args.prediction_b,args.output_dir),indent=2))


if __name__=="__main__":main()
