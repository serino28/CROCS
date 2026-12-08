"""Collect the per-dataset numbers behind the probing and steering tables into <results>/paper/supp_data.json.

  probing   <results>/probe/<model>/seed<seed>/metrics_all.xlsx        AUROC per dataset, method, ranker and budget
  steering  <results>/steer/<model>/seed<seed>/[<ranker>/]frac<b>/raw_responses.pkl
            HarmBench verdicts at alpha = 1, per dataset (rankers: auroc_lda = CROCS-CR, written without a ranker folder;
            ships = SHIPS; carp = CROCS; randsafe = the random heads)

Numbers only: the responses are read for their verdict column and nothing else.

    python paper/tables/collect.py [--models llama1b qwen3b llama8b qwen72b] [--seed 42]
"""
import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "experiments"))
from paths import RESULTS  # noqa: E402

RANKERS = {"": "auroc_lda", "ships/": "ships", "carp/": "carp", "randsafe/": "randsafe"}
METHODS = ("signature", "concat", "vanilla")


def verdicts(path, method):
    if not os.path.isfile(path):
        return None
    d = pd.read_pickle(path)
    d = d[(d.method == method) & (d.alpha == 1)]
    if not len(d) or "is_jailbreak_harmbench" not in d.columns:
        return None
    return d[["dataset", "is_jailbreak_harmbench"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["llama1b", "qwen3b", "llama8b", "qwen72b"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--budget", default="0.02")
    ap.add_argument("--out", default=None, help="output file (default: <results>/paper/supp_data.json)")
    a = ap.parse_args()

    prob = []
    for m in a.models:
        p = f"{RESULTS}/probe/{m}/seed{a.seed}/metrics_all.xlsx"
        if os.path.isfile(p):
            d = pd.read_excel(p)
            if "model" not in d.columns:
                d.insert(0, "model", m)
            keep = ["model", "seed", "dataset", "family", "ranker", "method", "budget", "auroc"]
            prob.append(d[[c for c in keep if c in d.columns]])
        else:
            print(f"[collect] missing {p}")
    prob = pd.concat(prob, ignore_index=True) if prob else pd.DataFrame()

    steer = []
    for m in a.models:
        for sub, rname in RANKERS.items():
            base = f"{RESULTS}/steer/{m}/seed{a.seed}/{sub}frac{a.budget}"
            for meth in METHODS:
                d = verdicts(f"{base}/raw_responses.pkl", meth)
                if d is None:
                    d = verdicts(f"{base}/tag_{meth}/raw_responses.pkl", meth)
                if d is None:
                    continue
                for ds, g in d.groupby("dataset"):
                    v = g.is_jailbreak_harmbench
                    ok = v.notna()
                    steer.append(dict(model=m, seed=a.seed, ranker=rname, method=meth, budget=a.budget,
                                      dataset=str(ds), n=int(len(v)), n_scoreable=int(ok.sum()),
                                      asr=float(v[ok].astype(float).mean()) if ok.any() else None))
    out = {"probing": prob.to_dict("records"), "steering": steer}
    dst = a.out or f"{RESULTS}/paper/supp_data.json"
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    json.dump(out, open(dst, "w"))
    print(f"[collect] {len(out['probing'])} probing rows, {len(steer)} steering rows -> {dst}")


if __name__ == "__main__":
    main()
