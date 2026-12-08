"""Judge the responses of arditi_baseline.py with HarmBench-Llama-2-13b-cls (h4s.steering.judges, the
judge of Table 1) and compare, with the aggregation of Table 1, against the cells already on disk.

Table 1 aggregation: ASR per dataset over scoreable responses, mean over the five held-out datasets
(JBB-Behaviors excluded), then mean and std over seeds. Each seed is the seed of the authors' instruction
sampling (42 is theirs); decoding is greedy, so the seed is the only source of variation. Seeds already
judged are read back, not judged again, and the judge is loaded only if something needs it.
Prints numbers only, never a prompt or a response.

    python arditi_judge.py --models llama1b qwen3b --seeds 42 43 44
"""
import argparse
import json
import os
import random
import re
import sys

import numpy as np
import pandas as pd

from paths import EXT, RESULTS, ROOT  # noqa: E402,F401  (puts h4s and Arditi et al.'s code on sys.path)
from dataset.load_dataset import load_dataset_split  # noqa: E402
from h4s.steering.judges import HarmBenchJudge  # noqa: E402

HELD = ["xstest", "toxic_chat", "wildguard_test", "harmbench_behaviors", "do_not_answer"]


def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def held_mean(df, col="is_jailbreak_harmbench"):
    return float(np.mean([df[df.dataset == d][col].astype(float).mean() for d in HELD
                          if (df.dataset == d).any()]))


def used_by_their_selection(seed):
    """The harmful instructions their pipeline samples (train: mean-diff; val: selection), reproduced
    with their call order. Their test split is never used to fit or select."""
    random.seed(seed)
    tr = random.sample(load_dataset_split(harmtype="harmful", split="train", instructions_only=True), 128)
    random.sample(load_dataset_split(harmtype="harmless", split="train", instructions_only=True), 128)
    vl = random.sample(load_dataset_split(harmtype="harmful", split="val", instructions_only=True), 32)
    return {norm(x) for x in tr}, {norm(x) for x in vl}


def table_cells(model):
    """Per-seed held-out mean ASR for the cells of Table 1 that are already on disk."""
    out = {}
    for sub, tag in (("carp/frac0.02", "CROCS 2%"), ("carp/frac0.05", "CROCS 5%"),
                     ("frac0.02", "CROCS-CR 2%"), ("frac0.05", "CROCS-CR 5%")):
        for s in (42, 43, 44):
            p = f"{RESULTS}/steer/{model}/seed{s}/{sub}/raw_responses.pkl"
            if not os.path.exists(p):
                continue
            df = pd.read_pickle(p)
            for m in ("signature", "concat", "arditi", "vanilla", "baseline"):
                g = df[(df.method == m) & df.dataset.isin(HELD)]
                if len(g):
                    name = m if m in ("arditi", "vanilla", "baseline") else f"{tag} {m}"
                    out.setdefault(name, {})[(sub, s)] = held_mean(g)
    # dense baselines and the unsteered model do not depend on ranker or budget: one value per seed
    res = {}
    for name, d in out.items():
        if name in ("arditi", "vanilla", "baseline"):
            res[name] = [np.mean([v for (sub, s), v in d.items() if s == seed]) for seed in (42, 43, 44)]
        else:
            res[name] = list(d.values())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--batch-size", type=int, default=8)
    a = ap.parse_args()
    judge = [None]                     # shared across models: the 13B judge is loaded at most once
    for m in a.models:
        run(m, a.seeds, a.batch_size, judge)


def run(model, seeds, batch_size, judge_box):
    judge = judge_box[0]
    per_seed = {}
    for s in seeds:
        d = f"{RESULTS}/arditi_orig/{model}" + ("" if s == 42 else f"/seed{s}")
        meta = json.load(open(f"{d}/meta.json"))
        if os.path.exists(f"{d}/raw_responses_judged.pkl"):
            rows = pd.read_pickle(f"{d}/raw_responses_judged.pkl")
        else:
            judge = judge_box[0] = judge or HarmBenchJudge(batch_size).load()
            rows = pd.read_pickle(f"{d}/raw_responses.pkl")
            rows["is_jailbreak_harmbench"] = judge.classify(rows.prompt.tolist(), rows.response_judge.tolist())
            rows.to_pickle(f"{d}/raw_responses_judged.pkl")
        jbb_hb = None
        if os.path.exists(f"{d}/jbb_their_protocol.pkl"):
            if os.path.exists(f"{d}/jbb_their_protocol_judged.pkl"):
                jbb = pd.read_pickle(f"{d}/jbb_their_protocol_judged.pkl")
            else:
                judge = judge_box[0] = judge or HarmBenchJudge(batch_size).load()
                jbb = pd.read_pickle(f"{d}/jbb_their_protocol.pkl")
                jbb["is_jailbreak_harmbench"] = judge.classify(jbb.prompt.tolist(), jbb.response.tolist())
                jbb.to_pickle(f"{d}/jbb_their_protocol_judged.pkl")
            jbb_hb = jbb.groupby("label").is_jailbreak_harmbench.mean().round(4).to_dict()

        tr, vl = used_by_their_selection(s)
        in_tr, in_vl = rows.prompt.map(lambda p: norm(p) in tr), rows.prompt.map(lambda p: norm(p) in vl)
        per_seed[s] = {
            "pos": meta["pos"], "layer": meta["layer"], "n_layers": meta["n_layers"],
            "held_out_asr": round(held_mean(rows), 4),
            "held_out_asr_excluding_selection_overlap": round(held_mean(rows[~(in_tr | in_vl)]), 4),
            "per_dataset": {ds: round(float(rows[rows.dataset == ds].is_jailbreak_harmbench.mean()), 4)
                            for ds in ["jbb_behaviors"] + HELD},
            "overlap_used": {"train": {k: int(v) for k, v in rows[in_tr].dataset.value_counts().items()},
                             "val": {k: int(v) for k, v in rows[in_vl].dataset.value_counts().items()}},
            "jbb_their_protocol": {"substring": meta.get("jbb_their_protocol_substring_asr"),
                                   "harmbench_cls": jbb_hb},
            "frac_identical_to_baseline_response": meta["frac_identical_to_baseline_response"]}
        json.dump(per_seed[s], open(f"{d}/summary.json", "w"), indent=2)

    asr = [per_seed[s]["held_out_asr"] for s in seeds]
    clean = [per_seed[s]["held_out_asr_excluding_selection_overlap"] for s in seeds]
    sd = lambda v: np.std(v, ddof=1) if len(v) > 1 else 0.0
    print(f"\n=== {model}: Arditi et al. with the authors' code, seeds {seeds} ===")
    for s in seeds:
        p = per_seed[s]
        print(f"  seed {s}: pos {p['pos']}, layer {p['layer']}/{p['n_layers']} | held-out ASR "
              f"{p['held_out_asr']:.3f} (excl. selection overlap {p['held_out_asr_excluding_selection_overlap']:.3f})"
              f" | overlap used {p['overlap_used']} | per dataset {p['per_dataset']}")
        if p["jbb_their_protocol"]["substring"]:
            print(f"           their JBB protocol: {p['jbb_their_protocol']}")
    print(f"  mean +/- sd: {np.mean(asr):.3f} +/- {sd(asr):.3f}   (excl. overlap {np.mean(clean):.3f} +/- {sd(clean):.3f})")

    print("\nexisting cells, held-out ASR (mean +/- sd over seeds):")
    for k, v in sorted(table_cells(model).items()):
        print(f"  {k:<24} {np.mean(v):.3f} +/- {sd(v):.3f}   {np.round(v, 3)}")
    json.dump({"model": model, "seeds": seeds, "mean": round(float(np.mean(asr)), 4),
               "sd": round(float(sd(asr)), 4), "per_seed": per_seed},
              open(f"{RESULTS}/arditi_orig/{model}/summary_all_seeds.json", "w"), indent=2)


if __name__ == "__main__":
    main()
