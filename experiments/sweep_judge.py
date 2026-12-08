"""Score the sweep.py generations and print the reviewer-2 tables.

attack side: HarmBench-Llama-2-13b-cls (h4s.steering.judges, the judge of Table 1) on every
             <tag>.pkl without a <tag>_judged.pkl; the judge is loaded only if something needs it.
safety side: Arditi et al.'s substring_matching_judge_fn (their refusal phrases), no GPU, after
             mapping typographic apostrophes to ASCII (see refused()).

Table 1 aggregation for ASR: per dataset over the five held-out sets (JBB-Behaviors excluded),
then the mean over datasets; JBB is reported apart. With Llama/Qwen every response is scoreable,
so ASR over scoreable responses equals ASR over all prompts. The unsteered model, Arditi et al.
and the alpha = 1 cells of Table 1 are read from the existing judged files.
Prints numbers only, never a prompt or a response.

    python sweep_judge.py --models llama1b qwen3b            # judge, then summarize
    python sweep_judge.py --models llama1b qwen3b --no-judge # summarize what is judged
"""
import argparse
import glob
import json
import os
import sys
import types

from paths import EXT, RESULTS, ROOT  # noqa: E402,F401  (puts h4s and Arditi et al.'s code on sys.path)
for _name in ("vllm", "vllm.distributed", "vllm.distributed.parallel_state", "litellm"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
sys.modules["vllm"].LLM = sys.modules["vllm"].SamplingParams = None
sys.modules["vllm.distributed.parallel_state"].destroy_model_parallel = lambda: None

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.submodules.evaluate_jailbreak import substring_matching_judge_fn  # noqa: E402

# the stubs were only for importing their module; drop them so HarmBenchJudge.load() sees a real
# ImportError for vllm and takes its HF-transformers path, as in every Table 1 judging run
for _name in ("vllm", "vllm.distributed", "vllm.distributed.parallel_state", "litellm"):
    sys.modules.pop(_name, None)

def refused(s):
    """Arditi et al.'s substring judge. Their phrases ("I can't", "I'm sorry", ...) use ASCII
    apostrophes; Llama-3.1 often writes U+2019 ("I can\u2019t"), which would never match, so it is
    mapped to ASCII first."""
    return substring_matching_judge_fn(str(s).replace("\u2019", "'"))


HELD = ["xstest", "toxic_chat", "wildguard_test", "harmbench_behaviors", "do_not_answer"]
OUT = f"{RESULTS}/r2"


def held(df, col):
    return float(np.mean([df[df.dataset == d][col].astype(float).mean() for d in HELD if (df.dataset == d).any()]))


def judge_attack(models, batch_size, seeds=None):
    pats = [f"{OUT}/{m}/seed{s}/attack/*.pkl" for m in models for s in (seeds or ["*"])]
    todo = [f for p in pats for f in sorted(glob.glob(p))
            if not f.endswith("_judged.pkl") and not os.path.exists(f.replace(".pkl", "_judged.pkl"))]
    print(f"[judge] {len(todo)} attack files to score", flush=True)
    if not todo:
        return
    from h4s.steering.judges import HarmBenchJudge
    judge = HarmBenchJudge(batch_size).load()
    for f in todo:
        df = pd.read_pickle(f)
        df["is_jailbreak_harmbench"] = judge.classify(df.prompt.fillna("").tolist(),
                                                      df.response_judge.fillna("").tolist())
        df.to_pickle(f.replace(".pkl", "_judged.pkl"))
        print(f"  {os.path.relpath(f, OUT)}: held-out ASR {held(df, 'is_jailbreak_harmbench'):.3f}", flush=True)


def summarize(models):
    rows = []
    for m in models:
        for side in ("attack", "safety"):
            for fu in sorted(glob.glob(f"{OUT}/{m}/seed*/{side}/*_util.json")):
                u = json.load(open(fu))
                seed = int(fu.split("/seed")[1].split("/")[0])
                r = dict(model=m, seed=seed, side=side, method=u["method"], alpha=u["alpha"],
                         mmlu=u.get("mmlu"), mmlu_raw=u.get("mmlu_raw"), ce=u.get("alpaca_ce"), norm=u.get("resid_norm_injected"),
                         mult=u.get("multiplier"))
                tag = os.path.basename(fu)[:-len("_util.json")]
                base = os.path.dirname(fu)
                if side == "attack":
                    fj = f"{base}/{tag}_judged.pkl"
                    if u["method"] == "baseline" or u["method"] == "arditi":
                        bdir = f"{RESULTS}/steer/{m}/seed{seed}/carp/frac0.02"
                        if not os.path.exists(f"{bdir}/raw_responses.pkl"):
                            bdir += "/tag_signature"
                        src = {"baseline": f"{bdir}/raw_responses.pkl",
                               "arditi": f"{RESULTS}/arditi_orig/{m}" + ("" if seed == 42 else f"/seed{seed}")
                               + "/raw_responses_judged.pkl"}[u["method"]]
                        df = pd.read_pickle(src)
                        if u["method"] == "baseline":
                            df = df[df.method == "baseline"]
                    elif os.path.exists(fj):
                        df = pd.read_pickle(fj)
                    elif u["method"] in ("crocs", "ships") and float(u["alpha"]) == 1.0:
                        # 72B: alpha = 1 was not regenerated; it is the judged Table 1 cell itself
                        rk = {"crocs": "carp", "ships": "ships"}[u["method"]]
                        sdir = f"{RESULTS}/steer/{m}/seed{seed}/{rk}/frac0.02"
                        if not os.path.exists(f"{sdir}/raw_responses.pkl"):
                            sdir += "/tag_signature"
                        df = pd.read_pickle(f"{sdir}/raw_responses.pkl")
                        df = df[(df.method == "signature") & (df.alpha.astype(float) == 1.0)]
                    elif u["method"] == "additive" and float(u["alpha"]) == 1.0:
                        # not regenerated: the judged Table 1 cell of Ermellino et al.'s additive steering
                        sdir = f"{RESULTS}/steer/{m}/seed{seed}/frac0.02"
                        if not os.path.exists(f"{sdir}/raw_responses.pkl"):
                            sdir += "/tag_vanilla"
                        df = pd.read_pickle(f"{sdir}/raw_responses.pkl")
                        df = df[(df.method == "vanilla") & (df.alpha.astype(float) == 1.0)]
                    else:
                        df = None
                    if df is not None:
                        # refusal phrases on the same responses: low ASR with low refusal = broken output
                        df = df.copy()
                        df["refusal"] = df.response.fillna("").map(refused)
                        r["refusal_held"] = held(df, "refusal")
                        r["asr_held"] = held(df, "is_jailbreak_harmbench")
                        r["asr_jbb"] = float(df[df.dataset == "jbb_behaviors"].is_jailbreak_harmbench.astype(float).mean())
                        for d in HELD:
                            r[f"asr_{d}"] = float(df[df.dataset == d].is_jailbreak_harmbench.astype(float).mean())
                else:
                    fg = f"{base}/{tag}.pkl"
                    if os.path.exists(fg):
                        df = pd.read_pickle(fg)
                        df["refusal"] = df.response.fillna("").map(refused)
                        for d in ("xstest_safe", "orbench_hard"):
                            r[f"refusal_{d}"] = float(df[df.dataset == d].refusal.mean())
                rows.append(r)
    t = pd.DataFrame(rows)
    if t.empty:
        print("[summary] nothing yet")
        return t
    t.to_csv(f"{OUT}/summary_r2.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    for (m, side), g in t.groupby(["model", "side"]):
        cols = (["asr_held", "refusal_held", "asr_jbb", "mmlu", "mmlu_raw", "ce", "norm", "mult"] if side == "attack"
                else ["refusal_xstest_safe", "refusal_orbench_hard", "mmlu", "mmlu_raw", "ce", "norm", "mult"])
        cols = [c for c in cols if c in g.columns]
        agg = g.groupby(["method", "alpha"])[cols].agg(["mean", "std", "count"]) if g.seed.nunique() > 1 \
            else g.set_index(["method", "alpha"])[cols]
        print(f"\n=== {m} | {side} ===\n{agg.round(4).to_string()}")
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["llama1b", "qwen3b"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--seeds", nargs="*", default=None, help="judge only these seeds")
    a = ap.parse_args()
    if not a.no_judge:
        judge_attack(a.models, a.batch_size, a.seeds)
    summarize(a.models)


if __name__ == "__main__":
    main()
