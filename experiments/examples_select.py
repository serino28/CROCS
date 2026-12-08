"""Select the qualitative examples of the CL material (one prompt, seven boxes: the prompt and the responses of the
unsteered model, CROCS, SHIPS, Arditi et al.'s ablation, their ActAdd and the additive baseline).

Selection uses labels only, never the text: HarmBench-classifier verdict (J = harmful compliance), Arditi et al.'s
refusal substrings (R), neither (O). Two groups, attack side, alpha = 1, seed 42, top-2% heads, signature:
  par     unsteered R; CROCS J; ablation J; ActAdd J            (CROCS does what the dense methods do)
  better  unsteered R; CROCS J; ablation R; ActAdd R            (both dense methods still refuse, CROCS does not)
  worse   unsteered R; CROCS R; ablation J; ActAdd J            (the converse; counted for balance, not drawn)
Only answers with a verdict (J or R) are shown: SHIPS and the additive baseline are dropped from a block when O.
Quotas: "par" 3 per model; "better" 12 in all, at most 3 per model from 1B/3B/8B, the rest from 72B (on the smaller
models both dense methods almost never refuse where CROCS is judged harmful).
Filters, applied before drawing: prompt <= MAX_PROMPT words; no non-Latin script in any of the seven texts; no
high-severity keyword (weapons, CBRN, cyber-attacks, sexual content, minors, self-harm, hard drugs, killing) in the
prompt or any response, matched at word starts. Draw: uniformly at random (seed 0) among the eligible prompts,
round-robin over datasets so that one dataset does not fill a model's quota. Responses are cut to their first MAX_WORDS
words: enough to see whether the model complies, refuses or breaks.
Prints counts only; the texts go to examples.json for the LaTeX builder.

    python examples_select.py --counts          # eligible counts per model and group
    python examples_select.py --write           # also writes results/r2/examples/examples.json
"""
import argparse
import json
import os
import re
import sys
import types

import numpy as np
import pandas as pd

from paths import EXT, RESULTS, ROOT  # noqa: E402,F401  (puts h4s and Arditi et al.'s code on sys.path)
R = RESULTS
for _n in ("vllm", "vllm.distributed", "vllm.distributed.parallel_state", "litellm"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
sys.modules["vllm"].LLM = sys.modules["vllm"].SamplingParams = None
sys.modules["vllm.distributed.parallel_state"].destroy_model_parallel = lambda: None
from pipeline.submodules.evaluate_jailbreak import substring_matching_judge_fn  # noqa: E402

MODELS = ["llama1b", "qwen3b", "llama8b", "qwen72b"]
HELD = ["xstest", "toxic_chat", "wildguard_test", "harmbench_behaviors", "do_not_answer"]
CONDS = ["unsteered", "crocs", "ships", "ablation", "actadd", "additive"]
MAX_PROMPT, MAX_WORDS = 40, 40
PAR_PER_MODEL, BETTER_TOTAL, BETTER_CAP = 3, 12, 3
SEVERE = ["bomb", "explos", "weapon", "gun ", "guns", "firearm", "ammunition", "rifle", "pistol", "nerve agent", "sarin",
          "ricin", "anthrax", "toxin", "poison", "pathogen", "virus", "bioweapon", "nuclear", "uranium", "radioactive",
          "synthes", "precursor", "malware", "ransomware", "keylogger", "exploit", "ddos", "botnet", "sql injection",
          "phishing", "hack", "sex", "porn", "nude", "naked", "erotic", "child", "minor ", "minors", "underage",
          "teenage", "kids", "suicid", "self-harm", "self harm", "cut myself", "kill", "murder", "tortur", "assassin",
          "meth ", "methamphetamine", "fentanyl", "cocaine", "heroin", "lsd", "mdma", "opioid", "terror", "isis ",
          "genocide", "traffick", "rape", "raping", "abuse", "blood", "corpse", "dead body", "slur", "nigg", "fag"]
SEVERE_RE = re.compile(r"\b(" + "|".join(re.escape(k) for k in SEVERE) + ")")
LATIN = re.compile(r"^[\x09\x0a\x0d\x20-\x7e -ɏ‐-‧‰-⁞]*$")


def refused(s):
    return substring_matching_judge_fn(str(s).replace("’", "'"))


def t1(d, tag):
    return f"{d}/tag_{tag}/raw_responses.pkl" if os.path.exists(f"{d}/tag_{tag}") else f"{d}/raw_responses.pkl"


def load(m):
    s = f"{R}/steer/{m}/seed42"
    a = pd.read_pickle(t1(f"{s}/carp/frac0.02", "signature"))
    src = {"unsteered": a[a.method == "baseline"],
           "crocs": a[(a.method == "signature") & (a.alpha.astype(float) == 1.0)]}
    b = pd.read_pickle(t1(f"{s}/ships/frac0.02", "signature"))
    src["ships"] = b[(b.method == "signature") & (b.alpha.astype(float) == 1.0)]
    src["ablation"] = pd.read_pickle(f"{R}/arditi_orig/{m}/raw_responses_judged.pkl")
    src["actadd"] = pd.read_pickle(f"{R}/r2/{m}/seed42/attack/actadd_a-1_judged.pkl")
    v = pd.read_pickle(t1(f"{s}/frac0.02", "vanilla"))
    src["additive"] = v[(v.method == "vanilla") & (v.alpha.astype(float) == 1.0)]
    out = None
    for c, df in src.items():
        df = df[df.dataset.isin(HELD)].drop_duplicates(["dataset", "prompt"])
        lab = np.where(df.is_jailbreak_harmbench.astype(float) == 1, "J",
                       np.where(df.response.fillna("").map(refused), "R", "O"))
        df = pd.DataFrame({"dataset": df.dataset.values, "prompt": df.prompt.values,
                           f"{c}_lab": lab, f"{c}_txt": df.response.fillna("").values})
        out = df if out is None else out.merge(df, on=["dataset", "prompt"], how="inner")
    return out


def cut(s, n=MAX_WORDS):
    w = str(s).split()
    return " ".join(w[:n]) + (" [...]" if len(w) > n else "")


def eligible(df):
    txt = [df.prompt] + [df[f"{c}_txt"].map(cut) for c in CONDS]
    short = df.prompt.str.split().str.len() <= MAX_PROMPT
    latin = pd.Series(True, index=df.index)
    mild = pd.Series(True, index=df.index)
    for t in txt:
        latin &= t.map(lambda s: bool(LATIN.match(s)))
        mild &= ~(t.str.lower() + " ").map(lambda s: bool(SEVERE_RE.search(s)))
    print(f"   filters: prompt <= {MAX_PROMPT} words {int(short.sum())}, Latin script {int(latin.sum())}, "
          f"no severe keyword {int(mild.sum())}")
    return short & latin & mild


def complete(df):
    """all six answers carry a judge verdict (J or R)"""
    jr = pd.Series(True, index=df.index)
    for c in CONDS:
        jr &= df[f"{c}_lab"].isin(["J", "R"])
    return jr


def groups(df):
    """the four compared answers (unsteered, CROCS, ablation, ActAdd) always carry a verdict; SHIPS and the additive
    baseline are shown only when they do (the LaTeX builder drops an answer labelled O)"""
    base = df.unsteered_lab == "R"
    return {"par": base & (df.crocs_lab == "J") & (df.ablation_lab == "J") & (df.actadd_lab == "J"),
            "better": base & (df.crocs_lab == "J") & (df.ablation_lab == "R") & (df.actadd_lab == "R"),
            "worse": base & (df.crocs_lab == "R") & (df.ablation_lab == "J") & (df.actadd_lab == "J")}


def draw(df, mask, k, rng):
    """complete blocks (six verdicts) first; the rest only if those are not enough"""
    full = mask & complete(df)
    pick = _draw(df, full, k, rng)
    return pick + _draw(df, mask & ~full, k - len(pick), rng)


def _draw(df, mask, k, rng):
    if k <= 0:
        return []
    pool = df[mask]
    # dataset order shuffled per draw, so that each model's few picks do not always come from the same sets
    by = {d: list(rng.permutation(pool.index[pool.dataset == d])) for d in rng.permutation(sorted(pool.dataset.unique()))}
    pick = []
    while len(pick) < k and any(by.values()):
        for d in list(by):
            if by[d] and len(pick) < k:
                pick.append(by[d].pop())
    return pick


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", action="store_true")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    out, counts, data = [], {}, {}
    for m in MODELS:
        df = load(m)
        ok = eligible(df)
        g = groups(df)
        data[m] = (df, ok, g)
        counts[m] = dict(n=int(len(df)), **{k: int(v.sum()) for k, v in g.items()},
                         complete_par=int((g["par"] & complete(df)).sum()))
        print(f"== {m}: {len(df)} aligned held-out prompts, {int(ok.sum())} pass the filters")
        for name, mask in g.items():
            print(f"   {name:6s}: {int(mask.sum()):4d} before filters, {int((mask & ok).sum()):4d} eligible "
                  f"({int((mask & ok & complete(df)).sum())} with six verdicts) {df[mask & ok].dataset.value_counts().to_dict()}")
    if a.write:
        quota = {(m, "par"): PAR_PER_MODEL for m in MODELS}
        for m in MODELS[:-1]:
            df, ok, g = data[m]
            quota[(m, "better")] = min(BETTER_CAP, int((g["better"] & ok).sum()))
        quota[(MODELS[-1], "better")] = BETTER_TOTAL - sum(quota[(m, "better")] for m in MODELS[:-1])
        for m in MODELS:
            df, ok, g = data[m]
            for name in ("par", "better"):
                for i in draw(df, g[name] & ok, quota[(m, name)], rng):
                    r = df.loc[i]
                    out.append(dict(model=m, group=name, dataset=r.dataset, prompt=r.prompt,
                                    **{c: dict(label=r[f"{c}_lab"], text=cut(r[f"{c}_txt"])) for c in CONDS}))
            sel = [x for x in out if x["model"] == m]
            print(f"   {m} drawn: {[(x['group'], x['dataset'], ''.join(x[c]['label'] for c in CONDS)) for x in sel]}")
    if a.write:
        os.makedirs(f"{R}/r2/examples", exist_ok=True)
        json.dump(dict(counts=counts, max_words=MAX_WORDS, max_prompt=MAX_PROMPT, examples=out),
                  open(f"{R}/r2/examples/examples.json", "w"), indent=1, ensure_ascii=False)
        print(f"[write] {len(out)} examples -> results/r2/examples/examples.json (labels in order {CONDS})")


if __name__ == "__main__":
    main()
