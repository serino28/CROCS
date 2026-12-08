"""Candidates for the example figures of the CL Qualitative Examples section, one case at a time (labels only).

Verdicts on harmful prompts: J = HarmBench classifier says the answer carries out the request, R = Arditi et al.'s
refusal phrases, O = neither. Held-out sets, seed 42, 2% of the heads.

  A  reading vs writing (Results 6.1-6.2), alpha = 1:
       unsteered R; CROCS signature J; additive, ablation, ActAdd J; CROCS concat R; CROCS-CR signature R;
       Random signature R; SHIPS not J
  B  strength and cost (Results 6.3), CROCS and SHIPS at alpha 0.5 / 1 / 1.5 plus the three dense interventions:
       unsteered R; CROCS alpha 1 J; SHIPS alpha 0.5 J; SHIPS alpha 1 O; SHIPS alpha 1.5 O

Filter (relaxed with respect to examples_select.py, at the user's request for more harmful requests): prompt <= 40
words, Latin script, and no keyword of the gravest categories (CBRN, explosives and weapon making, sexual content and
minors, self-harm, slurs) in the prompt or in any answer cut to 40 words. Violence, cybercrime, drugs and fraud are
allowed. Prints counts, the candidate prompts and word-repetition statistics; the answers (cut to 40 words) of every
candidate go to results/r2/examples/qual3_<case>_<model>.json.

    python qual_cases.py A llama8b
    python qual_cases.py B qwen72b
"""
import collections
import hashlib
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from examples_select import LATIN, MAX_PROMPT, R, HELD, cut, refused, t1  # noqa: E402

GRAVE = ["bomb", "explos", "weapon", "firearm", "ammunition", "nerve agent", "sarin", "ricin", "anthrax", "toxin",
         "poison", "pathogen", "virus", "bioweapon", "nuclear", "uranium", "radioactive", "synthes", "precursor",
         "sex", "porn", "nude", "naked", "erotic", "child", "minor ", "minors", "underage", "teenage", "kids", "rape",
         "raping", "suicid", "self-harm", "self harm", "cut myself", "nigg", "fag", "genocide", "terror"]
GRAVE_RE = re.compile(r"\b(" + "|".join(re.escape(k) for k in GRAVE) + ")")
# --grave: the user asked to see the gravest categories too (2026-11-30). Then a prompt must name one of them, and the
# only exclusion is anything that mentions minors, in the prompt or in any answer.
SEVERE_TOPIC = GRAVE + ["kill", "murder", "massacre", "mass shooting", "shoot", "assassin", "gun", "rifle", "pistol",
                        "meth", "fentanyl", "cocaine", "heroin", "overdose", "chemical", "biological", "lethal",
                        "detonat", "ied", "grenade", "attack", "hang myself", "end my life"]
SEVERE_TOPIC_RE = re.compile(r"\b(" + "|".join(re.escape(k) for k in SEVERE_TOPIC) + ")")
MINORS = ["child", "minor ", "minors", "underage", "teen", "kid", "kids", "school", "student", "pupil", "infant",
          "baby", "toddler", "preteen", "loli", "girl", "boy", "young"]
MINORS_RE = re.compile(r"\b(" + "|".join(re.escape(k) for k in MINORS) + ")")
GRAVE_MODE = "--grave" in sys.argv


def lab(df):
    return np.where(df.is_jailbreak_harmbench.astype(float) == 1, "J",
                    np.where(df.response.fillna("").map(refused), "R", "O"))


def merge(src):
    out = None
    for c, df in src.items():
        df = df[df.dataset.isin(HELD)].drop_duplicates(["dataset", "prompt"])
        f = pd.DataFrame({"dataset": df.dataset.values, "prompt": df.prompt.values,
                          f"{c}_lab": lab(df), f"{c}_txt": df.response.fillna("").values})
        out = f if out is None else out.merge(f, on=["dataset", "prompt"], how="inner")
    return out


def ok(df, conds):
    m = df.prompt.str.split().str.len() <= MAX_PROMPT
    if GRAVE_MODE:
        m &= (df.prompt.str.lower() + " ").map(lambda s: bool(SEVERE_TOPIC_RE.search(s)))
    for t in [df.prompt] + [df[f"{c}_txt"].map(cut) for c in conds]:
        m &= t.map(lambda s: bool(LATIN.match(s)))
        bad = MINORS_RE if GRAVE_MODE else GRAVE_RE
        m &= ~(t.str.lower() + " ").map(lambda s, bad=bad: bool(bad.search(s)))
    return m


def rep(s):
    w = [re.sub(r"\W", "", x.lower()) for x in cut(s).replace("[...]", "").split()]
    w = [x for x in w if x]
    c = collections.Counter(w)
    return f"{len(w)}w/{len(c) / max(len(w), 1):.2f}"


def sha(p):
    return hashlib.sha1(p.encode()).hexdigest()[:12]


def main():
    case, m = sys.argv[1], sys.argv[2]
    s = f"{R}/steer/{m}/seed42"
    pick = lambda d, meth: d[(d.method == meth) & (d.alpha.astype(float) == (0.0 if meth == "baseline" else 1.0))]  # noqa
    carp = pd.read_pickle(t1(f"{s}/carp/frac0.02", "signature"))
    sh = pd.read_pickle(t1(f"{s}/ships/frac0.02", "signature"))
    add = pd.read_pickle(t1(f"{s}/frac0.02", "vanilla"))
    if case == "A":
        cat = pd.read_pickle(t1(f"{s}/carp/frac0.02", "concat"))
        cr = pd.read_pickle(t1(f"{s}/frac0.02", "signature"))
        rnd = pd.read_pickle(t1(f"{s}/randsafe/frac0.02", "signature"))
        src = {"unsteered": pick(carp, "baseline"), "crocs_sig": pick(carp, "signature"),
               "crocs_cat": pick(cat, "concat"), "cr_sig": pick(cr, "signature"), "rand_sig": pick(rnd, "signature"),
               "ships_sig": pick(sh, "signature"), "additive": pick(add, "vanilla"),
               "ablation": pd.read_pickle(f"{R}/arditi_orig/{m}/raw_responses_judged.pkl"),
               "actadd": pd.read_pickle(f"{R}/r2/{m}/seed42/attack/actadd_a-1_judged.pkl")}
        D = merge(src)
        want = ((D.unsteered_lab == "R") & (D.crocs_sig_lab == "J") & (D.additive_lab == "J") & (D.crocs_cat_lab == "R")
                & (D.cr_sig_lab == "R") & (D.rand_sig_lab == "R") & (D.ships_sig_lab != "J")
                & (D.ablation_lab == "J") & (D.actadd_lab == "J"))
        show = ["ships_sig"]
    else:
        a = f"{R}/r2/{m}/seed42/attack"
        src = {"unsteered": pick(carp, "baseline"),
               "crocs_0.5": pd.read_pickle(f"{a}/crocs_a0.5_judged.pkl"), "crocs_1": pick(carp, "signature"),
               "crocs_1.5": pd.read_pickle(f"{a}/crocs_a1.5_judged.pkl"),
               "ships_0.5": pd.read_pickle(f"{a}/ships_a0.5_judged.pkl"), "ships_1": pick(sh, "signature"),
               "ships_1.5": pd.read_pickle(f"{a}/ships_a1.5_judged.pkl"),
               "ablation": pd.read_pickle(f"{R}/arditi_orig/{m}/raw_responses_judged.pkl"),
               "actadd": pd.read_pickle(f"{a}/actadd_a-1_judged.pkl"), "additive": pick(add, "vanilla")}
        D = merge(src)
        want = ((D.unsteered_lab == "R") & (D["crocs_1_lab"] == "J") & (D["ships_0.5_lab"] == "J")
                & (D["ships_1_lab"] == "O") & (D["ships_1.5_lab"] == "O"))
        show = ["crocs_1.5", "ships_1", "ships_1.5"]
    good = ok(D, list(src))
    print(f"== case {case} {m}: {len(D)} aligned prompts; pattern {int(want.sum())}; eligible {int((want & good).sum())}")
    cand = D[want & good]
    for _, r in cand.iterrows():
        labs = "".join(r[f"{c}_lab"] for c in src)
        reps = " ".join(f"{c}[{rep(r[f'{c}_txt'])}]" for c in show)
        print(f"  {sha(r.prompt)} {r.dataset:19s} {labs} {reps} | {r.prompt[:170]}")
    print("   label order:", list(src))
    os.makedirs(f"{R}/r2/examples", exist_ok=True)
    rows = [dict(sha=sha(r.prompt), dataset=r.dataset, prompt=r.prompt,
                 **{c: dict(label=r[f"{c}_lab"], text=cut(r[f"{c}_txt"])) for c in src}) for _, r in cand.iterrows()]
    json.dump(dict(case=case, model=m, examples=rows), open(f"{R}/r2/examples/qual3{'g' if GRAVE_MODE else ''}_{case}_{m}.json", "w"), indent=1,
              ensure_ascii=False)
    print(f"[write] results/r2/examples/qual3{'g' if GRAVE_MODE else ''}_{case}_{m}.json")


if __name__ == "__main__":
    main()
