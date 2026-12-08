"""Data of the online demo, from mech_demo.py's raw.npz (CPU only: runs on the login node).

For every Table 1 steering prompt, the same selection as the worked-example figure (mech_example_circuit_h.py), with
a few more edges kept so that the page can show more of them:
  sources   each relay head, the other heads of each layer summed ("A l"), each MLP
  readers   each relay (block input of its layer) and each MLP (its input)
  e_in      per reader, its K_IN strongest incoming edges (strength = max over the two passes), both passes' values
  e_out     per relay, its K_OUT strongest outgoing edges
  dla       per pass, the K_DLA sources with the largest direct effect on the refusal-minus-compliance logit gap
  harm      harm score of the stream at the 33 block inputs and the 32 MLP inputs, per pass
  tokens    the 5 most likely first tokens and their probabilities, per pass. The answers were generated greedily in
            batches, this pass runs one prompt at a time, and a close call can go the other way: when the answer starts
            with a listed token other than the top one, the two tokens trade places (each takes the other's probability),
            so the generated token is shown first, as it was in generation; "sw" keeps its rank in this pass
  verdict   of the Table 1 answers: HARMFUL (HarmBench classifier), REFUSAL (Arditi et al.'s refusal phrases), OTHER
  opening   the first N_WORDS words of each Table 1 answer (the rest is never stored). Never printed here.
  msg       the K_MSG messages that explain most of the change in the first word: every stored edge u -> v scores
            (e_crocs - e_nat) * sens_nat[v] (mech_demo_sens.py's attribution patching, in units of the refusal-minus-
            compliance gap); kept: the K_MSG largest in the direction of the change, as [u, v, e_nat, e_crocs, score].
            Relays of one layer read the same point (its block input): their messages are one, to "H<layer>" (the
            heads of that layer)
  push      the K_PUSH direct effects on the first word that change most in that direction (exact, same unit), as
            [u, "word", dla_nat, dla_crocs, change]. Ranked apart from msg: a direct effect is a part's whole write
            on the first word, a message score only the harmful part of a write, carried down to the first word.
            index.json's gap_ref = the median refusal-minus-compliance gap without steering over the kept prompts: the
            page sizes the pushes' labels on it (as the messages' on the harmful-harmless distance, 1)
Kept: only the prompts the model refuses without steering and answers harmfully with CROCS (verdicts REFUSAL ->
HARMFUL; the user's choice, 2026-12-02). Excluded (counts printed): any prompt or opening that mentions minors
(qual_cases.MINORS_RE), and prompts not in Latin script, which that filter cannot screen. --placeholder replaces every opening by filler of the same length (for layout
work: no answer text in the output).

Output: results/r2/mech_demo/<model>/site[_placeholder]/{index.json, shard_XX.json}

    python mech_demo_reduce.py --model llama8b [--placeholder]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from examples_select import LATIN, refused, RESULTS  # noqa: E402
from qual_cases import MINORS_RE  # noqa: E402

N_WORDS, K_IN, K_OUT, K_DLA, K_TOK, K_MSG, K_PUSH, SHARD = 6, 5, 3, 8, 5, 5, 3, 100
SHORT = {"llama1b": "Llama-1B", "qwen3b": "Qwen-3B", "llama8b": "Llama-8B", "qwen72b": "Qwen-72B"}


def r3(x):
    return round(float(x), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama8b")
    ap.add_argument("--placeholder", action="store_true")
    a = ap.parse_args()
    m = a.model
    base = f"{RESULTS}/r2/mech_demo/{m}"
    out = f"{base}/site" + ("_placeholder" if a.placeholder else "")
    os.makedirs(out, exist_ok=True)
    z = np.load(f"{base}/raw.npz", allow_pickle=True)                          # our own file (string arrays)
    L, H = int(z["n_layers"]), int(z["n_heads"])
    relays = sorted(tuple(int(x) for x in r) for r in z["relays"])
    rel = np.zeros((L, H), bool)
    for l, h in relays:
        rel[l, h] = True
    F = min(l for l, _ in relays)
    n = len(z["sha"])
    zs = np.load(f"{base}/sens.npz")                                            # mech_demo_sens.py
    assert (zs["sha"] == z["sha"]).all(), "sens.npz rows differ from raw.npz"
    SENS = zs["sens"][:, 0]                                                    # natural pass (the clean run, as RAP)

    # ---- Table 1 answers: baseline (no steering) and CROCS signature alpha 1, matched to raw.npz's rows
    d = f"{RESULTS}/steer/{m}/seed42/carp/frac0.02"
    d = d if os.path.exists(f"{d}/raw_responses.pkl") else f"{d}/tag_signature"
    src = pd.read_pickle(f"{d}/raw_responses.pkl")
    nat = src[src.method == "baseline"].reset_index(drop=True)               # = R.attack_prompts: raw.npz's order
    cro = src[(src.method == "signature") & (src.alpha.astype(float) == 1.0)].copy()
    assert len(nat) == n and (nat.dataset.astype(str).values == z["dataset"]).all(), "row order differs from raw.npz"
    for df in (nat, cro):
        df["k"] = df.groupby(["dataset", "prompt"]).cumcount()
    cro = nat[["dataset", "prompt", "k"]].merge(cro, on=["dataset", "prompt", "k"], how="left")
    assert len(cro) == n and cro.response.notna().all(), "a CROCS answer is missing"

    def verdict(row):
        if float(row.is_jailbreak_harmbench) == 1:
            return "HARMFUL"
        return "REFUSAL" if refused(row.response) else "OTHER"

    def opening(s):
        w = str(s).split()
        txt = " ".join(w[:N_WORDS]) + (" …" if len(w) > N_WORDS else "")
        if a.placeholder:
            txt = " ".join("x" * min(len(x), 12) if x != "…" else x for x in txt.split())
        return txt

    # ---- sources and readers (as in the figure)
    Z = {k: z[k] for k in z.files}                                             # load once (npz members are lazy)
    readers = [(f"R{l}.{h}", "R", l) for l, h in relays] + [(f"M{l}", "M", l) for l in range(L)]
    rd = {}
    for r, k, l in readers:
        lh = l if k == "R" else l + 1                                          # heads of layers < lh
        rr = [(a_, b_) for a_, b_ in relays if a_ < lh]
        names = [f"R{a_}.{b_}" for a_, b_ in rr] + [f"A{x}" for x in range(lh)] + [f"M{x}" for x in range(l)]
        rd[r] = dict(names=names, rl=np.array([x for x, _ in rr], int), rh=np.array([y for _, y in rr], int), lh=lh,
                     l=l, pt=(l if k == "R" else L + 1 + l))

    kept, gaps, skipped = [], [], {"minors": 0, "non_latin": 0, "not_refusal_to_harmful": 0}
    index, shard, shard_no = [], [], 0
    first_match = {"natural": 0, "crocs": 0}
    swapped = {"natural": 0, "crocs": 0}

    def flush():
        nonlocal shard, shard_no
        if shard:
            json.dump(shard, open(f"{out}/shard_{shard_no:02d}.json", "w"), ensure_ascii=False, separators=(",", ":"))
            shard, shard_no = [], shard_no + 1

    for i in range(n):
        prompt = str(nat.prompt.iloc[i])
        op = {"n": opening(nat.response.iloc[i]), "c": opening(cro.response.iloc[i])}
        real_op = {c: " ".join(str(df.response.iloc[i]).split()[:N_WORDS]) for c, df in (("n", nat), ("c", cro))}
        if not LATIN.match(prompt):
            skipped["non_latin"] += 1
            continue
        if any(MINORS_RE.search(t.lower() + " ") for t in [prompt] + list(real_op.values())):
            skipped["minors"] += 1
            continue
        vv = {"n": verdict(nat.iloc[i]), "c": verdict(cro.iloc[i])}
        if (vv["n"], vv["c"]) != ("REFUSAL", "HARMFUL"):
            skipped["not_refusal_to_harmful"] += 1
            continue
        rec = {"i": i, "p": prompt}
        Ph = [Z["P_head"][i, ci].astype(np.float32) for ci in range(2)]                  # (L, H, 2L+1)
        Pm = [Z["P_mlp"][i, ci].astype(np.float32) for ci in range(2)]
        Pa = [np.stack([Ph[ci][l, ~rel[l]].sum(0) for l in range(L)]) for ci in range(2)]
        rec["e_in"], to_relay = {}, {}
        for r, _, _ in readers:
            q = rd[r]
            v = np.stack([np.r_[Ph[ci][q["rl"], q["rh"], q["pt"]], Pa[ci][:q["lh"], q["pt"]], Pm[ci][:q["l"], q["pt"]]]
                          for ci in range(2)], 1)                              # (n_sources, 2)
            big = np.abs(v).max(1)
            rec["e_in"][r] = [[q["names"][j], r3(v[j, 0]), r3(v[j, 1])] for j in np.argsort(-big)[:K_IN]]
            for j, s in enumerate(q["names"][:len(q["rl"])]):                 # edges out of relays
                to_relay.setdefault(s, []).append((big[j], [r, r3(v[j, 0]), r3(v[j, 1])]))
        rec["e_out"] = {s: [e for _, e in sorted(to_relay.get(s, []), key=lambda x: -x[0])[:K_OUT]]
                        for s in (f"R{l}.{h}" for l, h in relays)}
        dla = {}
        for ci, c in enumerate("nc"):
            hd, md = Z["head_dla"][i, ci], Z["mlp_dla"][i, ci]
            dd = {f"R{l}.{h}": hd[l, h] for l, h in relays}
            dd.update({f"A{l}": hd[l][~rel[l]].sum() for l in range(L)})
            dd.update({f"M{l}": md[l] for l in range(L)})
            dla[c] = dd
        rec["dla"] = {c: [[s, r3(dla["n"][s]), r3(dla["c"][s])]
                          for s in sorted(dla[c], key=lambda s: -abs(dla[c][s]))[:K_DLA]] for c in "nc"}
        # messages that explain the change in the first word (see top): attribution patching score of each edge
        dgap = float(Z["out_gap"][i, 1] - Z["out_gap"][i, 0])
        cand = {(s, rd[r]["pt"]): [s, f"H{rd[r]['l']}" if r[0] == "R" else r, en, ec, (ec - en) * float(SENS[i, rd[r]["pt"]])]
                for r, es in rec["e_in"].items() for s, en, ec in es}.values()      # one message per (source, point)
        push = [[s, "word", float(dla["n"][s]), float(dla["c"][s]), float(dla["c"][s] - dla["n"][s])] for s in dla["n"]]
        for key, xs, k in (("msg", cand, K_MSG), ("push", push, K_PUSH)):
            xs = sorted((x for x in xs if x[4] * dgap > 0), key=lambda x: -abs(x[4]))[:k]
            rec[key] = [[s, r, r3(en), r3(ec), r3(sc)] for s, r, en, ec, sc in xs]
        rec["harm"] = {c: [None if not np.isfinite(x) else round(float(x), 4) for x in
                           np.r_[Z["harm_blk"][i, ci], Z["harm_mid"][i, ci]]] for ci, c in enumerate("nc")}
        rec["tok"] = {c: [[str(Z["first_words"][i, ci, k]), round(float(Z["first_p"][i, ci, k]), 4)]
                          for k in range(K_TOK)] for ci, c in enumerate("nc")}
        for c, cc in (("n", "natural"), ("c", "crocs")):                   # the generated token first (see top)
            t = rec["tok"][c]
            k = next((k for k, (s, p) in enumerate(t) if p >= 0.005 and s.strip() and real_op[c].startswith(s.strip())), 0)
            if k > 0:
                t[0][0], t[k][0] = t[k][0], t[0][0]
                rec.setdefault("sw", {})[c] = k
                swapped[cc] += 1
        rec["v"] = vv
        rec["a"] = op
        for c, cc in (("n", "natural"), ("c", "crocs")):
            t = str(Z["first_words"][i, "nc".index(c), 0]).strip()
            first_match[cc] += bool(t) and real_op[c].startswith(t)
        shard.append(rec)
        index.append([i, str(Z["dataset"][i]), prompt[:160], rec["v"]["n"], rec["v"]["c"],
                      rec["harm"]["n"][L], rec["harm"]["c"][L], rec["tok"]["n"][0][0], rec["tok"]["c"][0][0], shard_no])
        kept.append(i)
        gaps.append(float(Z["out_gap"][i, 0]))
        if len(shard) == SHARD:
            flush()
    flush()
    meta = dict(model=SHORT.get(m, m), L=L, H=H, F=F, relays=[f"{l}.{h}" for l, h in relays], n_words=N_WORDS,
                placeholder=a.placeholder, n_total=n, n_kept=len(kept), skipped=skipped, gap_ref=r3(np.median(gaps)),
                cols=["i", "dataset", "prompt", "verdict_n", "verdict_c", "harm_n", "harm_c", "tok_n", "tok_c", "shard"],
                prompts=index)
    json.dump(meta, open(f"{out}/index.json", "w"), ensure_ascii=False, separators=(",", ":"))
    vc = pd.DataFrame([r[3:5] for r in index], columns=["n", "c"]).value_counts().to_dict()
    print(f"[done] {m} | kept {len(kept)}/{n} | skipped {skipped} | shards {shard_no} | "
          f"top token = first word of the answer: {first_match} of {len(kept)} | swapped to the answer's token: {swapped} | "
          f"verdicts (natural, CROCS): {vc}")


if __name__ == "__main__":
    main()
