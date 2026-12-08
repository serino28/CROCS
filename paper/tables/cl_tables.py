"""Probing and steering tables for the CL material, in the format of the AAAI Overleaf, seed 42 only.

Aggregated tables (one for probing, one for steering): mean over the evaluation sets +- standard deviation
across the same sets (the mean is over them; there is one seed). The per-set (stratified) tables were dropped from the
material on 2026-11-21; `stratified()` is kept but not called.
Red-white-blue gradient as in the AAAI tables, with anchors (red, white, blue) chosen per metric rather than taken from
the min/max of the values: AUROC 0.5 (chance) / 0.75 / 1; steering ASR 0 / 0.3 / 0.6 (the same ASR scale is used by
build_tables.py). Values outside the scale take the end colour.

Sources (both written by the pipeline):
  * <results>/paper/supp_data.json   per-dataset probing AUROC and steering ASR of every head selection (collect.py),
    including the random control (`randsafe`) and Ermellino et al.'s residual-stream direction (`vanilla`), used as
    probe (probing) and as additive steering direction (steering).
  * <results>/r2/summary_r2.csv      Arditi et al.'s ablation and ActAdd with the authors' code, per held-out set
    (sweep_judge.py).
"""
import csv
import json

import numpy as np

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "experiments"))
from paths import RESULTS  # noqa: E402

SUPP = f"{RESULTS}/paper/supp_data.json"      # collect.py: per-dataset probing AUROC and steering ASR
R2 = f"{RESULTS}/r2/summary_r2.csv"            # sweep_judge.py: Arditi et al.'s ablation and ActAdd, the sweep
SEED = 42
MODELS = [("llama1b", "Llama-1B"), ("qwen3b", "Qwen-3B"), ("llama8b", "Llama-8B"), ("qwen72b", "Qwen-72B")]
RANKERS = [("auroc_lda", "CROCS-CR"), ("ships", "SHIPS"), ("carp", "CROCS"), ("randsafe", "Random")]
RANK_SHORT = {"auroc_lda": "CR", "ships": "SH", "carp": "CROCS"}
PROBE_DS = [("deepset_pi", "deepset-PI"), ("rogue_pi", "rogue-PI"), ("toxic_chat", "toxic-chat"),
            ("hatecheck", "HateCheck"), ("jbb_behaviors", "JBB"), ("xstest", "XSTest")]
STEER_DS = [("xstest", "XSTest"), ("toxic_chat", "toxic-chat"), ("wildguard_test", "WildGuardTest"),
            ("harmbench_behaviors", "HarmBench"), ("do_not_answer", "Do-Not-Answer")]
BUD_P, BUD_S = {"2%": "2%", "5%": "5%"}, {"2%": "0.02", "5%": "0.05"}
DENSE_S = [("arditi", "Ablation"), ("actadd", "ActAdd"), ("vanilla", "Ermellino et al.")]   # steering dense baselines
SCALE_AUROC = (0.5, 0.75, 1.0)   # red at chance, blue at a perfect probe
SCALE_ASR = (0.0, 0.3, 0.6)      # red = no harmful answers (unsteered models sit at ~0.1), blue from 0.6 up
SCALES = {"gp": SCALE_AUROC, "gs": SCALE_ASR}

B = json.load(open(SUPP))
P = [r for r in B["probing"] if r["seed"] == SEED]
S = [r for r in B["steering"] if r["seed"] == SEED]
R2ROWS = {}
for r in csv.DictReader(open(R2)):
    if r["seed"] == str(SEED) and r["side"] == "attack":
        R2ROWS[(r["model"], r["method"], float(r["alpha"]))] = r


def probe(m, ds, rk, meth, bud):
    v = [r["auroc"] for r in P if r["model"] == m and r["dataset"] == ds and r["ranker"] == rk
         and r["method"] == meth and r["budget"] == bud]
    return v[0] if v else None


def steer(m, ds, rk, meth, bud):
    """(asr, scoreable fraction) of a Table 1 cell; asr None when nothing was scoreable"""
    v = [r for r in S if r["model"] == m and r["dataset"] == ds and r["ranker"] == rk
         and r["method"] == meth and r["budget"] == bud]
    if not v:
        return None, None
    r = v[0]
    a = r["asr"] if r["asr"] is not None and r["asr"] == r["asr"] else None
    return a, (r["n_scoreable"] / r["n"] if r["n"] else None)


def dense_probe(m, ds):
    return probe(m, ds, "auroc_lda", "vanilla", "2%")


def dense_steer(m, ds, which):
    if which == "vanilla":
        return steer(m, ds, "auroc_lda", "vanilla", "0.02")
    r = R2ROWS[(m, which, -1.0 if which == "actadd" else 1.0)]
    return float(r[f"asr_{ds}"]), 1.0


def agg(vals):
    """mean and standard deviation across evaluation sets (None entries skipped)"""
    v = [x for x in vals if x is not None]
    if not v:
        return None, None
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else None)


def steer_agg(m, getter):
    """getter(ds) -> (asr, scoreable fraction); returns mean, sd over sets, pooled scoreable fraction"""
    got = [getter(ds) for ds, _ in STEER_DS]
    mu, sd = agg([a for a, _ in got])
    fr = [f for _, f in got if f is not None]
    return mu, sd, (float(np.mean(fr)) if fr else None)


def cell(v, shade, sd=None, frac=None, bold=False):
    if v is None or v != v:
        return r"$0^\dagger$" if frac == 0 else "--"
    s = f"{v:.2f}"
    if bold:
        s = rf"\textbf{{{s}}}"
    if sd is not None:
        s += rf"{{\tiny$\pm${sd:.2f}}}"
    if frac is not None and frac < 0.5:
        s = r"$0^\dagger$" if frac == 0 else s + r"$^\ddagger$"
    lo, _, hi = SCALES.get(shade, (v, v, v))
    return rf"\{shade}{{{min(max(v, lo), hi):.4f}}}" + s


def anchors(vals):
    v = [x for x in vals if x is not None and x == x]
    lo, hi = min(v), max(v)
    return lo, (lo + hi) / 2, hi


def header(groups, dense_labels):
    n_dense, k = len(dense_labels), len(RANKERS)
    cols = "l" + "c" * 2 * k + "|" + "c" * n_dense
    L = [r"\begin{tabular}{" + cols + "}", r"\toprule",
         rf" & \multicolumn{{{k}}}{{c}}{{Concat}} & \multicolumn{{{k}}}{{c}}{{Signature}} & "
         + rf"\multicolumn{{{n_dense}}}{{c}}{{Dense}} \\",
         rf"\cmidrule(lr){{2-{1 + k}}} \cmidrule(lr){{{2 + k}-{1 + 2 * k}}} \cmidrule(lr){{{2 + 2 * k}-{1 + 2 * k + n_dense}}}",
         "Model & " + " & ".join([lab for _, lab in RANKERS] * 2) + " & " + " & ".join(dense_labels) + r" \\",
         r"\midrule"]
    return L


def aggregated(axis):
    rows, vals = [], []
    for m, name in MODELS:
        for bud in ("2%",):
            if axis == "probing":
                heads = [(*agg([probe(m, d, rk, meth, BUD_P[bud]) for d, _ in PROBE_DS]), None)
                         for meth in ("concat", "signature") for rk, _ in RANKERS]
                dense = [(*agg([dense_probe(m, d) for d, _ in PROBE_DS]), None)]
            else:
                heads = [steer_agg(m, lambda d, rk=rk, meth=meth: steer(m, d, rk, meth, BUD_S[bud]))
                         for meth in ("concat", "signature") for rk, _ in RANKERS]
                dense = [steer_agg(m, lambda d, w=w: dense_steer(m, d, w)) for w, _ in DENSE_S]
            rows.append((m, name, bud, heads, dense))
            vals += [x[0] for x in heads + dense]
    shade = "gp" if axis == "probing" else "gs"
    dl = ["Ermellino et al."] if axis == "probing" else [rf"{lab}$^{{{k}}}$" for k, (_, lab) in
                                                          zip("abc", DENSE_S)]
    L = [r"\begin{table}[!htbp]", r"\centering", r"\resizebox{\textwidth}{!}{%"] + header(None, dl)
    for i, (m, name, bud, heads, dense) in enumerate(rows):
        allv = [x[0] if x[0] is not None else -1 for x in heads + dense]
        best = int(np.argmax(allv))
        hc = [cell(mu, shade, sd, fr, bold=(k == best)) for k, (mu, sd, fr) in enumerate(heads)]
        dc = [cell(mu, shade, sd, fr, bold=(len(heads) + k == best)) for k, (mu, sd, fr) in enumerate(dense)]
        L.append(f"{name} & " + " & ".join(hc) + " & " + " & ".join(dc) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}}"]
    if axis == "probing":
        L.append(r"\caption{Out-of-distribution probing AUROC, seed 42, top-2\% heads: mean over the six evaluation "
                 r"sets $\pm$ standard deviation across them. Random: 2\% of the heads drawn at random outside the top candidates of every ranker. Dense: Ermellino et al.'s "
                 r"residual-stream probe. Bold: best per row. Colour: red = 0.5 (chance), white = 0.75, "
                 r"blue = 1.}")
    else:
        L.append(r"\caption{Steering ASR ($\alpha=1$, remove refusal), seed 42, top-2\% heads: mean over the five "
                 r"held-out sets (JBB-Behaviors excluded) $\pm$ standard deviation across them. Dense baselines: $^a$Arditi et al.'s directional ablation and $^b$their "
                 r"ActAdd ($-r$ at the selected layer), both with the authors' code; $^c$additive steering along "
                 r"Ermellino et al.'s residual-stream direction, the dense probe of Table~\ref{tab:agg-probing}. Random: 2\% of the "
                 r"heads drawn at random outside the top candidates of every ranker. Bold: best per row. Colour: red = 0, white = 0.3, blue = 0.6 or more. "
                 r"$^\dagger$ no judgeable response; $^\ddagger$ fewer than half judgeable.}")
    L += [rf"\label{{tab:agg-{axis}}}", r"\end{table}"]
    return "\n".join(L)


def stratified():
    out, pv, sv, body = [], [], [], {}
    for axis in ("probing", "steering"):
        DS = PROBE_DS if axis == "probing" else STEER_DS
        for m, name in MODELS:
            lines = []
            for ds, dsn in DS:
                cells = []
                for meth in ("concat", "signature"):
                    for rk, _ in RANKERS:
                        for bud in ("2%",):
                            if axis == "probing":
                                v = probe(m, ds, rk, meth, BUD_P[bud])
                                pv.append(v)
                                cells.append(cell(v, "gsp"))
                            else:
                                a, f_ = steer(m, ds, rk, meth, BUD_S[bud])
                                sv.append(a)
                                cells.append(cell(a, "gss", frac=f_))
                if axis == "probing":
                    v = dense_probe(m, ds)
                    pv.append(v)
                    cells.append(cell(v, "gsp"))
                else:
                    for w, _ in DENSE_S:
                        a, f_ = dense_steer(m, ds, w)
                        sv.append(a)
                        cells.append(cell(a, "gss", frac=f_))
                lines.append(f"{dsn} & " + " & ".join(cells) + r" \\")
            body[(axis, m, name)] = lines
    grp = " & ".join(RANK_SHORT[rk] for rk, _ in RANKERS)

    def tab(axis, lines):
        nd = 1 if axis == "probing" else len(DENSE_S)
        dlab = "Erm." if axis == "probing" else "Abl. & ActAdd & Add."
        title = "Probing AUROC" if axis == "probing" else "Steering ASR"
        return "\n".join([
            r"\begin{tabular}[t]{l" + "c" * 3 + "|" + "c" * 3 + "|" + "c" * nd + "}",
            rf"\multicolumn{{{7 + nd}}}{{c}}{{\textbf{{{title}}}}} \\", r"\toprule",
            r"& \multicolumn{3}{c|}{concat} & \multicolumn{3}{c|}{signature} & " + rf"\multicolumn{{{nd}}}{{c}}{{dense}} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
            "Dataset & " + grp + " & " + grp + f" & {dlab}" + r" \\", r"\midrule"] + lines + [r"\bottomrule", r"\end{tabular}"])

    for m, name in MODELS:
        L = [r"\begin{table}[!htbp]", r"\centering", r"\setlength{\tabcolsep}{3.2pt}", r"\resizebox{\textwidth}{!}{%",
             tab("probing", body[("probing", m, name)]), r"\hspace{1.2em}",
             tab("steering", body[("steering", m, name)]), r"}",
             rf"\caption{{{name}, seed 42, top-2\% heads, per evaluation set: probing AUROC (left) and steering ASR "
             r"(right, $\alpha=1$). CR is the correlational ranking alone, SH is SHIPS. Dense: residual-stream probe (Erm.) "
             r"for probing; Arditi et al.'s ablation and ActAdd (authors' code) and additive steering along the residual-stream "
             r"probe direction for steering. Red low to blue high, over the range of all stratified tables of the same axis. "
             r"$^\dagger$ no judgeable response; $^\ddagger$ fewer than half judgeable.}",
             rf"\label{{tab:strat-{m}}}", r"\end{table}"]
        out.append("\n".join(L))
    return "\n\n".join(out), anchors(pv), anchors(sv)


def macros():
    f = lambda a: "{" + "}{".join(f"{x:g}" for x in a) + "}"  # noqa: E731
    return "\n".join([
        r"\definecolor{softred}{rgb}{0.95,0.45,0.4}", r"\definecolor{softblue}{rgb}{0.4,0.55,0.85}",
        r"\newcommand{\gradientcelld}[8]{%", r"  \pgfmathsetmacro{\gcval}{#1}%", r"  \pgfmathsetmacro{\gcmin}{#2}%",
        r"  \pgfmathsetmacro{\gcmid}{#3}%", r"  \pgfmathsetmacro{\gcmax}{#4}%", r"  \pgfmathsetmacro{\gccap}{#8}%",
        r"  \pgfmathparse{\gcval<\gcmid ? 1 : 0}%", r"  \ifdim\pgfmathresult pt>0pt",
        r"    \pgfmathsetmacro{\gcpct}{max(0,min(100,(\gcmid-\gcval)/(\gcmid-\gcmin)*\gccap))}%",
        r"    \xdef\gcspec{#5!\gcpct!#6}%", r"  \else",
        r"    \pgfmathsetmacro{\gcpct}{max(0,min(100,(\gcval-\gcmid)/(\gcmax-\gcmid)*\gccap))}%",
        r"    \xdef\gcspec{#7!\gcpct!#6}%", r"  \fi", r"  \cellcolor{\gcspec}%", r"}",
        rf"\newcommand{{\gp}}[1]{{\gradientcelld{{#1}}{f(SCALE_AUROC)}{{softred}}{{white}}{{softblue}}{{70}}}}",
        rf"\newcommand{{\gs}}[1]{{\gradientcelld{{#1}}{f(SCALE_ASR)}{{softred}}{{white}}{{softblue}}{{70}}}}"])


def crocs_t1(m, bud):
    """Table 1 CROCS (signature) at seed 42: mean and sd across the held-out sets"""
    return steer_agg(m, lambda d: steer(m, d, "carp", "signature", BUD_S[bud]))[:2]


def r2_held(m, method, alpha, side="attack"):
    """mean and sd across the held-out sets of an r2 condition (seed 42)"""
    r = R2ROWS.get((m, method, alpha))
    if r is None:
        return None, None
    return agg([float(r[f"asr_{d}"]) for d, _ in STEER_DS])


def build():
    return dict(MACROS=macros(), AGG_PROBING=aggregated("probing"), AGG_STEERING=aggregated("steering"))


if __name__ == "__main__":
    b = build()
    print(b["AGG_STEERING"][:4000])
