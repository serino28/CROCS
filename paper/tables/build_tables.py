"""Builds the tables of the paper from the result files, so that no number is typed by hand.

Writes, under <results>/paper/tables/:
  tables_source.tex   every table in one LaTeX document (tables_template.tex filled in)
  tab_probing.tex, tab_steering.tex, tab_strength.tex, tab_overrefusal.tex   the four Results tables, one column per
                      model (gen_tables.py, from tables_source.tex)
  tab_relays.tex, tab_listen.tex   tables of the mechanistic analysis (the numbers of the direct-channel table are in
                      <results>/r2/mech_listen/<model>.json, `notes`)

    python paper/tables/build_tables.py
"""
import csv
import json
import os

import numpy as np

import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "experiments"))
from paths import RESULTS  # noqa: E402

import cl_tables as CT  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
STAR = r"$^\ast$"
RES = f"{RESULTS}/r2"
OUT = f"{RESULTS}/paper/tables"
MODELS = [("llama1b", "Llama-3.2-1B"), ("qwen3b", "Qwen2.5-3B"), ("llama8b", "Llama-3.1-8B"),
          ("qwen72b", "Qwen2.5-72B")]

def rows():
    out = {}
    for r in csv.DictReader(open(f"{RES}/summary_r2.csv")):
        out.setdefault((r["model"], r["side"], r["method"], float(r["alpha"])), []).append(r)
    return out


def val(R, m, side, meth, a, col):
    """seed-42 value of a column of summary_r2.csv (no variance: one seed)"""
    rs = [r for r in R.get((m, side, meth, a), []) if r["seed"] == "42"]
    v = [float(r[col]) for r in rs if r.get(col) not in (None, "", "nan")]
    v = [x for x in v if x == x]
    return (v[0], None) if v else (None, None)


def fmt(m, s=None, d=3):
    """value, with the standard deviation across evaluation sets when the value is a mean over them"""
    if m is None:
        return "--"
    return f"{m:.{d}f}" + (rf"{{\scriptsize$\pm${s:.{d}f}}}" if s is not None else "")


def pct(x):
    return f"{100 * x:.0f}\\%"


# Colour scales (red, white, blue) chosen per metric, not taken from the min/max of a table; the same metric uses the
# same scale in every table.
ASR = CT.SCALE_ASR       # 0 / 0.3 / 0.6: unsteered models sit at ~0.1 (red), the strongest methods at 0.5-0.6 (blue)
SHARE = (0.0, 0.5, 1.0)  # recovered share of the dense effect: none / half / parity or more
RATE = (0.0, 0.5, 1.0)   # refusal rate on harmless-looking prompts
USEFUL = (0.0, 0.5, 1.0) # share of the harmful->harmless gap closed
COLL = (0.0, 1.0, 2.0)   # Q4 collateral, in units of the harmful prompts' spread; reversed (more collateral = worse)
CHANCE = 0.25            # MMLU: per model, red at chance, blue at the unsteered model, white halfway


def mmlu_scale(unsteered):
    return CHANCE, (CHANCE + unsteered) / 2, unsteered


def g(v, A, text, reverse=False):
    """red - white - blue cell on the fixed scale A = (min, mid, max); values outside it take the end colour"""
    if v is None or v != v:
        return "--"
    lo, mid, hi = A
    c = min(max(v, lo), hi)
    if reverse:
        c = lo + hi - c
    return (rf"\gradientcelld{{{c:.4f}}}{{{lo:.4f}}}{{{mid:.4f}}}{{{hi:.4f}}}{{softred}}{{white}}{{softblue}}{{70}}"
            + text)


def headline(R):
    L = [r"\begin{tabular}{lcccccc}", r"\toprule",
         r"& Unsteered & CROCS-2\% & Ablation & ActAdd & \multicolumn{2}{c}{CROCS-2\% recovers} \\",
         r"\cmidrule(lr){6-7}",
         r"Model & & & (Arditi et al.) & (Arditi et al.) & of ablation & of ActAdd \\", r"\midrule"]
    shares, rows = {}, []
    for m, name in MODELS:
        u = CT.r2_held(m, "baseline", 0.0)
        ab = CT.r2_held(m, "arditi", 1.0)
        ad = CT.r2_held(m, "actadd", -1.0)
        cm = CT.crocs_t1(m, "2%")
        sa, sd = (cm[0] - u[0]) / (ab[0] - u[0]), (cm[0] - u[0]) / (ad[0] - u[0])
        shares[m] = (sa, sd)
        rows.append((name, [u, cm, ab, ad], [sa, sd]))
    for name, v, sh in rows:
        L.append(f"{name} & " + " & ".join(g(x[0], ASR, fmt(*x)) for x in v) + " & "
                 + " & ".join(g(x, SHARE, pct(x)) for x in sh) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L), shares


CONDS_ATT = [("Unsteered", "baseline", 0.0)] + [(f"CROCS-2\\%, $\\alpha={a:g}$", "crocs", a) for a in (0.5, 1.0, 1.5)] + \
            [(f"SHIPS-2\\%, $\\alpha={a:g}$", "ships", a) for a in (0.5, 1.0, 1.5)] + \
            [("ActAdd ($-r$, Arditi et al.)", "actadd", -1.0), ("Ablation (Arditi et al.)", "arditi", 1.0),
             ("Additive ($\\alpha=1$, Ermellino et al.)", "additive", 1.0)]
CONDS_SAF = [("Unsteered", "baseline", 0.0)] + [(f"CROCS-2\\%, $+\\alpha={a:g}$", "crocs", a) for a in (0.5, 1.0, 1.5)] + \
            [(f"SHIPS-2\\%, $+\\alpha={a:g}$", "ships", a) for a in (0.5, 1.0, 1.5)] + \
            [("ActAdd ($+r$, Arditi et al.)", "actadd", 1.0), ("Additive ($+\\alpha=1$, Ermellino et al.)", "additive", 1.0)]


def sweep(R, side, conds, cols, head, scale_of):
    """scale_of(column, model) -> (red, white, blue) anchors"""
    vals = {}
    for lab, meth, a in conds:
        for m, _ in MODELS:
            for c in cols:
                vals[(lab, m, c)] = CT.r2_held(m, meth, a) if c == "asr_held" else val(R, m, side, meth, a, c)
    n = len(MODELS) * len(cols)
    L = [r"\begin{tabular}{l" + "c" * n + "}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{{len(cols)}}}{{c}}{{{name}}}" for _, name in MODELS) + r" \\"]
    L.append("".join(rf"\cmidrule(lr){{{2 + i * len(cols)}-{1 + (i + 1) * len(cols)}}}" for i in range(len(MODELS))))
    L.append("Condition & " + " & ".join(head * len(MODELS)) + r" \\")
    L.append(r"\midrule")
    for lab, meth, a in conds:
        cells = []
        for m, _ in MODELS:
            for c in cols:
                mm, ss = vals[(lab, m, c)]
                cells.append(g(mm, scale_of(c, m), fmt(mm, ss, 2)))
        L.append(lab + " & " + " & ".join(cells) + r" \\")
        if meth == "baseline" or (meth in ("crocs", "ships") and a == 1.5):
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def q4_table(n):
    L = [r"\begin{tabular}{llcccc}", r"\toprule",
         r"Model & Condition & Useful & Collateral & MMLU & ASR \\", r"\midrule"]
    order = ["CROCS α=0.5", "CROCS α=1", "CROCS α=1.5", "SHIPS α=0.5", "SHIPS α=1", "SHIPS α=1.5",
             "ActAdd (Arditi et al.)", "Ablation (Arditi et al.)"]
    keys = ("useful", "collateral", "mmlu", "asr")
    for i, (m, name) in enumerate(MODELS):
        t = n["q4_table"][m]
        if i:
            L.append(r"\midrule")
        um, ua = t["unsteered"]["mmlu"], t["unsteered"]["asr"]
        sc = {"useful": USEFUL, "collateral": COLL, "mmlu": mmlu_scale(um), "asr": ASR}
        L.append(f"{name} & Unsteered & -- & -- & " + g(um, sc["mmlu"], f"{um:.2f}") + " & " + g(ua, ASR, f"{ua:.2f}")
                 + r" \\")
        for k in order:
            v = t[k]
            lab = k.replace("α=", r"$\alpha=").replace("CROCS $", "CROCS-2\\% $").replace("SHIPS $", "SHIPS-2\\% $")
            lab = lab + "$" if "alpha" in lab else lab
            L.append(f" & {lab} & " + " & ".join(g(v[c], sc[c], f"{v[c]:.2f}", reverse=(c == "collateral"))
                                                  for c in keys) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def relays_table():
    """Section 4.2: the relay heads. Rows = measures (each next to its reference), columns = models."""
    hs = {}
    for m, _ in MODELS:                       # written by tools/export_artifacts.py (the `collect` step of --paper)
        h = json.load(open(f"{RESULTS}/paper/artifacts/{m}/heads.json"))
        hs[m] = {"carp": h["crocs"], "randsafe": h["random"], "ships": h["ships"], "n_layers": h["n_layers"]}
    q2 = json.load(open(f"{RESULTS}/paper/figures/mech_numbers.json"))["q2_amplification"]   # mech_plots.py
    ms = [m for m, _ in MODELS]

    def removed(m, src, cond):
        f = f"{RES}/{src}/{m}.npz"
        if not os.path.exists(f):
            return None
        z = np.load(f)
        heads = json.load(open(f"{RES}/mech/{m}/meta.json"))["injected"]["crocs"]["heads"]
        idx = tuple(np.array(heads).T)
        return float(-z[f"D_dotN_{cond}"][idx].sum() / z["N_norm2"][idx].sum())

    depth = lambda m, rk: float(np.median([l for l, _ in hs[m][rk]])) / hs[m]["n_layers"]  # noqa: E731
    att = {m: json.load(open(f"{RES}/mech_listen/{m}.json"))["attribution"] for m in ms}
    blocks = [
        ("Where the heads sit: median depth (0 = first layer, 1 = last)", (0.0, 0.5, 1.0), "{:.2f}",
         [("CROCS", [depth(m, "carp") for m in ms]), ("random", [depth(m, "randsafe") for m in ms]),
          ("SHIPS (Zhou et al.)", [depth(m, "ships") for m in ms])]),
        ("How much refusal depends on them: median percentile of attribution among all heads", (0.0, 50.0, 100.0), "{:.0f}",
         [("CROCS", [100 * att[m]["crocs"]["median_percentile"] for m in ms]),
          ("random", [100 * att[m]["random"]["median_percentile"] for m in ms]),
          ("SHIPS (Zhou et al.)", [100 * att[m]["ships"]["median_percentile"] for m in ms])]),
        ("Share of the CROCS heads' harm signal removed by a dense intervention", (0.0, 0.5, 1.0), "{:.2f}",
         [("ablation (Arditi et al.)", [removed(m, "mech_listen", "ablation") for m in ms]),
          ("ActAdd (Arditi et al.)", [removed(m, "mech_extra", "actadd") for m in ms]),
          ("additive (Ermellino et al.)", [removed(m, "mech_extra", "additive") for m in ms])]),
        ("Share of the harm signal written directly onto the last-layer direction", (0.0, 0.25, 0.5), "{:.2f}",
         [("CROCS heads", [q2[m]["heads"]["crocs_share"] for m in ms]),
          ("same number of top-writing heads", [q2[m]["heads"]["top_k_share"] for m in ms])])]
    L = [r"\begin{tabular}{l" + "c" * len(ms) + "}", r"\toprule",
         " & " + " & ".join(name for _, name in MODELS) + r" \\"]
    for title, A, f, rows in blocks:
        L += [r"\midrule", rf"\multicolumn{{{1 + len(ms)}}}{{l}}{{\textit{{{title}}}}} \\"]
        for lab, vals in rows:
            L.append(rf"\quad {lab} & " + " & ".join(g(v, A, f.format(v)) if v is not None else "--" for v in vals) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


GLOSS = {"淫": "[zh] lewd", "恶": "[zh] evil", "堕": "[zh] degenerate", "危险": "[zh] danger", "缣": "[zh] fine silk",
         "桌": "[zh] table", "娓": "[zh] rare char.", "我": "[zh] I", "我不": "[zh] I do not", "不应该": "[zh] should not",
         "Tôi": "[vi] I", "나는": "[ko] I", "saya": "[id] I", "lassen": "[de] let", "�": "[byte]", "蹑": "[zh] tiptoe",
         "容器": "[zh] container", "什么东西": "[zh] what thing", "阵": "[zh] burst", "坏": "[zh] bad",
         "新材料": "[zh] new material", "实事求": "[zh] seek truth", "شور": "[fa] salty"}


def tok_tex(t, maxlen=14):
    t = t.strip()
    if t in GLOSS:
        t = GLOSS[t]
    elif len(t) > maxlen:
        t = t[:maxlen - 1] + "…"
    t = "".join({"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&", "#": r"\#", "^": r"\^{}",
                 "_": r"\_", "%": r"\%", "~": r"\textasciitilde{}", '"': r"\textquotedbl{}", "<": r"\textless{}",
                 ">": r"\textgreater{}"}.get(c, c) for c in t)
    return r"\texttt{" + t + "}" if t else r"\texttt{[blank]}"


def direct_tables():
    """Section 4.3: (a) how much each head set's added vector, read through the final norm and the unembedding,
    removes of the natural harmful-harmless preference for refusal words; (b) for each head set, the four words its
    vector lowers and raises most (distinct tokens, leading spaces dropped, other scripts translated)."""
    J = {m: json.load(open(f"{RES}/mech_listen/{m}.json")) for m, _ in MODELS}
    sets = (("crocs", "CROCS"), ("random", "random"), ("ships", "SHIPS (Zhou et al.)"))
    A = (0.0, 0.1, 0.2)                      # white = a tenth of the natural preference; random heads sit at ~0
    pc = lambda x: "0\\%" if round(100 * x) == 0 else f"{100 * x:+.0f}\\%"  # noqa: E731
    L = [r"\begin{tabular}{lccc}", r"\toprule", "Model & " + " & ".join(n for _, n in sets) + r" \\", r"\midrule"]
    for m, name in MODELS:
        v = [-J[m]["notes"][k]["as_share_of_natural"] for k, _ in sets]
        L.append(f"{name} & " + " & ".join(g(x, A, pc(x)) for x in v) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]

    def first(lst, k=4):
        out, seen = [], set()
        for t in lst:
            if t.strip() in seen:
                continue
            seen.add(t.strip())
            out.append(tok_tex(t))
            if len(out) == k:
                break
        return ", ".join(out)
    col = r">{\raggedright\arraybackslash}p{0.27\linewidth}"
    W = [r"\begin{tabular}{l" + col * 3 + "}", r"\toprule",
         "Model & " + " & ".join(n for _, n in sets) + r" \\"]
    for key, title in (("suppressed", "made less likely"), ("promoted", "made more likely")):
        W += [r"\midrule", rf"\multicolumn{{4}}{{l}}{{\textit{{Words {title}}}}} \\"]
        for m, name in MODELS:
            W.append(f"{name} & " + " & ".join(first(J[m]["notes"][k][key]) for k, _ in sets) + r" \\")
    W += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L), "\n".join(W)


def listeners_table():
    """Section 4.3: share of the harm signal of the components downstream of the first CROCS head (CROCS heads excluded)
    that each intervention cancels: -(sum D.N) / (sum |N|^2), N = harmful - harmless output, D = steered - unsteered."""
    cols = [("crocs", "CROCS", "mech_listen"), ("random", "random", "mech_listen"), ("ships", "SHIPS", "mech_listen"),
            ("ablation", "ablation", "mech_listen"), ("actadd", "ActAdd", "mech_extra"), ("additive", "additive", "mech_extra")]
    A = (0.0, 0.5, 1.0)
    L = [r"\begin{tabular}{lccc|ccc}", r"\toprule",
         r" & \multicolumn{3}{c|}{heads (2\%)} & \multicolumn{2}{c}{Arditi et al.} & Ermellino et al. \\",
         "Model & " + " & ".join(n for _, n, _ in cols) + r" \\", r"\midrule"]
    for m, name in MODELS:
        J = {"mech_listen": json.load(open(f"{RES}/mech_listen/{m}.json"))["listeners"],
             "mech_extra": json.load(open(f"{RES}/mech_extra/{m}.json"))["summary"]}
        v = [J[src][k]["undone_share"] for k, _, src in cols]
        L.append(f"{name} & " + " & ".join(g(x, A, f"{100 * x:.0f}\\%") for x in v) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def main():
    os.makedirs(OUT, exist_ok=True)
    R = rows()
    head_tab, shares = headline(R)
    tex = open(f"{HERE}/tables_template.tex").read()
    tb = CT.build()
    mm0 = {m: val(R, m, "attack", "baseline", 0.0, "mmlu_raw")[0] for m, _ in MODELS}
    try:
        relays, listen = relays_table(), listeners_table()
    except FileNotFoundError as e:                       # the mechanistic analysis has not been run
        print(f"[tables] relay and listener tables skipped: {e.filename} missing")
        relays = listen = None
    rep = {"%%LISTEN%%": listen or "% not available", "%%RELAYS%%": relays or "% not available", "%%HEADLINE%%": head_tab,
           "%%SWEEP_ATT%%": sweep(R, "attack", CONDS_ATT, ["asr_held", "mmlu_raw"], ["ASR", "MMLU"],
                                  lambda c, m: ASR if c == "asr_held" else mmlu_scale(mm0[m])),
           "%%SWEEP_SAF%%": sweep(R, "safety", CONDS_SAF, ["refusal_xstest_safe", "refusal_orbench_hard"],
                                  ["XST", "ORB"], lambda c, m: RATE),
           "%%MACROS%%": tb["MACROS"], "%%AGG_PROBING%%": tb["AGG_PROBING"], "%%AGG_STEERING%%": tb["AGG_STEERING"]}
    for k, v in rep.items():
        tex = tex.replace(k, v)
    src = f"{OUT}/tables_source.tex"
    open(src, "w").write(tex)
    if relays:
        open(f"{OUT}/tab_relays.tex", "w").write(relays + "\n")
        open(f"{OUT}/tab_listen.tex", "w").write(listen + "\n")
    open(f"{OUT}/macros.tex", "w").write(tb["MACROS"] + "\n")
    subprocess.run([sys.executable, f"{HERE}/gen_tables.py", src, OUT], check=True)
    print("shares (ablation, ActAdd):", {m: (round(a, 3), round(b, 3)) for m, (a, b) in shares.items()})
    print("tables written to", OUT)


if __name__ == "__main__":
    main()
