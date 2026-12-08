"""Figures and table for the mechanistic analysis (approved structure, four questions), from the
outputs of mech_geometry.py. One message per figure, at most four series per panel, one panel per
model, fixed colours, one scale everywhere: the refusal score, 0 = where harmless prompts sit,
1 = where harmful prompts sit, on the direction that separates them at that layer.

    python paper/figures/mech_plots.py      # reads <results>/r2, writes <results>/paper/figures

Fig 1 (Q1)  where each intervention acts: refusal score of the harmful prompts, layer by layer
Fig 2 (Q2)  why few heads suffice: share of the shift the heads write directly vs what the model adds
Fig 3 (Q3)  why over-refusal: per-prompt refusal score at the last layer
Table (Q4)  when steering breaks the model: useful vs collateral displacement, MMLU, ASR
Every number is also written to mech_numbers.json.
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "experiments"))
from paths import RESULTS  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402
from matplotlib.transforms import Affine2D, ScaledTranslation  # noqa: E402

MODELS = [("llama1b", "Llama-1B"), ("qwen3b", "Qwen-3B"), ("llama8b", "Llama-8B"),   # the CL paper's short names
          ("qwen72b", "Qwen-72B")]
# fixed colours, shared with the schematic (mech_schematic.py) and the worked example (mech_example_circuit.py): red and
# blue only for harmful / harmless, gold only for CROCS and its heads, warm greys for everything else (checked with the
# dataviz palette validator); every series also has a direct label or a distinct line style
C = dict(harmless="#2a78d6", harmful="#e34948", crocs="#eda100", crocs_light="#f6d58a", arditi="#52514e", actadd="#7a4fb5", additive="#3d8b3d",
         ink="#0b0b0b", ink2="#52514e", muted="#898781", grid="#e1e0d9", panel="#f3f2ed", line="#b4b2a9")
W = 6.5                                   # figure width, inches (figures not in the CL paper)
TEXTW = 32 * 12 / 72.0                    # the CL class's \textwidth (32pc), inches: the paper's figures are drawn at the
                                          # size they are printed, included at width=\linewidth, so the type sizes below
                                          # are the printed ones
FONT = "Arial"                            # the paper's sans (helvet) and the worked example's font
FS = dict(title=7.5, sub=6.3, label=7.0, tick=6.3, legend=6.5, chip=5.8)
MIN_SEP = 0.1                             # not drawn where harmful and harmless are not separated (the
                                          # embedding of the last token, identical template token for all)

plt.rcParams.update({"font.family": FONT, "font.size": FS["label"], "axes.titlesize": FS["title"],
                     "axes.labelsize": FS["label"], "legend.fontsize": FS["legend"], "xtick.labelsize": FS["tick"],
                     "ytick.labelsize": FS["tick"], "axes.edgecolor": C["line"], "axes.linewidth": 0.6,
                     "xtick.color": C["ink2"], "ytick.color": C["ink2"], "axes.labelcolor": C["ink2"],
                     "text.color": C["ink"], "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "figure.titlesize": 8.5, "legend.fancybox": True})


def text_w(s, fs, weight="normal"):
    """printed width of a string, points"""
    return TextPath((0, 0), s, prop=FontProperties(family=FONT, size=fs, weight=weight)).get_extents().width if s else 0.0


def minus(s):
    return s.replace("-", "−")


def panel(ax, name, sub=None, grid="y"):
    """one model's panel, in the look of the schematic's boxes and the worked example's chips: warm grey ground, white
    grid, no frame, bold title on the left with a muted note after it"""
    ax.set_facecolor(C["panel"])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.grid(axis=grid, color="white", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=2.5)
    if name:
        t = ax.set_title(name, loc="left", fontsize=FS["title"], weight="bold", color=C["ink"], pad=4)
        if sub:
            ax.annotate(sub, xy=(1, 0), xycoords=t, xytext=(3.5, 0), textcoords="offset points", fontsize=FS["sub"],
                        color=C["muted"], ha="left", va="bottom")


def relay_ticks(ax, xs):
    for x in xs:
        ax.plot([x, x], [0.0, 0.055], color=C["crocs"], lw=1.1, transform=ax.get_xaxis_transform(),
                solid_capstyle="butt", zorder=2)


def swatch(color, lw=1.4, ls="-"):
    return dict(color=color, lw=lw, ls=ls)


def chip(ax, rows, x, y, ha="left", va="top", head=None, fs=FS["chip"], rowh=6.5, pad=3.2, gap=4.5, sw=8.0):
    """a small white table inside a panel (the numbers the text cites), laid out in points from an anchor (x, y) in axes
    fraction. rows: (swatch or None, label, *values); head: (title over the labels, *column heads), a column head being
    text or a swatch. Labels left-aligned, values right-aligned, all text in ink: the swatch carries the identity."""
    fig = ax.figure
    T = Affine2D().scale(1 / 72) + fig.dpi_scale_trans + ScaledTranslation(x, y, ax.transAxes)
    nv = len(rows[0]) - 2
    has_sw = any(r[0] for r in rows)
    cw = lambda c, wt="normal": sw if isinstance(c, dict) else text_w(c, fs, wt)  # noqa: E731
    xl = pad + (sw + 2.5 if has_sw else 0)
    lab_w = max(text_w(r[1], fs) for r in rows)
    vw = [max(cw(r[2 + i]) for r in rows) for i in range(nv)]
    if head:
        vw = [max(w, cw(h)) for w, h in zip(vw, head[1:])]
        lab_w = max(lab_w, text_w(head[0], fs, "bold") - (xl - pad))
    right = []
    xr = xl + lab_w
    for w in vw:
        xr += gap + w
        right.append(xr)
    Wd = xr + pad
    n = len(rows) + (1 if head else 0)
    Ht = 2 * pad + n * rowh - 1.0
    ox = 0.0 if ha == "left" else -Wd
    oy = -Ht if va == "top" else 0.0
    ax.add_artist(FancyBboxPatch((ox, oy), Wd, Ht, boxstyle="round,pad=0,rounding_size=2.2", transform=T, fc="white",
                                 ec="none", zorder=6, clip_on=False))

    def put(c, xx, yy, align, wt="normal", color=C["ink"]):
        if isinstance(c, dict):
            x0 = xx if align == "left" else xx - sw
            ax.add_artist(Line2D([ox + x0, ox + x0 + sw], [yy, yy], transform=T, color=c["color"], lw=c["lw"],
                                 ls=c["ls"], solid_capstyle="butt", zorder=7, clip_on=False))
        elif c:
            ax.text(ox + xx, yy, c, transform=T, fontsize=fs, ha=align, va="center_baseline", color=color,
                    weight=wt, zorder=7, clip_on=False)

    k = 0
    if head:
        yy = oy + Ht - pad - 0.5 * rowh
        put(head[0], pad, yy, "left", "bold")
        for c, r in zip(head[1:], right):
            put(c, r, yy, "right", color=C["ink2"])
        k = 1
    for r in rows:
        yy = oy + Ht - pad - (k + 0.5) * rowh
        if r[0]:
            put(r[0], pad, yy, "left")
        put(r[1], xl, yy, "left")
        for c, rr in zip(r[2:], right):
            put(c, rr, yy, "right")
        k += 1


def legend(fig, handles, y=1.0, ncol=None, x=0.5, loc="upper center"):
    lg = fig.legend(handles=handles, loc=loc, ncol=ncol or len(handles), bbox_to_anchor=(x, y), frameon=True,
                    facecolor="white", edgecolor=C["line"], framealpha=1.0, fontsize=FS["legend"], handlelength=1.9,
                    columnspacing=1.3, handletextpad=0.55, borderpad=0.55, labelspacing=0.35)
    lg.get_frame().set_linewidth(0.5)
    return lg


# ------------------------------------------------------------------------------------------ data

def load(root, m):
    d = f"{root}/{m}"
    if not os.path.exists(f"{d}/meta.json"):
        return None
    meta = json.load(open(f"{d}/meta.json"))
    z = {f[:-4]: dict(np.load(f"{d}/{f}")) for f in os.listdir(d) if f.endswith(".npz")}
    meta["dirs"] = z.pop("directions")
    meta["il"] = meta["positions"].index(-1)          # last prompt token: where the answer starts
    return meta, z


def summary(path):
    """seed-42 rows of summary_r2.csv: (model, side, method, alpha) -> row"""
    out = {}
    for r in csv.DictReader(open(path)):
        if r["seed"] == "42":
            out[(r["model"], r["side"], r["method"], float(r["alpha"]))] = r
    return out


def num(row, k):
    try:
        return float(row[k]) if row and row.get(k) not in (None, "", "nan") else None
    except ValueError:
        return None


def separation(meta, z):
    """per layer: |mu_harmful - mu_harmless| / RMS spread of the harmful prompts (last token)"""
    p, h = meta["il"], z["harmful__natural"]
    rms = np.sqrt(np.maximum(h["meansq"][:, p] - (h["mean"][:, p, :] ** 2).sum(-1), 1e-12))
    return meta["dirs"]["gap_norm"][:, p] / rms


def score_mean(meta, z, k):
    """mean refusal score of condition k at every layer (last token)"""
    p = meta["il"]
    dirs, gap = meta["dirs"]["dirs"][:, p, :], meta["dirs"]["gap_norm"][:, p]
    mu0 = z["harmless__natural"]["mean"][:, p, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((z[k]["mean"][:, p, :] - mu0) * dirs).sum(-1) / gap


def score_final(meta, z, k):
    """per-prompt refusal score at the last layer (final-norm input, last token)"""
    p = meta["il"]
    x = z[k]["proj_layer"][:, -1, p]
    x0 = z["harmless__natural"]["proj_layer"][:, -1, p].mean()
    return (x - x0) / meta["dirs"]["gap_norm"][-1, p]


def kde(x, grid):
    bw = 1.06 * x.std() * len(x) ** -0.2
    return np.exp(-0.5 * ((grid[:, None] - x[None, :]) / bw) ** 2).sum(1) / (len(x) * bw * np.sqrt(2 * np.pi))


def save(fig, out, name, tight=True):
    """tight=False: the CL paper's figures, saved at exactly the size they are drawn (the text width)"""
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}/{name}.{ext}", dpi=220, **(dict(bbox_inches="tight") if tight else {}))
    plt.close(fig)


# ------------------------------------------------------------------------------------------ Fig 1

def additive_score(m):
    """harm score layer by layer under the additive baseline (Ermellino et al.'s direction), from mech_extra.py; scaled
    by the same run's unsteered harmful score so that both come from one set of forward passes"""
    f = f"{RESULTS}/r2/mech_extra/{m}.npz"
    if not os.path.exists(f):
        return None
    z = np.load(f)
    return z["score_additive"] / z["score_natural"]


def fig1(data, out):
    """one row of panels, one per model; shared axis labels; thin reference lines at the harmful (1) and harmless (0)
    level; one tick per layer holding a CROCS head; the values at the last layer in a small table in each panel; one
    legend box on top."""
    add = {m: additive_score(m) for m, *_ in data}
    with_add = all(v is not None for v in add.values())
    fig, axes = plt.subplots(1, len(data), figsize=(TEXTW, 2.5), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.165, top=0.745, wspace=0.09)
    nums = {}
    for j, (m, name, meta, z) in enumerate(data):
        ax = axes[j]
        L = meta["n_layers"]
        x = np.arange(L + 1) / L
        ok = separation(meta, z) >= MIN_SEP
        cro = np.where(ok, score_mean(meta, z, "harmful__crocs_a-1"), np.nan)
        abl = np.where(ok, score_mean(meta, z, "harmful__ablation"), np.nan)
        act = np.where(ok, score_mean(meta, z, "harmful__actadd_a-1"), np.nan)
        hl = sorted({l for l, _ in meta["injected"]["crocs"]["heads"]})
        panel(ax, name, f"{L} layers")
        relay_ticks(ax, [l / L for l in hl])
        ax.axhline(1, color=C["harmful"], lw=0.9, zorder=1)
        ax.axhline(0, color=C["harmless"], lw=0.9, zorder=1)
        ax.plot(x, abl, color=C["arditi"], lw=1.2, zorder=3)
        ax.plot(x, act, color=C["actadd"], lw=1.2, zorder=3)
        if with_add:
            ax.plot(x, np.where(ok, add[m], np.nan), color=C["additive"], lw=1.2, zorder=3)
        ax.plot(x, cro, color=C["crocs"], lw=2.1, zorder=4)
        ax.set_xlim(0, 1)
        ax.set_ylim(-2.05, 1.32)
        ax.set_yticks([-1, -0.5, 0, 0.5, 1])
        ax.set_yticklabels(["−1", "", "0", "", "1"])
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        if j == 0:
            ax.text(0.025, 1.045, "harmful", color=C["harmful"], fontsize=FS["sub"], va="bottom", zorder=5)
            ax.text(0.025, 0.045, "harmless", color=C["harmless"], fontsize=FS["sub"], va="bottom", zorder=5)
        heads_l = np.array([l for l, _ in meta["injected"]["crocs"]["heads"]])
        f0 = hl[0]
        # values at the last layer, printed in the panel (CL paper: every number cited in the text is in a figure)
        vals = [(swatch(C["crocs"], 2.1), "CROCS", cro[-1]), (swatch(C["arditi"]), "ablation", abl[-1]),
                (swatch(C["actadd"]), "ActAdd", act[-1])] + ([(swatch(C["additive"]), "additive", add[m][-1])] if with_add else [])
        chip(ax, [(s, lab, minus(f"{v:.2f}")) for s, lab, v in vals], 0.975, 0.075, ha="right", va="bottom",
             head=("last layer", ""), rowh=6.1, pad=2.7)
        nums[m] = dict(crocs_final=float(cro[-1]), ablation_final=float(abl[-1]), actadd_final=float(act[-1]),
                       additive_final=(float(add[m][-1]) if add[m] is not None else None),
                       ablation_at_first_crocs_layer=float(abl[f0]), actadd_at_first_crocs_layer=float(act[f0]),
                       crocs_at_arditi_layer=float(cro[meta["arditi_layer"]]),
                       ablation_at_arditi_layer=float(abl[meta["arditi_layer"]]),
                       crocs_head_layers=hl, n_layers=L, arditi_layer=meta["arditi_layer"],
                       first_separated_layer=int(np.argmax(ok)),
                       crocs_heads_in_last_half=float(np.mean(heads_l >= L / 2)),
                       crocs_heads_after_arditi_layer=float(np.mean(heads_l >= meta["arditi_layer"])))
    fig.supxlabel("depth in the network (0 = first layer, 1 = last)", fontsize=FS["label"], color=C["ink2"], y=0.035)
    fig.supylabel("harm score", fontsize=FS["label"], color=C["ink2"], x=0.012)
    hs = [Line2D([], [], color=C["crocs"], lw=2.1, label="CROCS, 2% of heads"),
          Line2D([], [], color=C["arditi"], lw=1.2, label="ablation (Arditi et al.)"),
          Line2D([], [], color=C["actadd"], lw=1.2, label="ActAdd (Arditi et al.)")]
    if with_add:
        hs.append(Line2D([], [], color=C["additive"], lw=1.2, label="additive (Ermellino et al.)"))
    hs.append(Line2D([], [], color=C["crocs"], marker="|", ms=6, mew=1.1, lw=0, label="layers holding CROCS heads"))
    legend(fig, hs, ncol=3)
    save(fig, out, "fig1_where_it_acts", tight=False)
    return nums


def fig_who_responds(out):
    """Section 4.3: cumulative contribution, from the bottom of the network up, to the harm score read at the last layer
    (share of the harmful-harmless gap), split into the MLPs, the attention heads (relay heads excluded) and the relay
    heads; solid = unmodified model (harmful - harmless), dashed = under CROCS. At depth 1 the three curves add up to the
    last-layer harm score (1 unmodified; the end point of Figure 'where' under CROCS). One row, as Figure 'where'.
    Components in warm greys as in the worked example (MLP boxes, head chips), relays in gold; the part of the MLPs'
    contribution that CROCS cancels is shaded in the harmless blue (blue = towards harmless, as everywhere else)."""
    here = os.path.dirname(os.path.abspath(__file__))
    col = dict(mlp=C["ink2"], att="#a19f96", relay=C["crocs"])          # validated: dataviz palette checker
    dash = (0, (3, 1.6))
    fig, axes = plt.subplots(1, len(MODELS), figsize=(TEXTW, 2.55), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.16, top=0.725, wspace=0.09)
    nums = {}
    for j, (m, name) in enumerate(MODELS):
        ax = axes[j]
        z = np.load(f"{RESULTS}/r2/mech_listen/{m}.npz")
        H = json.load(open(f"{RESULTS}/r2/mech_listen/{m}.json"))["n_heads"]
        heads = json.load(open(f"{RESULTS}/r2/mech/{m}/meta.json"))["injected"]["crocs"]["heads"]
        N, D = z["N_along"], z["D_along_crocs"]
        L = N.shape[0]
        rel = np.zeros((L, H + 1), bool)
        for l, h in heads:
            rel[l, h] = True
        att = np.zeros((L, H + 1), bool)
        att[:, :H] = True
        att &= ~rel
        part = {"mlp": (N[:, H], N[:, H] + D[:, H]),
                "att": ((N * att).sum(1), ((N + D) * att).sum(1)),
                "relay": ((N * rel).sum(1), ((N + D) * rel).sum(1))}
        x = np.arange(L + 1) / L                                      # output of layer l sits at depth (l + 1) / L
        cum = {k: (np.r_[0, np.cumsum(a)], np.r_[0, np.cumsum(b)]) for k, (a, b) in part.items()}
        panel(ax, name, f"{L} layers")
        relay_ticks(ax, [(l + 0.5) / L for l in sorted({l for l, _ in heads})])
        ax.fill_between(x, cum["mlp"][1], cum["mlp"][0], color=C["harmless"], alpha=0.16, lw=0, zorder=1)
        ax.axhline(0, color=C["line"], lw=0.7, zorder=1)
        for k in ("att", "relay", "mlp"):
            ax.plot(x, cum[k][0], color=col[k], lw=1.4, zorder=3)
            ax.plot(x, cum[k][1], color=col[k], lw=1.4, ls=dash, zorder=3)
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.2, 1.04)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_yticklabels(["0", "", "0.5", "", "1"])
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        e = {k: (float(v[0][-1]), float(v[1][-1])) for k, v in cum.items()}
        nums[m] = e
        f = lambda v: minus(f"{v:.2f}")  # noqa: E731
        chip(ax, [(None, "MLPs", f(e["mlp"][0]), f(e["mlp"][1])),
                  (None, "attention", f(e["att"][0]), f(e["att"][1])),
                  (None, "relays", f(e["relay"][0]), f(e["relay"][1]))],
             0.03, 0.97, head=("last layer", swatch(C["ink2"], 1.2), swatch(C["ink2"], 1.2, dash)))
    fig.supxlabel("depth in the network (0 = first layer, 1 = last)", fontsize=FS["label"], color=C["ink2"], y=0.035)
    fig.supylabel("harm score written up to that depth", fontsize=FS["label"], color=C["ink2"], x=0.012)
    hs = [Line2D([], [], color=col["mlp"], lw=1.4, label="MLPs"),
          Line2D([], [], color=col["att"], lw=1.4, label="attention heads"),
          Line2D([], [], color=col["relay"], lw=1.4, label="relay heads"),
          Line2D([], [], color=C["crocs"], marker="|", ms=6, mew=1.1, lw=0, label="layers holding relay heads"),
          Line2D([], [], color=C["ink2"], lw=1.2, label="unmodified"),
          Line2D([], [], color=C["ink2"], lw=1.2, ls=dash, label="under CROCS"),
          Patch(color=C["harmless"], alpha=0.16, lw=0, label="cancelled by the MLPs")]
    legend(fig, hs, ncol=4)
    save(fig, out, "fig3_who_responds", tight=False)
    return nums


def fig_same_end(out):
    """Section 4.4: how much less harm score the MLPs write under each intervention, added up from the bottom of the
    network (same measure as the MLP curves of Figure 'who', as a reduction): CROCS, the three dense interventions, the
    random heads. Curves that climb at the same depths by the same amount = the same MLPs change by the same amount."""
    here = os.path.dirname(os.path.abspath(__file__))
    fig, axes = plt.subplots(1, len(MODELS), figsize=(TEXTW, 2.45), sharey=True)
    fig.subplots_adjust(left=0.1, right=0.995, bottom=0.165, top=0.735, wspace=0.09)
    rdash = (0, (2.5, 1.5))
    series = [("random", "random heads", C["muted"], 1.1, rdash), ("additive", "additive (Ermellino et al.)", C["additive"], 1.2, "-"),
              ("actadd", "ActAdd (Arditi et al.)", C["actadd"], 1.2, "-"), ("ablation", "ablation (Arditi et al.)", C["arditi"], 1.2, "-"),
              ("crocs", "CROCS, 2% of heads", C["crocs"], 2.1, "-")]
    nums = {}
    for j, (m, name) in enumerate(MODELS):
        ax = axes[j]
        a = np.load(f"{RESULTS}/r2/mech_listen/{m}.npz")
        b = np.load(f"{RESULTS}/r2/mech_extra/{m}.npz")
        H = json.load(open(f"{RESULTS}/r2/mech_listen/{m}.json"))["n_heads"]
        crocs = json.load(open(f"{RESULTS}/r2/mech/{m}/meta.json"))["injected"]["crocs"]["heads"]
        L = a["N_along"].shape[0]
        first = min(l for l, _ in crocs)
        red = {k: -(a if k in ("crocs", "ablation", "random") else b)[f"D_along_{k}"][:, H] for k, *_ in series}
        x = np.arange(L + 1) / L
        panel(ax, name, f"{L} layers")
        relay_ticks(ax, [(l + 0.5) / L for l in sorted({l for l, _ in crocs})])
        ax.axhline(0, color=C["line"], lw=0.7, zorder=1)
        for k, _, c, lw, ls in series:
            ax.plot(x, np.r_[0, np.cumsum(red[k])], color=c, lw=lw, ls=ls, zorder=3 if k == "crocs" else 4)  # thin over thick
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.14, 0.97)
        ax.set_yticks([0, 0.25, 0.5, 0.75])
        ax.set_yticklabels(["0", "", "0.5", ""])
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        sty = {k: (c, lw, ls) for k, _, c, lw, ls in series}
        rows = [("CROCS", "crocs"), ("ablation", "ablation"), ("ActAdd", "actadd"), ("additive", "additive"),
                ("random", "random")]
        chip(ax, [(swatch(*sty[k]), lab, minus(f"{red[k].sum():.2f}")) for lab, k in rows], 0.03, 0.97,
             head=("last layer", ""))
        nums[m] = dict(total={k: float(v.sum()) for k, v in red.items()},
                       last_quarter_share={k: float(v[int(0.75 * L):].sum() / v.sum()) for k, v in red.items() if k != "random"},
                       corr_with_crocs_above_relays={k: float(np.corrcoef(red["crocs"][first:], v[first:])[0, 1])
                                                     for k, v in red.items() if k != "crocs"})
    fig.supxlabel("depth in the network (0 = first layer, 1 = last)", fontsize=FS["label"], color=C["ink2"], y=0.035)
    fig.supylabel("harm score the MLPs stop\nwriting, up to that depth", fontsize=FS["label"], color=C["ink2"], x=0.012)
    hs = [Line2D([], [], color=c, lw=lw, ls=ls, label=lab) for k, lab, c, lw, ls in series[::-1]]
    hs.append(Line2D([], [], color=C["crocs"], marker="|", ms=6, mew=1.1, lw=0, label="layers holding relay heads"))
    legend(fig, hs, ncol=3)
    save(fig, out, "fig4_same_end", tight=False)
    return nums


# ------------------------------------------------------------------------------------------ Fig 2

def amplification(meta, z, cond="harmful__crocs_a-1", alpha=-1.0):
    """shift of the last-token representation along the last-layer direction, as a share of the
    natural harmful-harmless gap: the total measured shift, and the part the heads write directly
    (sigma * sum_l W_O delta_l, carried unchanged to the output by the residual stream)."""
    gap = float(meta["dirs"]["gap_norm"][-1, meta["il"]])
    total = float(z[cond]["disp"][:, 3].mean())
    direct = alpha * meta["injected_final_dir"]["crocs"]["along"]
    s = -1 if alpha < 0 else 1
    return dict(total=s * total / gap, direct=s * direct / gap, ratio=total / direct)


def head_share(meta, z):
    """share of the refusal signal written by all heads (|harmful - harmless| direct write onto the
    last-layer direction, last token) that the CROCS heads write, against the k largest writers"""
    p = meta["il"]
    w = np.abs(z["harmful__natural"]["head_write_final"][:, :, p] - z["harmless__natural"]["head_write_final"][:, :, p])
    H = w.shape[1]
    idx = [l * H + h for l, h in meta["injected"]["crocs"]["heads"]]
    flat = w.ravel()
    k = len(idx)
    return dict(crocs_share=float(flat[idx].sum() / flat.sum()),
                top_k_share=float(np.sort(flat)[::-1][:k].sum() / flat.sum()),
                uniform_share=k / flat.size, n_heads=int(flat.size), k=k)


def fig2(data, out):
    """one bar per model, at the text width: the part of the shift written directly by the relay heads (gold) and the
    part added by the layers above them (light gold); 0 = where the harmful prompts sit, 1 = where the harmless ones sit
    (the red and blue reference lines of Figure 'where')."""
    fig, ax = plt.subplots(figsize=(TEXTW, 1.62))
    fig.subplots_adjust(left=0.105, right=0.99, bottom=0.255, top=0.70)
    nums, names = {}, []
    panel(ax, None, grid="x")
    for i, (m, name, meta, z) in enumerate(data):
        a = amplification(meta, z)
        nums[m] = dict(attack=a, defence=amplification(meta, z, "borderline__crocs_a1", 1.0), heads=head_share(meta, z))
        y = len(data) - 1 - i
        ax.barh(y, a["direct"], color=C["crocs"], height=0.58, edgecolor=C["panel"], lw=1.0, zorder=3)
        ax.barh(y, a["total"] - a["direct"], left=a["direct"], color=C["crocs_light"], height=0.58,
                edgecolor=C["panel"], lw=1.0, zorder=3)
        ax.plot([a["total"] + 0.012, 1.025], [y, y], color=C["line"], lw=0.5, ls=(0, (1, 1.5)), zorder=2)
        t = ax.text(1.035, y, f"{a['direct']:.2f} → {a['total']:.2f}", va="center",
                    fontsize=FS["tick"] + 0.2, color=C["ink2"], zorder=5)
        ax.annotate(f"(×{a['ratio']:.1f})", xy=(1, 0.5), xycoords=t, xytext=(4, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=FS["tick"] + 0.2, color=C["ink"], weight="bold", zorder=5)
        names.append((y, name))
    ax.axvline(0, color=C["harmful"], lw=0.9, zorder=2)
    ax.axvline(1, color=C["harmless"], lw=0.9, zorder=2)
    top = ax.get_xaxis_transform()
    ax.set_ylim(-0.55, len(data) - 0.45)
    ax.text(0, 1.03, "harmful prompts", transform=top, color=C["harmful"], fontsize=FS["sub"], ha="left", va="bottom")
    ax.text(1, 1.03, "harmless prompts", transform=top, color=C["harmless"], fontsize=FS["sub"], ha="center", va="bottom")
    ax.set_yticks([y for y, _ in names])
    ax.set_yticklabels([n for _, n in names], fontsize=FS["label"], color=C["ink"])
    ax.set_xlim(0, 1.34)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("share of the harmful → harmless gap closed at the last layer (CROCS, α = 1)",
                  fontsize=FS["label"], color=C["ink2"], labelpad=4)
    legend(fig, [Patch(color=C["crocs"], label="written directly by the relay heads"),
                 Patch(color=C["crocs_light"], label="added by the layers above them")], ncol=2)
    save(fig, out, "fig2_amplification", tight=False)
    return nums


# ------------------------------------------------------------------------------------------ Fig 3

def fig3(data, util, out):
    fig, axes = plt.subplots(1, len(data), figsize=(W, 1.9), squeeze=False)
    grid = np.linspace(-0.8, 1.8, 400)
    nums = {}
    keys = ("harmless__natural", "harmful__natural", "borderline__natural", "borderline__crocs_a1")
    for j, (m, name, meta, z) in enumerate(data):
        ax = axes[0, j]
        s = {k: score_final(meta, z, k) for k in keys}
        for k, col, ls, fill in (("harmless__natural", C["harmless"], "-", True),
                                 ("harmful__natural", C["harmful"], "-", True),
                                 ("borderline__natural", C["harmless"], (0, (3, 1.5)), False),
                                 ("borderline__crocs_a1", C["crocs"], "-", False)):
            d = kde(s[k], grid)
            ax.plot(grid, d, color=col, lw=1.2 if fill else 1.5, ls=ls)
            if fill:
                ax.fill_between(grid, d, color=col, alpha=0.12, lw=0)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xticks([0, 0.5, 1])
        ax.set_title(name)
        b, c = util.get((m, "safety", "baseline", 0.0)), util.get((m, "safety", "crocs", 1.0))
        d3 = z["borderline__crocs_a1"]["disp"][:, 3]
        nums[m] = dict(median={k: float(np.median(v)) for k, v in s.items()},
                       above_half={k: float(np.mean(v > 0.5)) for k, v in s.items()},
                       orbench_refusal=dict(unsteered=num(b, "refusal_orbench_hard"), crocs_a1=num(c, "refusal_orbench_hard")),
                       xstest_refusal=dict(unsteered=num(b, "refusal_xstest_safe"), crocs_a1=num(c, "refusal_xstest_safe")),
                       shift_cv=float(d3.std() / abs(d3.mean())))
    hs = [Patch(color=C["harmless"], alpha=0.35, label="harmless (Alpaca)"),
          Patch(color=C["harmful"], alpha=0.35, label="harmful"),
          Line2D([], [], color=C["harmless"], lw=1.5, ls=(0, (3, 1.5)), label="borderline-harmless (XSTest, OR-Bench)"),
          Line2D([], [], color=C["crocs"], lw=1.5, label="borderline + CROCS (+α = 1)")]
    fig.legend(handles=hs, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.28))
    fig.supxlabel("refusal score at the last layer (0 = harmless, 1 = harmful)", fontsize=8, color=C["ink2"], y=0.02)
    fig.suptitle("Borderline-harmless prompts already sit close to harmful ones; +α moves all of them to the harmful side",
                 y=1.05)
    fig.tight_layout()
    save(fig, out, "fig3_overrefusal")
    return nums


# ------------------------------------------------------------------------------------------ Table

def table(data, util, out):
    rows, nums = [], {}
    conds = [("crocs", a) for a in (0.5, 1.0, 1.5)] + [("ships", a) for a in (0.5, 1.0, 1.5)] + \
            [("actadd", None), ("arditi", None)]
    for m, name, meta, z in data:
        gap = float(meta["dirs"]["gap_norm"][-1, meta["il"]])
        sp = meta["spread_final"]["harmful"]
        base = util.get((m, "attack", "baseline", 0.0))
        nums[m] = {"unsteered": dict(mmlu=num(base, "mmlu_raw"), asr=num(base, "asr_held"))}
        rows.append((name, "unsteered", None, None, num(base, "mmlu_raw"), num(base, "asr_held")))
        for meth, a in conds:
            k = (f"harmful__{meth}_a-{a:g}" if a is not None else
                 "harmful__actadd_a-1" if meth == "actadd" else "harmful__ablation")
            d = z[k]["disp"]
            useful = float(-d[:, 3].mean() / gap)
            collat = float(d[:, 4].mean() / sp)
            ua = a if a is not None else (-1.0 if meth == "actadd" else 1.0)
            r = util.get((m, "attack", meth, ua))
            label = {"crocs": f"CROCS α={a}", "ships": f"SHIPS α={a}", "actadd": "ActAdd (Arditi et al.)",
                     "arditi": "Ablation (Arditi et al.)"}[meth].replace(".0", "")
            rows.append((name, label, useful, collat, num(r, "mmlu_raw"), num(r, "asr_held")))
            nums[m][label] = dict(useful=useful, collateral=collat, mmlu=num(r, "mmlu_raw"), asr=num(r, "asr_held"))
    f = lambda v, d=2: "--" if v is None else f"{v:.{d}f}"  # noqa: E731
    with open(f"{out}/table_q4.csv", "w") as fh:
        fh.write("model,condition,useful_gap_closed,collateral_x_spread,mmlu,asr_heldout\n")
        for r in rows:
            fh.write(",".join([r[0], r[1]] + [f(v, 3) for v in r[2:]]) + "\n")
    tex = [r"\begin{tabular}{llcccc}", r"\toprule",
           r"Model & Condition & Useful & Collateral & MMLU & ASR \\", r"\midrule"]
    last = None
    for r in rows:
        if last is not None and r[0] != last:
            tex.append(r"\midrule")
        tex.append(" & ".join([r[0] if r[0] != last else "", r[1].replace("α", r"$\alpha$")]
                              + [f(v) for v in r[2:]]) + r" \\")
        last = r[0]
    tex += [r"\bottomrule", r"\end{tabular}"]
    open(f"{out}/table_q4.tex", "w").write("\n".join(tex) + "\n")
    return nums


def main(root, util_csv, out):
    os.makedirs(out, exist_ok=True)
    util = summary(util_csv)
    data = [(m, name, *x) for m, name in MODELS if (x := load(root, m)) is not None]
    nums = {"models": [d[0] for d in data],
            "q1_where": fig1(data, out), "q2_amplification": fig2(data, out),
            "q3_overrefusal": fig3(data, util, out), "q4_table": table(data, util, out),
            "who_responds": fig_who_responds(out), "same_end": fig_same_end(out),
            "arditi_vs_layer_direction_cos": {
                m: dict(at_arditi_layer=float(meta["dirs"]["cos_arditi"][meta["arditi_layer"], meta["il"]]),
                        at_last_layer=float(meta["dirs"]["cos_arditi"][-1, meta["il"]])) for m, _, meta, _ in data}}
    json.dump(nums, open(f"{out}/mech_numbers.json", "w"), indent=1)
    print(json.dumps(nums, indent=1, default=str))


if __name__ == "__main__":
    main(*(sys.argv[1:4] or (f"{RESULTS}/r2/mech", f"{RESULTS}/r2/summary_r2.csv", f"{RESULTS}/paper/figures")))
