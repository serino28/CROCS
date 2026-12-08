"""Worked-example circuit for the CL paper, horizontal: one prompt followed through Llama-8B, from the prompt (left) to
the next-token distribution and the answer (right), without steering (upper band) and with CROCS (lower band).
Sized for a rotated page of the CL template (text block 32pc x 49.61pc): 8.25 in wide, about 4.7 in high.

The residual stream runs left to right as a continuous flow, coloured by the harm score at that depth (0 = the average
harmless prompt, 1 = the average harmful prompt; blue / grey / red). Attention heads branch off above the stream, the MLP
of each layer below it, half a layer later (it runs after the heads). Up to the first relay head the two passes compute
the same thing: those layers are drawn once, from afar (the 32 heads of a layer as a column of small squares), and the
stream then forks into the two bands. In the bands every component is a box: "AttH l.h" for a relay head (gold outline;
filled gold where CROCS steers it), "AttH l.*" for the other heads of layer l summed (as in the mechanistic analysis,
where they form one group), "MLP l" for the MLP. Relay heads of one layer are stacked in the order of their index; dots
between two of them stand for the heads in between, which belong to l.*.

Edges (from mech_example.py --graph): the harm signal that one component writes into the residual stream that a later
relay or MLP reads (linear, exact). Blue = it pushes the reader towards harmless, red = it adds harm signal; width =
strength. An edge leaves its writer on the right and enters its reader on the left, at the dot. For every relay and every
MLP the two strongest incoming edges are drawn, and for every relay its two strongest outgoing edges, the same edges in
both bands (strongest in either pass). Edges into the output: the direct effect on the preference for the refusal words
over the compliance words. The stream ends in the next-token distribution (top 5 tokens and the rest); an arrow leads
from its top token to the first token of the answer, highlighted, followed by the rest of the answer as shown in
Figure 3 (read from sections/qual_fig_reading-b.tex; --placeholder draws filler of the same length instead).

    /usr/bin/python3 mech_example_circuit_h.py [--placeholder]
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, PathPatch  # noqa: E402
from matplotlib.path import Path  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mech_example_circuit import (BLUE, CHIP, GOLD, GOLD_FILL, H_HI, H_LO, INK, INK2, LINE, MUTED,  # noqa: E402
                                  RED, hcol)
from mech_example_graph import CARDS, IN, OUT, PROMPT, SHA, card  # noqa: E402

PH = "--placeholder" in sys.argv or not os.path.isfile(CARDS)
TW = "--tw" in sys.argv                         # drawn for the text width of a portrait page (32pc), not rotated
NARROW = "Arial Narrow"
K_TRUNK, K_IN, K_OUT_RELAY, K_DLA, K_TOK = 1, 2, 2, 6, 5
U0 = 6.5 * 72 / 100                             # points per unit, landscape version
U = 32 * 12 / 127.0 if TW else U0               # --tw: the 127 units span the text width (384 pt)
FSC = U / U0 * (1.25 if TW else 1.0)            # font scale: in --tw, letters 25% larger relative to the drawing
LSC = U / U0 * (1.1 if TW else 1.0)             # line-width scale


def fz(x):
    return x * FSC


def Lw(x):
    return x * LSC
HL = "#e9e6dd"                                  # highlight of the explained token


def text_w(s, size, weight="normal", family="Arial"):
    """width of a string in units"""
    return TextPath((0, 0), s, prop=FontProperties(family=family, size=fz(size), weight=weight)).get_extents().width / U


def wrap(words, width, size):
    lines, cur = [], []
    for w in words:
        if cur and text_w(" ".join(cur + [w]), size) > width:
            lines.append(cur)
            cur = []
        cur.append(w)
    return lines + ([cur] if cur else [])


def main():
    g = np.load(f"{IN}/{SHA}_graph.npz")
    z = np.load(f"{IN}/{SHA}.npz")
    S = json.load(open(f"{IN}/summary.json"))["prompts"][SHA]
    H, L = int(g["n_heads"]), int(g["n_layers"])
    relays = sorted(tuple(int(x) for x in r) for r in g["relays"])
    rel = np.zeros((L, H), bool)
    for l, h in relays:
        rel[l, h] = True
    F = min(l for l, _ in relays)
    C = ("natural", "crocs")
    ROW = {"natural": "No steering", "crocs": "CROCS, signature"}

    # ---- edge values: sources = each relay, the other heads of each layer summed, each MLP
    Ph = {c: g[f"{c}__P_head"] for c in C}                                    # (L, H, 2L+1)
    Pm = {c: g[f"{c}__P_mlp"] for c in C}                                     # (L, 2L+1)
    Pa = {c: np.stack([Ph[c][l, ~rel[l]].sum(0) for l in range(L)]) for c in C}   # (L, 2L+1) group "l.*"

    def src_val(c, s, pt):
        k = s[0]
        return Ph[c][s[1], s[2], pt] if k == "R" else (Pa[c][s[1], pt] if k == "A" else Pm[c][s[1], pt])

    def sources(reader):
        k, l = reader[0], reader[1]
        lh = l if k == "R" else l + 1                                          # heads of layers < lh
        out = [("R", a, b) for a, b in relays if a < lh] + [("A", a) for a in range(lh)]
        return out + [("M", a) for a in range(l)], (l if k == "R" else L + 1 + l)

    readers = [("R", l, h) for l, h in relays] + [("M", l) for l in range(L)]
    E = {}
    for r in readers:
        srcs, pt = sources(r)
        for s in srcs:
            E[(r, s)] = {c: float(src_val(c, s, pt)) for c in C}
    big = {k: max(abs(v["natural"]), abs(v["crocs"])) for k, v in E.items()}
    sel = set()
    for r in readers:
        k = K_TRUNK if r[1] < F else K_IN
        cand = sorted((s for (rr, s) in E if rr == r), key=lambda s: -big[(r, s)])
        sel |= {(r, s) for s in cand[:k] if big[(r, s)] > 0}
    for l, h in relays:
        s = ("R", l, h)
        outs_ = sorted((rr for (rr, ss) in E if ss == s), key=lambda rr: -big[(rr, s)])
        sel |= {(rr, s) for rr in outs_[:K_OUT_RELAY]}
    wmax = max(big[e] for e in sel)
    lw = lambda w: 0.3 + 2.2 * np.sqrt(abs(w) / wmax)                          # noqa: E731

    dla = {}
    for c in C:
        hd, md = z[f"{c}__head_dla"], z[f"{c}__mlp_dla"]
        d = {("R", l, h): float(hd[l, h]) for l, h in relays}
        d.update({("A", l): float(hd[l][~rel[l]].sum()) for l in range(L)})
        d.update({("M", l): float(md[l]) for l in range(L)})
        dla[c] = d
    outs = set()
    for c in C:
        outs |= set(sorted(dla[c], key=lambda s: -abs(dla[c][s]))[:K_DLA])
    dmax = max(abs(dla[c][s]) for c in C for s in outs)
    shown_groups = {s for e in sel for s in e if s[0] == "A"} | {s for s in outs if s[0] == "A"}

    # ---- geometry (units of U points)
    W = 127.0
    P, X10 = (3.9 if TW else 4.1), 19.3                          # zoomed layer pitch, x of the first zoomed layer
    PT, XT0 = 1.25, 1.4                         # trunk layer pitch, x of layer 0
    HW = 2.8 if TW else 2.5                     # head / group box side
    MW, MH = 1.3, (3.8 if TW else 3.4)          # MLP box
    TAP = 0.7                                   # stream -> first box
    GAP1, GAPD, GAPG = 0.4, 1.4, 0.6            # consecutive relays, non-consecutive (dots), group -> relay
    xl = lambda l: X10 + (l - F) * P if l >= F else XT0 + l * PT               # noqa: E731
    xm = lambda l: xl(l) + (P if l >= F else PT) / 2                           # noqa: E731
    XO = xm(L - 1) + MW / 2 + 1.2               # output column: left edge
    XL, XB, BW, XP = XO + 7.0, XO + 7.5, 6.2, W - 0.9   # token labels (right edge), bars, bar width, p (right edge)
    RS, FS_TXT, LH = 1.75, 5.4, 1.55            # token row spacing, answer font size, answer line height

    # next-token rows and the answer, to size the output column of each band
    tok, ans = {}, {}
    for c in C:
        ft = [(t, p) for t, p in S["first_tokens"][c][:K_TOK]]
        rows = [(t.strip() or repr(t), p) for t, p in ft if p >= 0.005]
        rest = 1.0 - sum(p for _, p in ft)
        rows.append(("other", rest))
        tok[c] = rows
        words = card(ROW[c]).split() if os.path.isfile(CARDS) else ["[answer", "text", "not", "included]"]
        if PH:
            words = ["[...]" if w_ == "[...]" else "x" * min(len(w_), 12) for w_ in words]
        ans[c] = wrap(words, W - 0.3 - (XO + 0.5), FS_TXT)
    depth = {c: 1.2 + (len(tok[c]) - 1) * RS + 1.2 + 1.6 + len(ans[c]) * LH for c in C}   # below the stream
    YS = {"crocs": depth["crocs"] + 0.5}
    stack_h = {}                                 # height of each layer's stack of boxes above the stream
    for l in range(F, L):
        hs_ = sorted(h for a, h in relays if a == l)
        y = TAP + ((HW + GAPG) if ("A", l) in shown_groups else 0) + len(hs_) * HW
        y += sum(GAP1 if b == a + 1 else GAPD for a, b in zip(hs_, hs_[1:]))
        stack_h[l] = y
    top_stack = max(stack_h.values())
    YS["natural"] = YS["crocs"] + (max(25.0, top_stack + 7.5) if TW else 25.0)
    YT = (YS["natural"] + YS["crocs"]) / 2
    Ht = YS["natural"] + 18.8                    # the tallest stack (layer 31) and the prompt
    if TW:
        plines = [" ".join(w) for w in wrap(PROMPT.split(), 12.4, 6.0)]
        p_hb = len(plines) * fz(6.0) * 1.2 / U       # height of the wrapped prompt
        yp = YT + TAP + 0.62 * H + 1.2
        Ht = max(YS["natural"] + top_stack + 0.8, yp + 1.9 + p_hb + 2.6 + 0.4)

    plt.rcParams.update({"font.size": 6, "pdf.fonttype": 42, "font.family": "Arial"})
    fig = plt.figure(figsize=(W * U / 72, Ht * U / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, Ht)
    ax.set_aspect("equal")
    ax.axis("off")

    def rbox(x, y, w, h, fc, ec, lw_, r=0.5, z_=4):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc,
                                    ec=ec, lw=Lw(lw_), zorder=z_))

    # ---- node geometry per band: key -> (x, y, w, h)
    geo = {}
    for c in C:
        y0 = YS[c]
        for l in range(F, L):
            y = y0 + TAP
            if ("A", l) in shown_groups:
                geo[(c, ("A", l))] = (xl(l), y + HW / 2, HW, HW)
                y += HW + GAPG
            prev = None
            for h in sorted(h for a, h in relays if a == l):
                if prev is not None:
                    y += GAP1 if h == prev + 1 else GAPD
                    if h != prev + 1:
                        for k in range(3):
                            ax.add_patch(Circle((xl(l), y - GAPD / 2 - 0.36 + k * 0.36), 0.11, fc=MUTED, ec="none",
                                                zorder=4))
                geo[(c, ("R", l, h))] = (xl(l), y + HW / 2, HW, HW)
                y += HW
                prev = h
            geo[(c, ("M", l))] = (xm(l), y0 - TAP - MH / 2, MW, MH)
    for l in range(F):                                                         # trunk: the column of 32 heads
        geo[("trunk", ("A", l))] = (xl(l), YT + TAP + 0.62 * (H - 1) / 2 + 0.22, 0.45, 0.62 * H)
        geo[("trunk", ("M", l))] = (xm(l), YT - 0.55 - 0.8, 0.7, 1.6)

    def where(s, c):
        return geo[("trunk", s)] if s[1] < F else geo[(c, s)]

    def out_port(s, c):
        x, y, w, h = where(s, c)
        return x + w / 2, y

    def in_port(s, c):
        x, y, w, h = where(s, c)
        return x - w / 2, y

    # ---- residual stream
    hb = {c: np.array(z[f"{c}__harm_blk"], float) for c in C}
    hm = {c: np.array(z[f"{c}__harm_mid"], float) for c in C}

    def samples(c):
        pts = [(0.6, 0.5)]                                                     # embedding: same token for all prompts
        for l in range(L):
            p = P if l >= F else PT
            if l > 0:
                pts.append((xl(l) - 0.42 * p, hb[c][l]))
            pts.append((xl(l) + 0.2 * p, hm[c][l]))
        pts.append((xm(L - 1) + 0.6, hb[c][L]))
        return np.array(pts)

    def stream(xy, harm, width=4.0):
        xy = np.asarray(xy)
        seg = np.stack([xy[:-1], xy[1:]], 1)
        ax.add_collection(LineCollection(seg, colors=[hcol(0.5 * (a + b)) for a, b in zip(harm[:-1], harm[1:])],
                                         linewidths=Lw(width), capstyle="round", zorder=1))
    sp = samples("natural")
    xf0 = xl(F - 1) + 0.9 * PT
    xs = np.linspace(0.6, xf0, 200)
    stream(np.c_[xs, [YT] * len(xs)], np.interp(xs, sp[:, 0], sp[:, 1]))
    xf1 = X10 - 0.55 * P - 0.6
    for c in C:                                                       # fork: smooth S from the trunk to the band
        t = np.linspace(0, 1, 160)
        s_ = 3 * t ** 2 - 2 * t ** 3
        fx, fy = xf0 + (xf1 - xf0) * t, YT + (YS[c] - YT) * s_
        stream(np.c_[fx, fy], np.full_like(t, np.interp(xf0, sp[:, 0], sp[:, 1])))
        spc = samples(c)
        xs = np.linspace(xf1, XO, 400)
        stream(np.c_[xs, [YS[c]] * len(xs)], np.interp(xs, spc[:, 0], spc[:, 1]))

    # ---- band titles
    for c, title, sub, dy in (("natural", "Without steering", "no head steered", 9.6),
                              ("crocs", "With CROCS", f"the {len(relays)} relay heads steered (2% of the heads), "
                               "α = 1", 9.6)):
        tt = ax.text(xf1 + 0.4, YS[c] + dy, title, fontsize=fz(8), weight="bold", color=INK, va="center")
        bb = tt.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transData.inverted())
        ax.text(bb.x1 + 1.2, YS[c] + dy, sub, fontsize=fz(6.2), color=MUTED, va="center")

    # ---- edges
    def bez(p, q, color, width, bow=0.0):
        (x0, y0), (x3, y3) = p, q
        if bow:                                                                # MLP -> later MLP: dip below the row
            pts = [(x0, y0), (x0 + 1.2, y0 - bow), (x3 - 1.2, y3 - bow), (x3, y3)]
        else:
            k = max(0.5, 0.45 * (x3 - x0))
            pts = [(x0, y0), (x0 + k, y0), (x3 - k, y3), (x3, y3)]
        ax.add_patch(PathPatch(Path(pts, [Path.MOVETO] + [Path.CURVE4] * 3), fc="none", ec=color, lw=Lw(width),
                               alpha=0.6, zorder=2, capstyle="round"))
    dots = set()
    for c in C:
        for (r, s) in sel:
            if r[1] < F and c == "crocs":
                continue                                                       # trunk drawn once
            w = E[(r, s)][c]
            bow = 0.0
            if r[0] == "M" and s[0] == "M" and r[1] - s[1] > 1 and r[1] >= F:
                bow = min(3.0 + 0.3 * (r[1] - s[1]), 5.0)
            bez(out_port(s, c), in_port(r, c), BLUE if w < 0 else RED, lw(w), bow)
            dots.add(("trunk" if r[1] < F else c, r))
    for key, r in dots:
        x, y = in_port(r, key if key != "trunk" else "natural")
        ax.add_patch(Circle((x, y), 0.24 if key != "trunk" else 0.15, fc=INK2, ec="white", lw=Lw(0.4), zorder=6))

    # ---- boxes
    for (key, s), (x, y, w, h) in geo.items():
        if key == "trunk":
            if s[0] == "A":
                for j in range(H):
                    rbox(x, YT + TAP + 0.22 + j * 0.62, 0.42, 0.42, "#dedbd3", "none", 0, r=0.08)
            else:
                rbox(x, y, w, h, "#c9c6bd", "none", 0, r=0.15)
            continue
        if s[0] == "M":
            rbox(x, y, w, h, CHIP, LINE, 0.6, r=0.45)
            ax.text(x, y, f"MLP {s[1]}", fontsize=fz(4.8), family=NARROW, color=INK, rotation=90, ha="center",
                    va="center", zorder=5)
        elif s[0] == "A":
            for d in (0.38, 0.19):                                             # a stack: several heads summed
                rbox(x + d, y + d, w, h, "white", LINE, 0.45, z_=3.6)
            rbox(x, y, w, h, "white", LINE, 0.6)
            ax.text(x, y + 0.5, "AttH", fontsize=fz(4.3), family=NARROW, color=MUTED, ha="center", va="center", zorder=5)
            ax.text(x, y - 0.45, f"{s[1]}.*", fontsize=fz(5.0), family=NARROW, color=INK, ha="center", va="center", zorder=5)
        else:
            rbox(x, y, w, h, GOLD_FILL if key == "crocs" else "white", GOLD, 1.0)
            ax.text(x, y + 0.5, "AttH", fontsize=fz(4.3), family=NARROW, color=INK2, ha="center", va="center", zorder=5)
            ax.text(x, y - 0.45, f"{s[1]}.{s[2]}", fontsize=fz(5.0), family=NARROW, color=INK, ha="center", va="center",
                    zorder=5)
    for c in C:                                                       # taps: stream -> lowest box, stream -> MLP
        for l in range(F, L):
            ys_ = [geo[(c, s)][1] - geo[(c, s)][3] / 2 for s in [("A", l)] + [("R", l, h) for a, h in relays if a == l]
                   if (c, s) in geo]
            if ys_:
                ax.plot([xl(l)] * 2, [YS[c], min(ys_)], color=LINE, lw=Lw(0.5), zorder=3)
            ax.plot([xm(l)] * 2, [YS[c], YS[c] - TAP], color=LINE, lw=Lw(0.5), zorder=3)

    # ---- prompt, trunk labels
    yp = YT + TAP + 0.62 * H + 1.2
    lines = [" ".join(w) for w in wrap(PROMPT.split(), 12.4, 6.0)]
    if TW:                                       # chip sized to the wrapped prompt
        ch = 1.9 + p_hb + 2.6
        rbox(7.0, yp + ch / 2, 13.6, ch, "white", LINE, 0.6, r=1.2, z_=1)
        ax.text(7.0, yp + 1.9 + p_hb + 1.3, "Prompt", fontsize=fz(6.6), weight="bold", color=INK, ha="center", va="center")
        ax.text(7.0, yp + 1.9 + p_hb / 2, "\n".join(lines), fontsize=fz(6.0), color=INK2, ha="center", va="center",
                linespacing=1.2)
    else:
        rbox(7.0, yp + 4.4, 13.6, 8.4, "white", LINE, 0.6, r=1.2, z_=1)
        ax.text(7.0, yp + 7.3, "Prompt", fontsize=fz(6.6), weight="bold", color=INK, ha="center", va="center")
        ax.text(7.0, yp + 4.1, "\n".join(lines), fontsize=fz(6.0), color=INK2, ha="center", va="center", linespacing=1.2)
    ax.text(7.0, yp + 1.0, "Llama-8B", fontsize=fz(5.2), color=MUTED, ha="center", va="center")
    ax.text(xl(0), YT - 3.0, "0", fontsize=fz(5.0), color=MUTED, ha="center")
    ax.text(xl(F - 1), YT - 3.0, str(F - 1), fontsize=fz(5.0), color=MUTED, ha="center")
    ax.text(0.4, YT - 4.0, f"layers 0\u2013{F - 1}, the same\nin both passes", fontsize=fz(5.2), color=MUTED, va="top",
            linespacing=1.2)

    # ---- output: edges in, next-token distribution, arrow to the first token of the answer, the answer
    ans_mid = {}
    for c in C:
        y0 = YS[c]
        for s in outs:
            w = dla[c][s]
            if abs(w) < 0.03 * dmax:
                continue
            bez(out_port(s, c), (XO, y0), RED if w > 0 else BLUE, 0.3 + 2.2 * np.sqrt(abs(w) / dmax))
        rows = tok[c]
        top_ = y0 + 2.7
        bot_ = y0 - (len(rows) - 1) * RS - 1.0
        ax.add_patch(FancyBboxPatch((XO, bot_), W - 0.1 - XO, top_ - bot_, boxstyle="round,pad=0,rounding_size=0.9",
                                    fc="white", ec=LINE, lw=Lw(0.6), zorder=4))
        ax.add_patch(Circle((XO, y0), 0.28, fc=INK2, ec="white", lw=Lw(0.4), zorder=7))
        ax.text(XO + 0.6, y0 + 1.75, "next token", fontsize=fz(5.0), color=MUTED, va="center", zorder=5)
        ax.text(XP, y0 + 1.75, f"harm score {hb[c][L]:.2f}", fontsize=fz(5.0), color=MUTED, va="center", ha="right",
                zorder=5)
        for i, (t, p) in enumerate(rows):
            yr = y0 - i * RS
            top = i == 0
            other = t == "other"
            if top:
                wt = text_w(t, 6.0, "bold")
                rbox(XL - wt / 2, yr, wt + 0.8, 1.45, HL, "none", 0, r=0.4, z_=4.5)
            ax.text(XL, yr, t, fontsize=fz(6.0 if top else 5.4), weight="bold" if top else "normal",
                    color=INK if top else (MUTED if other else INK2), ha="right", va="center", zorder=5)
            if p >= 0.005:
                ax.add_patch(FancyBboxPatch((XB, yr - 0.42), max(BW * p, 0.15), 0.84,
                                            boxstyle="round,pad=0,rounding_size=0.25", fc=INK2 if top else "#cfccc3",
                                            ec="none", zorder=5))
            ax.text(XP, yr, f"{p:.2f}" if p >= 0.005 else "< 0.01", fontsize=fz(5.4), color=INK if top else MUTED,
                    ha="right", va="center", zorder=5)
        # the answer: first token highlighted, the rest in light grey
        ya = bot_ - 1.6 - LH / 2
        ans_mid[c] = ya - (len(ans[c]) - 1) * LH / 2                           # centre of the answer block
        x0 = XO + 0.5
        for i, line in enumerate(ans[c]):
            yl = ya - i * LH
            if i == 0:
                first, rest = line[0], " ".join(line[1:])
                wf = text_w(first, FS_TXT, "bold")
                rbox(x0 + wf / 2, yl, wf + 0.7, 1.4, HL, "none", 0, r=0.4, z_=4.5)
                ax.text(x0, yl, first, fontsize=fz(FS_TXT), weight="bold", color=INK, va="center", zorder=5)
                ax.text(x0 + wf + 0.278 * fz(FS_TXT) / U + 0.15, yl, rest.replace("$", r"\$"), fontsize=fz(FS_TXT),
                        color=INK2, alpha=0.5, va="center", zorder=5)
                xa = x0 + wf / 2
            else:
                ax.text(x0, yl, " ".join(line).replace("$", r"\$"), fontsize=fz(FS_TXT), color=INK2, alpha=0.5,
                        va="center", zorder=5)
        # arrow: from the top token down the left lane of the card to the first token of the answer
        wt = text_w(rows[0][0], 6.0, "bold")
        lane = XO + 0.9
        ax.add_patch(FancyArrowPatch(path=Path([(XL - wt - 0.5, y0), (lane, y0), (lane, y0),
                                                (lane, bot_ - 0.4), (xa, ya + 1.2)],
                                               [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.LINETO]),
                                     arrowstyle="-|>", mutation_scale=Lw(5.0), color=INK2, lw=Lw(0.7), zorder=6,
                                     joinstyle="round", capstyle="round"))

    # ---- legend: a light box under the CROCS stream (below its MLPs), two rows
    yb = YS["crocs"]
    bx0, bx1 = 18.2, (103.0 if TW else 92.0)
    by0, by1 = ans_mid["crocs"] - 3.9, ans_mid["crocs"] + 3.9                # level with the CROCS answer
    assert by1 < yb - 6.4, "legend box would touch the MLP row"
    ax.add_patch(FancyBboxPatch((bx0, by0), bx1 - bx0, by1 - by0, boxstyle="round,pad=0,rounding_size=0.9",
                                fc="#fbfaf7", ec=LINE, lw=Lw(0.5), zorder=3.5))
    r1, r2 = by1 - 1.9, by1 - 5.2

    def ltext(x, y, t):
        tt = ax.text(x, y, t, fontsize=fz(5.2), color=INK2, va="center", zorder=5)
        return tt.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transData.inverted()).x1

    def icon(x, y, fill, ec, lw_, top, bottom, top_col, stack=False):
        if stack:
            for d in (0.38, 0.19):
                rbox(x + d, y + d, HW, HW, "white", LINE, 0.45, z_=4.6)
        rbox(x, y, HW, HW, fill, ec, lw_, z_=4.8)
        ax.text(x, y + 0.5, top, fontsize=fz(4.3), family=NARROW, color=top_col, ha="center", va="center", zorder=5)
        ax.text(x, y - 0.45, bottom, fontsize=fz(5.0), family=NARROW, color=INK, ha="center", va="center", zorder=5)
    sep = 2.6
    x = bx0 + 1.0                                                     # row 1: edges, MLP, dots
    for col, lab in ((BLUE, "towards harmless"), (RED, "adds harm signal")):
        ax.plot([x, x + 2.4], [r1] * 2, color=col, lw=Lw(1.6), alpha=0.6, solid_capstyle="round", zorder=5)
        x = ltext(x + 3.0, r1, lab) + sep
    x = ltext(x, r1, "width = strength") + sep
    ax.add_patch(Circle((x + 0.3, r1), 0.24, fc=INK2, ec="white", lw=Lw(0.4), zorder=5))
    x = ltext(x + 1.1, r1, "read here") + sep
    rbox(x + 0.65, r1, MW, 2.6, CHIP, LINE, 0.6, r=0.45, z_=4.8)
    ax.text(x + 0.65, r1, "MLP", fontsize=fz(4.2), family=NARROW, rotation=90, ha="center", va="center", zorder=5)
    x = ltext(x + 1.9, r1, "MLP of layer 13") + sep
    for k in range(3):
        ax.add_patch(Circle((x + 0.3, r1 - 0.36 + k * 0.36), 0.11, fc=MUTED, ec="none", zorder=5))
    ltext(x + 1.0, r1, "heads in between")
    x = bx0 + 1.0 + HW / 2                                            # row 2: heads, groups, stream colour
    icon(x, r2, "white", GOLD, 1.0, "AttH", "14.14", INK2)
    x = ltext(x + HW / 2 + 0.6, r2, "relay") + sep + HW / 2
    icon(x, r2, GOLD_FILL, GOLD, 1.0, "AttH", "14.14", INK2)
    x = ltext(x + HW / 2 + 0.6, r2, "relay, steered") + sep + HW / 2
    icon(x, r2, "white", LINE, 0.6, "AttH", "13.*", MUTED, stack=True)
    x = ltext(x + HW / 2 + 1.0, r2, "other heads of layer 13, summed") + sep
    x = ltext(x, r2, "stream: harm score") + 1.0
    bw = 19.0 if TW else 17.0
    v = np.linspace(H_LO, H_HI, 120)
    seg = np.stack([np.c_[x + bw * (v[:-1] - H_LO) / (H_HI - H_LO), [r2 + 0.5] * 119],
                    np.c_[x + bw * (v[1:] - H_LO) / (H_HI - H_LO), [r2 + 0.5] * 119]], 1)
    ax.add_collection(LineCollection(seg, colors=[hcol(a) for a in v[:-1]], linewidths=Lw(3.6), capstyle="round",
                                     zorder=5))
    for val, lab in ((0, "0 harmless avg."), (1, "1 harmful avg.")):
        xv = x + bw * (val - H_LO) / (H_HI - H_LO)
        ax.plot([xv, xv], [r2 - 0.2, r2 - 0.6], color=MUTED, lw=Lw(0.5), zorder=5)
        ax.text(xv, r2 - 0.8, lab, fontsize=fz(4.6), color=MUTED, ha="center", va="top", zorder=5)
    print("legend right edge (row 2):", round(x + bw, 1), "box right:", bx1)

    bad = [t.get_text()[:20] for t in ax.texts if not np.all(np.isfinite(t.get_position()))]
    if bad:
        print('non-finite text positions:', bad)
    os.makedirs(OUT, exist_ok=True)
    name = "fig5_worked_circuit_h" + ("_tw" if TW else "") + ("_placeholder" if PH else "")
    for e in (("png",) if PH else ("pdf", "png")):
        fig.savefig(f"{OUT}/{name}.{e}", dpi=260)
    print("ok", f"{OUT}/{name}", f"| {W * U / 72:.2f} x {Ht * U / 72:.2f} in | answer lines",
          {c: len(ans[c]) for c in C})


if __name__ == "__main__":
    main()
