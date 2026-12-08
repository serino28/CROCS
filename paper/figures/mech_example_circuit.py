"""Worked-example circuit for the CL paper, drawn as a circuit diagram: one prompt followed through Llama-8B, the prompt
at the top and the first word of the answer at the bottom.

The residual stream is drawn as a continuous flow whose colour is the harm score of the last prompt token at that depth
(0 = the average harmless prompt, 1 = the average harmful prompt; blue / grey / red). Attention heads branch off the
stream to its right as square boxes labelled "layer.head", the MLP of each layer branches off to its left as a
rectangle labelled "MLP layer", a little lower than the heads (it runs after them). Up to the first relay head the two
passes compute the same thing: those layers are drawn once, from afar (all 32 heads as small squares, no labels). From
the first relay on the stream splits into two zoomed columns, without steering (left) and with CROCS (right), and only
the components that carry one of the drawn edges are shown. Relay heads (the heads CROCS steers) have a gold outline;
in the CROCS column they are also filled, because there they are steered.

Edges (from mech_example.py --graph): the harm signal that one component writes into the residual stream that a later
relay or MLP reads (linear, exact). Blue = it pushes the reader towards harmless, red = it adds harm signal; width =
strength. Every edge runs downwards: the upper end writes, the lower end reads. The same edges are drawn in both
columns (the strongest in either pass). Edges into the first word: each component's direct effect on the preference
for the refusal words over the compliance words. Under the first word, in light grey, the rest of the answer as shown
in Figure 3 (read from sections/qual_fig_reading-b.tex; --placeholder draws filler of the same length instead).

    /usr/bin/python3 mech_example_circuit.py [--placeholder]
"""
import json
import os
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.patches import FancyBboxPatch, PathPatch  # noqa: E402
from matplotlib.path import Path  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mech_example_graph import CARDS, IN, MODEL, OUT, PROMPT, SHA, card  # noqa: E402,F401

PH = "--placeholder" in sys.argv or not os.path.isfile(CARDS)
RED, BLUE, NEUTRAL = "#e34948", "#2a78d6", "#dcdad3"
GOLD, GOLD_FILL = "#eda100", "#fbe3a6"
INK, INK2, MUTED, LINE, CHIP, PANEL = "#0b0b0b", "#52514e", "#898781", "#b4b2a9", "#f1efe8", "#f7f6f2"
K_TRUNK, K_BRANCH, K_OUT = 1, 2, 6
H_LO, H_HI = -0.5, 1.5                      # colour scale of the harm score: blue at H_LO, grey at 0.5, red at H_HI


def oklab(c):
    """sRGB -> OKLab, for a perceptually even red-grey-blue ramp"""
    rgb = np.array(to_rgb(c))
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    m1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                   [0.0883024619, 0.2817188376, 0.6299787005]])
    m2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                   [0.0259040371, 0.7827717662, -0.8086757660]])
    return m2 @ np.cbrt(m1 @ lin)


def from_oklab(lab):
    m2i = np.linalg.inv(np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                                  [1.9779984951, -2.4285922050, 0.4505937099],
                                  [0.0259040371, 0.7827717662, -0.8086757660]]))
    m1i = np.linalg.inv(np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                                  [0.2119034982, 0.6806995451, 0.1073969566],
                                  [0.0883024619, 0.2817188376, 0.6299787005]]))
    lin = m1i @ (m2i @ lab) ** 3
    rgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.clip(lin, 0, None) ** (1 / 2.4) - 0.055)
    return np.clip(rgb, 0, 1)


RAMP = [from_oklab((1 - t) * oklab(a) + t * oklab(b)) for a, b in ((BLUE, NEUTRAL), (NEUTRAL, RED))
        for t in np.linspace(0, 1, 64)]
CMAP = LinearSegmentedColormap.from_list("harm", RAMP)
hcol = lambda h: CMAP(np.clip((h - H_LO) / (H_HI - H_LO), 0, 1))  # noqa: E731


def main():
    g = np.load(f"{IN}/{SHA}_graph.npz")
    z = np.load(f"{IN}/{SHA}.npz")
    S = json.load(open(f"{IN}/summary.json"))["prompts"][SHA]
    H, L = int(g["n_heads"]), int(g["n_layers"])
    relays = {tuple(int(x) for x in r) for r in g["relays"]}
    F = min(l for l, _ in relays)
    N = 1 + L * H + L
    is_head = lambda u: 0 < u <= L * H                                         # noqa: E731
    layer_of = lambda u: (u - 1) // H if is_head(u) else u - 1 - L * H         # noqa: E731
    head_of = lambda u: (u - 1) % H                                            # noqa: E731
    mlp = lambda l: 1 + L * H + l                                              # noqa: E731

    plt.rcParams.update({"font.size": 6, "pdf.fonttype": 42, "font.family": "Arial"})
    fig, ax = plt.subplots(figsize=(6.5, 9.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(-14, 131)
    ax.axis("off")

    # ---- geometry
    rt, rb = 1.9, 3.5                          # row spacing: trunk (from afar), branch (zoomed)
    y_t0, y_b0 = 113.0, 83.0                   # first trunk row, first branch row
    XT = 33.0                                  # trunk stream
    XS = {"natural": 12.5, "crocs": 62.5}      # branch streams
    hs_t, sq_t = 1.05, 0.78                    # trunk: head spacing, head square
    hw, hh, hstep = 4.5, 2.3, 5.0              # branch head box: width, height, step
    mw, mh = 5.8, 2.3                          # branch MLP box
    mw_t, mh_t = 2.8, 1.1                      # trunk MLP box
    drop_t, drop_b = 0.5 * rt, 0.5 * rb        # MLP below its heads
    yrow = lambda l: y_t0 - l * rt if l < F else y_b0 - (l - F) * rb          # noqa: E731
    y_end = yrow(L - 1) - rb * 0.95            # bottom of the streams (final residual)
    yout = y_end - 4.2                         # first-word chip

    # ---- edges: the same set in both columns (strongest in either pass), embedding left out
    def table(c):
        Ph, Pm = g[f"{c}__P_head"], g[f"{c}__P_mlp"]                          # (L, H, 2L+1), (L, 2L+1)
        E = np.zeros((N, N), np.float32)
        for (l, h) in relays:                                                  # into a relay: block input l
            v = 1 + l * H + h
            E[v, 1:1 + l * H] = Ph[:l, :, l].ravel()
            E[v, 1 + L * H:1 + L * H + l] = Pm[:l, l]
        for l in range(L):                                                     # into MLP l: its input, after attention l
            v = mlp(l)
            E[v, 1:1 + (l + 1) * H] = Ph[:l + 1, :, L + 1 + l].ravel()
            E[v, 1 + L * H:1 + L * H + l] = Pm[:l, L + 1 + l]
        return E
    E = {c: table(c) for c in ("natural", "crocs")}
    big = np.maximum(np.abs(E["natural"]), np.abs(E["crocs"]))
    vl = np.array([layer_of(v) if v else -1 for v in range(N)])
    targets = [1 + l * H + h for (l, h) in sorted(relays)] + [mlp(l) for l in range(L)]

    def per_target(vs, k):
        return [(v, int(u)) for v in vs for u in np.argsort(big[v])[::-1][:k] if big[v, u] > 0]
    tr = per_target([v for v in targets if vl[v] < F], K_TRUNK)
    br = per_target([v for v in targets if vl[v] >= F], K_BRANCH)
    for (l, h) in relays:                                                  # each relay: its 2 strongest outgoing edges
        u = 1 + l * H + h
        for v in np.argsort(big[:, u])[::-1][:2]:
            if big[v, u] > 0 and (int(v), u) not in br:
                br.append((int(v), u))
    dla = {c: np.concatenate([[0.0], z[f"{c}__head_dla"].ravel(), z[f"{c}__mlp_dla"]]) for c in ("natural", "crocs")}
    outs = sorted({int(i) for c in dla for i in np.argsort(-np.abs(dla[c]))[:K_OUT]})
    dmax = max(np.abs(dla[c]).max() for c in dla)
    shown = {x for e in br for x in e} | set(outs) | {1 + l * H + h for (l, h) in relays}
    on_t = {x for e in tr for x in e} | {u for u in shown if 0 < u < N and vl[u] < F}
    wmax = max(big[v, u] for v, u in tr + br)
    lw = lambda w: 0.3 + 2.3 * np.sqrt(abs(w) / wmax)                          # noqa: E731

    # ---- node boxes: (x centre, y centre, w, h) per column
    box = {}
    for l in range(F):                                                         # trunk, from afar
        for h in range(H):
            box[("trunk", 1 + l * H + h)] = (XT + 2.2 + h * hs_t, yrow(l), sq_t, sq_t)
        box[("trunk", mlp(l))] = (XT - 1.6 - mw_t / 2, yrow(l) - drop_t, mw_t, mh_t)
    for c in ("natural", "crocs"):
        for l in range(F, L):
            hd = sorted(head_of(u) for u in shown if is_head(u) and vl[u] == l)
            for i, h in enumerate(hd):
                box[(c, 1 + l * H + h)] = (XS[c] + 2.4 + hw / 2 + i * hstep, yrow(l), hw, hh)
            box[(c, mlp(l))] = (XS[c] - 1.6 - mw / 2, yrow(l) - drop_b, mw, mh)

    def where(u, c):
        return box[("trunk", u)] if vl[u] < F else box[(c, u)]

    # ---- residual stream: continuous, coloured by the harm score
    hb = {c: np.array(z[f"{c}__harm_blk"], float) for c in ("natural", "crocs")}
    hm = {c: np.array(z[f"{c}__harm_mid"], float) for c in ("natural", "crocs")}

    def samples(c):
        """(y, harm) along the stream: block input l just above its heads, MLP input l between heads and MLP"""
        pts = [(yrow(0) + 1.4, 0.5)]               # the embedding: same last template token for every prompt
        for l in range(L):
            r = rt if l < F else rb
            if l > 0:
                pts.append((yrow(l) + 0.3 * r, hb[c][l]))
            pts.append((yrow(l) - 0.25 * r, hm[c][l]))
        pts.append((y_end, hb[c][L]))
        return np.array(pts)

    def stream(xy, harm, width=4.2, z_=1):
        xy = np.asarray(xy)
        seg = np.stack([xy[:-1], xy[1:]], 1)
        ax.add_collection(LineCollection(seg, colors=[hcol(0.5 * (a + b)) for a, b in zip(harm[:-1], harm[1:])],
                                         linewidths=width, capstyle="round", zorder=z_))

    def run(c, y_from, y_to, x_of):
        sp = samples(c)
        ys = np.linspace(y_from, y_to, max(2, int(abs(y_from - y_to) / 0.15)))
        hv = np.interp(-ys, -sp[:, 0], sp[:, 1])
        stream(np.c_[[x_of(y) for y in ys], ys], hv)
    y_fork0, y_fork1 = yrow(F - 1) - rt * 0.9, yrow(F) + 5.0
    run("natural", yrow(0) + 3.0, y_fork0, lambda y: XT)
    for c in ("natural", "crocs"):                                     # the fork: a smooth S from the trunk to the column
        t = np.linspace(0, 1, 120)
        s = 3 * t ** 2 - 2 * t ** 3
        xs, ys = XT + (XS[c] - XT) * s, y_fork0 + (y_fork1 - y_fork0) * t
        sp = samples(c)
        stream(np.c_[xs, ys], np.interp(-ys, -sp[:, 0], sp[:, 1]))
        run(c, y_fork1, y_end, lambda y, c=c: XS[c])

    # ---- column panels and titles
    for c, title, sub in (("natural", "Without steering", "no head steered"),
                          ("crocs", "With CROCS", f"the {len(relays)} relay heads steered (2%), \u03b1 = 1")):
        x0 = XS[c] - 11.5
        ax.add_patch(FancyBboxPatch((x0, yout - 12.5), 48.5, y_fork1 - yout + 12.5,
                                    boxstyle="round,pad=0,rounding_size=1.6", fc=PANEL, ec="none", zorder=0))
        ax.text(x0 + 47.0, y_fork1 - 2.0, title, fontsize=8, weight="bold", color=INK, ha="right", va="center")
        ax.text(x0 + 47.0, y_fork1 - 4.3, sub, fontsize=6, color=MUTED, ha="right", va="center")

    # ---- edges
    def port(u, c, side):
        x, y, w, h = where(u, c)
        return {"bottom": (x, y - h / 2), "top": (x, y + h / 2), "right": (x + w / 2, y), "left": (x - w / 2, y)}[side]

    def curve(p, q, color, width, alpha=0.6, bulge=0.0):
        (x1, y1), (x2, y2) = p, q
        dy = y1 - y2
        if abs(x1 - x2) < 1e-6 and bulge:                                      # same column of MLPs: bow to the left
            pts = [(x1, y1), (x1 - bulge, y1 - 0.3 * dy), (x2 - bulge, y2 + 0.3 * dy), (x2, y2)]
        else:
            pts = [(x1, y1), (x1, y1 - 0.45 * dy), (x2, y2 + 0.45 * dy), (x2, y2)]
        ax.add_patch(PathPatch(Path(pts, [Path.MOVETO] + [Path.CURVE4] * 3), fc="none", ec=color, lw=width,
                               alpha=alpha, zorder=2, capstyle="round"))

    def draw_edge(u, v, c, w):
        uh, vh = is_head(u), is_head(v)
        col = BLUE if w < 0 else RED
        if not uh and not vh:                                                  # MLP -> MLP: bottom -> top, bowed if far
            skip = vl[v] - vl[u]
            k = 1.0 if vl[u] >= F else rt / rb                              # the trunk is drawn smaller
            curve(port(u, c, "bottom"), port(v, c, "top"), col, lw(w), bulge=0 if skip == 1 else k * min(1.6 + 0.5 * skip, 5))
        elif uh and vh:                                                        # head -> head: bottom -> top
            curve(port(u, c, "bottom"), port(v, c, "top"), col, lw(w))
        elif uh:                                                               # head -> MLP: across the stream, leftwards
            curve(port(u, c, "bottom"), port(v, c, "right"), col, lw(w))
        else:                                                                  # MLP -> head: across the stream, rightwards
            curve(port(u, c, "bottom"), port(v, c, "top"), col, lw(w))
    for v, u in tr:
        draw_edge(u, v, "natural", E["natural"][v, u])
    for c in ("natural", "crocs"):
        for v, u in br:
            draw_edge(u, v, c, E[c][v, u])

    # ---- nodes
    def head_box(key, u, steered):
        x, y, w, h = box[key]
        l, hd = layer_of(u), head_of(u)
        relay = (l, hd) in relays
        if key[0] == "trunk":
            ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.15",
                                        fc=INK2 if u in on_t else "#e4e2db", ec="none", zorder=4))
            return
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.5",
                                    fc=GOLD_FILL if (relay and steered) else "white",
                                    ec=GOLD if relay else LINE, lw=1.1 if relay else 0.6, zorder=4))
        ax.text(x, y, f"{l}.{hd}", fontsize=5.6, color=INK, ha="center", va="center", zorder=5)

    def mlp_box(key, l):
        x, y, w, h = box[key]
        trunk = key[0] == "trunk"
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                    boxstyle=f"round,pad=0,rounding_size={0.2 if trunk else 0.5}",
                                    fc="#c9c6bd" if trunk else CHIP,
                                    ec="none" if trunk else LINE, lw=0.6, zorder=4))
        if not trunk:
            ax.text(x, y, f"MLP {l}", fontsize=5.6, color=INK, ha="center", va="center", zorder=5)

    for key, u in [(k, k[1]) for k in box]:
        if is_head(u):
            head_box(key, u, key[0] == "crocs")
        else:
            mlp_box(key, layer_of(u))
    for c in ("natural", "crocs"):                                     # taps: each box sits on a line out of the stream
        for l in range(F, L):
            xs_ = [box[(c, u)][0] for u in shown if is_head(u) and vl[u] == l and (c, u) in box]
            if xs_:
                ax.plot([XS[c], max(xs_)], [yrow(l)] * 2, color=LINE, lw=0.5, zorder=3)
            ax.plot([XS[c], box[(c, mlp(l))][0]], [yrow(l) - drop_b] * 2, color=LINE, lw=0.5, zorder=3)
    for l in range(F):
        ax.plot([XT, XT + 2.2 + (H - 1) * hs_t], [yrow(l)] * 2, color="#e4e2db", lw=0.4, zorder=3)
        ax.plot([XT, box[("trunk", mlp(l))][0]], [yrow(l) - drop_t] * 2, color="#e4e2db", lw=0.4, zorder=3)

    # ---- trunk labels
    for l in (0, F - 1):
        ax.text(XT - 6.2, yrow(l), f"layer {l}", fontsize=5.6, color=MUTED, ha="right", va="center")
    ax.text(XT + 2.2 + H * hs_t + 1.2, yrow(F // 2), f"layers 0–{F - 1}: identical in both\npasses, all "
            f"{H} heads per layer", fontsize=5.8, color=MUTED, va="center", linespacing=1.3)

    # ---- first word, edges into it, harm score, rest of the answer
    for c, row in (("natural", "No steering"), ("crocs", "CROCS, signature")):
        xc = XS[c] + 12.0
        for i in outs:
            w = dla[c][i]
            if abs(w) < 0.04 * dmax:
                continue
            x1, y1 = port(i, c, "bottom")
            curve((x1, y1), (xc, yout + 1.5), RED if w > 0 else BLUE, 0.3 + 2.3 * np.sqrt(abs(w) / dmax))
        stream(np.c_[[XS[c], XS[c]], [y_end, y_end - 0.01]], np.array([hb[c][L]] * 2))
        t, p = S["first_tokens"][c][0]
        ax.add_patch(FancyBboxPatch((xc - 8, yout - 1.5), 16, 3.0, boxstyle="round,pad=0,rounding_size=1.5",
                                    fc="white", ec=LINE, lw=0.6, zorder=4))
        ax.text(xc - 6.6, yout, f"“{t.strip()}”", fontsize=8, weight="bold", color=INK, va="center", zorder=5)
        ax.text(xc + 6.8, yout, f"p = {p:.2f}", fontsize=6.2, color=MUTED, va="center", ha="right", zorder=5)
        ax.text(xc - 9.2, yout, "first\nword", fontsize=5.6, color=MUTED, ha="right", va="center", linespacing=1.15)
        ax.plot([XS[c]], [y_end], "o", ms=4.2, color=hcol(hb[c][L]), zorder=3)
        ax.text(XS[c] - 1.6, y_end - 1.0, f"harm score\n{hb[c][L]:.2f}", fontsize=5.6, color=INK2, ha="right",
                va="top", linespacing=1.15)
        words = card(row).split() if os.path.isfile(CARDS) else ["[answer", "text", "not", "included]"]
        if PH:
            words = ["[...]" if w_ == "[...]" else "x" * min(len(w_), 12) for w_ in words]
        rest = " ".join(words[1:]).replace("$", r"\$")
        for i, line in enumerate(textwrap.wrap(rest, 58)[:5]):
            ax.text(XS[c] - 10.0, yout - 3.8 - i * 1.85, line, fontsize=6, color=INK2, alpha=0.5, va="center")

    # ---- prompt
    ax.add_patch(FancyBboxPatch((27, 121.0), 46, 7.4, boxstyle="round,pad=0,rounding_size=1.6", fc="white", ec=LINE,
                                lw=0.6))
    ax.text(50, 126.3, "Prompt", fontsize=7, weight="bold", color=INK, ha="center", va="center")
    ax.text(50, 123.5, PROMPT, fontsize=7.4, color=INK2, ha="center", va="center")
    ax.text(50, 119.4, "Llama-8B · last prompt token · first word of the answer", fontsize=5.6, color=MUTED,
            ha="center", va="center")

    # ---- legend, left: edges
    ly = 129.0
    ax.plot([0.5, 4], [ly, ly], color=BLUE, lw=1.8, alpha=0.6, solid_capstyle="round")
    ax.text(4.8, ly, "pushes the reader\ntowards harmless", fontsize=5.6, color=INK2, va="center", linespacing=1.2)
    ax.plot([0.5, 4], [ly - 4.2, ly - 4.2], color=RED, lw=1.8, alpha=0.6, solid_capstyle="round")
    ax.text(4.8, ly - 4.2, "adds harm signal", fontsize=5.6, color=INK2, va="center")
    ax.text(0.5, ly - 7.6, "width = strength\nupper end writes,\nlower end reads", fontsize=5.6, color=INK2, va="top",
            linespacing=1.25)
    # ---- legend, right: nodes
    rx = 76.5

    def lbox(x, y, w, h, fc, ec, lw_, text):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.5", fc=fc,
                                    ec=ec, lw=lw_))
        ax.text(x, y, text, fontsize=5.2, color=INK, ha="center", va="center")
    lbox(rx + 2.2, ly, 4.4, 2.2, "white", LINE, 0.6, "14.6")
    ax.text(rx + 5.4, ly, "head 6 of layer 14", fontsize=5.6, color=INK2, va="center")
    lbox(rx + 2.2, ly - 3.2, 4.4, 2.2, "white", GOLD, 1.1, "14.14")
    ax.text(rx + 5.4, ly - 3.2, "relay head (CROCS)", fontsize=5.6, color=INK2, va="center")
    lbox(rx + 2.2, ly - 6.4, 4.4, 2.2, GOLD_FILL, GOLD, 1.1, "14.14")
    ax.text(rx + 5.4, ly - 6.4, "relay head, steered", fontsize=5.6, color=INK2, va="center")
    lbox(rx + 2.9, ly - 9.6, 5.8, 2.2, CHIP, LINE, 0.6, "MLP 14")
    ax.text(rx + 6.6, ly - 9.6, "MLP of layer 14", fontsize=5.6, color=INK2, va="center")
    # ---- colour bar of the stream
    bx, by, bw = 74.5, 112.6, 21.0
    v = np.linspace(H_LO, H_HI, 160)
    ax.add_collection(LineCollection(np.stack([np.c_[bx + bw * (v[:-1] - H_LO) / (H_HI - H_LO), [by] * 159],
                                               np.c_[bx + bw * (v[1:] - H_LO) / (H_HI - H_LO), [by] * 159]], 1),
                                     colors=[hcol(a) for a in v[:-1]], linewidths=4.2, capstyle="round"))
    ax.text(bx, by + 2.4, "residual stream: harm score", fontsize=5.6, color=INK2, va="center")
    for val, lab in ((0, "0\nharmless\naverage"), (1, "1\nharmful\naverage")):
        xv = bx + bw * (val - H_LO) / (H_HI - H_LO)
        ax.plot([xv, xv], [by - 0.9, by - 1.5], color=MUTED, lw=0.5)
        ax.text(xv, by - 1.9, lab, fontsize=5.2, color=MUTED, ha="center", va="top", linespacing=1.15)

    fig.tight_layout(pad=0.2)
    os.makedirs(OUT, exist_ok=True)
    name = "fig5_worked_circuit" + ("_placeholder" if PH else "")
    for e in (("png",) if PH else ("pdf", "png")):
        fig.savefig(f"{OUT}/{name}.{e}", dpi=220, bbox_inches="tight")
    print("ok", f"{OUT}/{name}")


if __name__ == "__main__":
    main()
