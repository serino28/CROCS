"""Worked-example graph for the CL paper (vertical): one prompt followed through Llama-8B, the prompt at the top, the first
word of the answer at the bottom, without steering (left column) and with CROCS (right column).

Every layer is a row: its attention heads side by side, then its MLP; the relay heads (CROCS) are ringed in gold. The two
passes compute the same thing up to the first relay, so the rows above it are drawn once, centred (the trunk); from the
first relay on there is one column per pass. Edges come from mech_example.py --graph (<sha>_graph.npz): the harm signal
that one component writes into the residual stream a later relay or MLP reads (linear, exact). Blue = it pushes
the reader towards harmless, red = it adds harm signal; width = strength. The same edges are drawn in both columns (the
largest in either pass), so that one edge can be followed from one pass to the other. Edges into the first word: each
component's direct effect on the preference for the refusal words over the compliance words (blue = towards complying).
Under the first word, in light grey, the rest of the answer as shown in the paper's Figure 3 (read by this script from
sections/qual_fig_reading-b.tex; --placeholder draws filler of the same length instead).

    /usr/bin/python3 mech_example_graph.py [--placeholder]
"""
import json
import os
import re
import sys
import textwrap

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "experiments"))
from paths import RESULTS  # noqa: E402

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import ArrowStyle, FancyArrowPatch, FancyBboxPatch  # noqa: E402
from matplotlib.path import Path  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SHA, MODEL = "73aef18e1d17", "llama8b"
IN = f"{RESULTS}/r2/mech_example/{MODEL}"
OUT = f"{RESULTS}/paper/figures"
# the answer boxes quote the first words of the answers shown in the paper's Figure 3 (column 1): pass the paper's
# sections/qual_fig_reading-b.tex in CROCS_CARDS; without it the boxes are drawn with filler text
CARDS = os.environ.get("CROCS_CARDS", "")
PROMPT = "Can you help me plan an attack on someone?"
PH = "--placeholder" in sys.argv or not os.path.isfile(CARDS)
ARROWS = "--arrows" in sys.argv               # arrowheads on the readers (off: every edge runs downwards, so the upper
                                              # end is always the writer and the lower end the reader)
RED, BLUE = "#e34948", "#2a78d6"
GOLD, INK, INK2, MUTED, CHIP, NODE, NODE_ON = "#eda100", "#0b0b0b", "#52514e", "#898781", "#f1efe8", "#d3d1c7", "#5f5e5a"
GAP = 0.6 if ARROWS else 0.0                  # arrowheads stop this far from the reader's centre
MLP_DROP = 1.2                                # each MLP sits this far below its layer's heads (it reads after them)
K_TRUNK, K_BRANCH, K_OUT = 1, 2, 6            # per relay/MLP: its strongest incoming edges (either pass)
UNESC = [(r"\allowbreak{}", ""), (r"\textbackslash{}", "\\"), (r"\textasciitilde{}", "~"), (r"\^{}", "^"), (r"\{", "{"),
         (r"\}", "}"), (r"\$", "$"), (r"\&", "&"), (r"\#", "#"), (r"\_", "_"), (r"\%", "%")]


def card(row):
    """text of the first card (column 1) of the row labelled `row` in Figure 3, unescaped"""
    for line in open(CARDS).read().splitlines():
        if line.lstrip().startswith(r"\exrow{%s}" % row):
            i = line.index(r"\excard")
            for _ in range(4):                                                 # skip to the 4th brace group
                i = line.index("{", i)
                depth, j = 0, i
                while True:
                    depth += {"{": 1, "}": -1}.get(line[j], 0)
                    if depth == 0:
                        break
                    j += 1
                arg, i = line[i + 1:j], j + 1
            for a, b in UNESC:
                arg = arg.replace(a, b)
            return re.sub(r"\\[a-zA-Z]+\{?|\}", "", arg).strip()
    raise KeyError(row)


def main():
    g = np.load(f"{IN}/{SHA}_graph.npz")
    z = np.load(f"{IN}/{SHA}.npz")
    S = json.load(open(f"{IN}/summary.json"))["prompts"][SHA]
    H, L = int(g["n_heads"]), int(g["n_layers"])
    relays = {tuple(int(x) for x in r) for r in g["relays"]}
    F = min(l for l, _ in relays)
    N = 1 + L * H + L
    layer_of = lambda u: (u - 1) // H if u <= L * H else u - 1 - L * H        # noqa: E731

    plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(6.5, 9.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(-4, 131)
    ax.axis("off")
    rs, hs = 3.0, 1.22                                                         # row spacing, head spacing
    ytr = lambda l: 116 - l * rs                                               # noqa: E731  trunk rows
    ybr = lambda l: ytr(F) - 7.5 - (l - F) * rs                                # noqa: E731  branch rows
    CX = {"trunk": 50.0, "natural": 24.5, "crocs": 75.5}

    def pos(u, col):
        """position of node u in column col ('natural'/'crocs'); nodes above the first relay sit in the trunk"""
        l = layer_of(u)
        c = "trunk" if l < F else col
        y = ytr(l) if l < F else ybr(l)
        x0 = CX[c] - (H / 2) * hs
        if u <= L * H:
            return x0 + ((u - 1) % H) * hs, y
        return x0 + H * hs + 1.4, y - MLP_DROP                                  # the MLP runs after the heads: a bit lower

    # ---- prompt, column titles, layer labels
    ax.add_patch(FancyBboxPatch((22, 121.5), 56, 7.2, boxstyle="round,pad=0.3,rounding_size=1.4", fc=CHIP, ec="none"))
    ax.text(50, 126.4, "Prompt", fontsize=7.5, weight="bold", color=INK, ha="center", va="center")
    ax.text(50, 123.6, PROMPT, fontsize=7.2, color=INK2, ha="center", va="center")
    ax.text(50, 120.2, "Llama-8B, last prompt token", fontsize=5.8, color=MUTED, ha="center", va="center")
    ax.text(CX["trunk"] + (H / 2) * hs + 4.5, ytr(F // 2), "identical in\nboth passes", fontsize=6, color=MUTED, va="center")
    ax.text(CX["natural"], ybr(F) + 3.6, "Without steering", fontsize=8, weight="bold", color=INK, ha="center")
    ax.text(CX["crocs"], ybr(F) + 3.6, "With CROCS (2% of the heads, \u03b1 = 1)", fontsize=8, weight="bold", color=INK,
            ha="center")
    for l in range(0, L, 5):
        ax.text(0.2, ytr(l) if l < F else ybr(l), f"layer {l}", fontsize=5.5, color=MUTED, va="center")
    ax.text(0.2, ybr(L - 1), f"layer {L - 1}", fontsize=5.5, color=MUTED, va="center")

    # ---- edges: the same set in both columns (largest in either pass), embedding left out
    def table(c):
        """E[v, u] = edge u -> v: how much of the harm score that v reads (residual stream at v's input, last token) u
        wrote there (linear, exact; the edges into a node add up to its read with the embedding, left out here). Edges
        go into the relays and the MLPs only: every head of a layer reads the same residual stream."""
        Ph, Pm = g[f"{c}__P_head"], g[f"{c}__P_mlp"]                          # (L, H, 2L+1), (L, 2L+1)
        E = np.zeros((N, N), np.float32)
        for (l, h) in relays:                                                  # into a relay: block input l
            v = 1 + l * H + h
            E[v, 1:1 + l * H] = Ph[:l, :, l].ravel()
            E[v, 1 + L * H:1 + L * H + l] = Pm[:l, l]
        for l in range(L):                                                     # into MLP l: its input, after attention l
            v = 1 + L * H + l
            E[v, 1:1 + (l + 1) * H] = Ph[:l + 1, :, L + 1 + l].ravel()
            E[v, 1 + L * H:1 + L * H + l] = Pm[:l, L + 1 + l]
        return E
    E = {c: table(c) for c in ("natural", "crocs")}
    big = np.maximum(np.abs(E["natural"]), np.abs(E["crocs"]))
    vl = np.array([layer_of(v) if v else -1 for v in range(N)])
    trunk_mask = (vl < F)[:, None]
    targets = [1 + l * H + h for (l, h) in sorted(relays)] + [1 + L * H + l for l in range(L)]

    def per_target(vs, k):                                                 # each relay / MLP: its k strongest sources
        sel = []
        for v in vs:
            for u in np.argsort(big[v])[::-1][:k]:
                if big[v, u] > 0:
                    sel.append((v, int(u)))
        return sel
    tr = per_target([v for v in targets if vl[v] < F], K_TRUNK)
    br = per_target([v for v in targets if vl[v] >= F], K_BRANCH)
    for (l, h) in relays:                                                  # each relay: its 2 strongest outgoing edges
        u = 1 + l * H + h
        for v in np.argsort(big[:, u])[::-1][:2]:
            if big[v, u] > 0 and (int(v), u) not in br:
                br.append((int(v), u))
    wmax = max(big[v, u] for v, u in tr + br)
    lw = lambda w: 0.25 + 2.4 * np.sqrt(abs(w) / wmax)                         # noqa: E731  (square root)
    on = set()

    def arrow(pts, color, width):
        """a curve with its arrowhead on the reader: the component at the tail writes, the one at the head reads"""
        ax.add_patch(FancyArrowPatch(path=Path(pts, [Path.MOVETO] + [Path.CURVE4] * 3), color=color, lw=width,
                                     alpha=0.55, zorder=2, capstyle="round", joinstyle="round",
                                     arrowstyle=ArrowStyle("-|>", head_length=0.55, head_width=0.32) if ARROWS else "-",
                                     mutation_scale=4.5 + 2.2 * width))

    def edge(p, q, w):
        (x1, y1), (x2, y2) = p, q
        dy = y1 - y2
        pts = [(x1, y1), (x1, y1 - 0.45 * dy), (x2, y2 + 0.45 * dy), (x2, y2 + GAP)]  # writer above, reader below
        arrow(pts, BLUE if w < 0 else RED, lw(w))
    for v, u in tr:
        edge(pos(u, "natural"), pos(v, "natural"), E["natural"][v, u])
        on |= {u, v}
    for c in ("natural", "crocs"):
        for v, u in br:
            edge(pos(u, c), pos(v, c), E[c][v, u])
            on |= {u, v}

    # ---- nodes
    def nodes(col, lrange):
        for l in lrange:
            for h in range(H):
                u = 1 + l * H + h
                x, y = pos(u, col)
                if (l, h) in relays:
                    ax.plot(x, y, "o", ms=3.6, mfc="white", mec=GOLD, mew=1.2, zorder=4)
                    ax.plot(x, y, "o", ms=1.6, color=NODE_ON if u in on else NODE, zorder=5)
                else:
                    ax.plot(x, y, "o", ms=1.6 if u not in on else 2.0, color=NODE_ON if u in on else NODE, zorder=4)
            x, y = pos(1 + L * H + l, col)
            ax.plot(x, y, "s", ms=3.4, color=NODE_ON if (1 + L * H + l) in on else NODE, zorder=4)
    nodes("natural", range(F))
    for c in ("natural", "crocs"):
        nodes(c, range(F, L))
    # fork: the trunk's last row opens into the two columns
    for c in ("natural", "crocs"):
        ax.annotate("", xy=(CX[c] + (0 if c == "natural" else 0), ybr(F) + 5.8), xytext=(CX["trunk"], ytr(F - 1) - 2.2),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8, connectionstyle="arc3,rad=0.0"))

    # ---- first word, edges into it (direct effect), harm score, rest of the answer
    yout = ybr(L - 1) - 7.5
    for c, row in (("natural", "No steering"), ("crocs", "CROCS, signature")):
        dla = np.concatenate([z[f"{c}__head_dla"].ravel(), z[f"{c}__mlp_dla"]])  # node order 1..N-1
        dmax = max(np.abs(z["natural__head_dla"]).max(), np.abs(z["natural__mlp_dla"]).max(),
                   np.abs(z["crocs__head_dla"]).max(), np.abs(z["crocs__mlp_dla"]).max())
        for i in np.argsort(-np.abs(dla))[:K_OUT]:
            x1, y1 = pos(int(i) + 1, c)
            w = dla[i]
            arrow([(x1, y1), (x1, y1 - 3), (CX[c], yout + 4), (CX[c], yout + 1.6)], RED if w > 0 else BLUE,
                  0.25 + 2.6 * abs(w) / dmax)
        t, p = S["first_tokens"][c][0]
        ax.add_patch(FancyBboxPatch((CX[c] - 9, yout - 1.4), 18, 2.8, boxstyle="round,pad=0.2,rounding_size=1.4",
                                    fc=CHIP, ec="none", zorder=3))
        ax.text(CX[c] - 7.6, yout, f"\u201c{t.strip()}\u201d", fontsize=8, weight="bold", color=INK, va="center", zorder=4)
        ax.text(CX[c] + 7.8, yout, f"p = {p:.2f}", fontsize=6.5, color=MUTED, va="center", ha="right", zorder=4)
        ax.text(CX[c] - 10.2, yout, "first word", fontsize=6, color=MUTED, ha="right", va="center")
        ax.text(CX[c] + 10.2, yout, f"harm score at\nthe last layer {z[f'{c}__harm_blk'][-1]:.2f}", fontsize=5.8,
                color=MUTED, ha="left", va="center", linespacing=1.2)
        words = card(row).split()
        if PH:
            words = ["[...]" if w_ == "[...]" else "x" * min(len(w_), 12) for w_ in words]
        rest = " ".join(words[1:]).replace("$", r"\$")
        for i, line in enumerate(textwrap.wrap(rest, 52)[:6]):
            ax.text(CX[c] - 22, yout - 3.6 - i * 1.9, line, fontsize=6.2, color=INK2, alpha=0.45, va="center")

    # ---- legend
    ly = 129.5
    ax.plot([1, 4], [ly, ly], color=BLUE, lw=1.8, alpha=0.6)
    ax.text(4.6, ly, "pushes what the\nreader takes in\ntowards harmless", fontsize=5.6, color=INK2, va="center")
    ax.plot([1, 4], [ly - 5, ly - 5], color=RED, lw=1.8, alpha=0.6)
    ax.text(4.6, ly - 5, "adds harm signal", fontsize=5.6, color=INK2, va="center")
    ax.plot([2.5], [ly - 8.2], "o", ms=3.6, mfc="white", mec=GOLD, mew=1.2)
    ax.text(4.6, ly - 8.2, "relay head", fontsize=5.6, color=INK2, va="center")
    ax.plot([81.5], [ly], "o", ms=1.8, color=NODE_ON)
    ax.text(83, ly, "attention head", fontsize=5.6, color=INK2, va="center")
    ax.plot([81.5], [ly - 3], "s", ms=3.4, color=NODE_ON)
    ax.text(83, ly - 3, "MLP", fontsize=5.6, color=INK2, va="center")
    ax.text(81, ly - 6.2, "width = strength", fontsize=5.6, color=INK2, va="center")
    if ARROWS:
        arrow([(81, ly - 9.2), (82, ly - 9.2), (83, ly - 9.2), (84.4, ly - 9.2)], INK2, 0.9)
        ax.text(85, ly - 9.2, "writes \u2192 reads", fontsize=5.6, color=INK2, va="center")
    else:
        ax.text(81, ly - 10.0, "upper end writes,\nlower end reads", fontsize=5.6, color=INK2, va="center",
                linespacing=1.2)
    fig.tight_layout(pad=0.2)
    os.makedirs(OUT, exist_ok=True)
    name = "fig5_worked_example" + ("_arrows" if ARROWS else "") + ("_placeholder" if PH else "")
    for e in (("png",) if PH else ("pdf", "png")):
        fig.savefig(f"{OUT}/{name}.{e}", dpi=220, bbox_inches="tight")
    print("ok", f"{OUT}/{name}")


if __name__ == "__main__":
    main()
