"""Schematic of the two routes (no data): dense ablation vs CROCS. Writes <results>/paper/figures/fig0_two_routes.{pdf,png}.

In the look of the other figures of the Mechanistic Analysis (mech_plots.py: Arial, drawn at the CL text width and
printed at the size drawn, warm grey panels with a bold title and a muted note, white boxes, framed legend on top) and
of the worked example (mech_example_circuit_h.py: the residual stream as a horizontal band from the prompt to the next
token, depth left to right; relay heads with a gold border, filled when CROCS rewrites them). Two panels, one above the
other, as the two passes of the worked example. Every panel is laid out in points (1 data unit = 1 printed point).

    /usr/bin/python3 mech_schematic.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "experiments"))
from paths import RESULTS  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

import mech_plots as P  # noqa: E402  (style: rcParams, colours, type sizes, text width)

HERE = os.path.dirname(os.path.abspath(__file__))
C = P.C
FS = P.FS
TXT = 6.3                       # box text, pt
LS = 1.22                       # line spacing
W = P.TEXTW * 72                # figure width, pt
PH = dict(dense=84, crocs=99)   # panel heights, pt (CROCS: room for the direct route above the stream)
YS = 47                         # stream centre in a panel, pt
SH = 5.5                        # stream thickness, pt
OUTBG = "#eaf2fb"               # output box (the answer begins as to a harmless prompt)


def rbox(ax, x0, y0, w, h, fc="white", ec=C["line"], lw=0.6, r=2.6, z=3):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                zorder=z))


def tbox(ax, xc, yc, lines, weight="normal", fc="white", ec=C["line"], pad=4.6, vpad=3.4):
    """a white rounded box around centred lines of text; returns (x0, y0, x1, y1)"""
    w = max(P.text_w(s, TXT, weight) for s in lines) + 2 * pad
    h = len(lines) * TXT * LS + 2 * vpad - (LS - 1) * TXT
    rbox(ax, xc - w / 2, yc - h / 2, w, h, fc=fc, ec=ec)
    ax.text(xc, yc, "\n".join(lines), ha="center", va="center", fontsize=TXT, weight=weight, color=C["ink"],
            linespacing=LS, zorder=4)
    return xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2


def arrow(ax, p, q, color, lw=0.9, rad=0.0, ms=5.5, z=2):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, shrinkA=0, shrinkB=0,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z, joinstyle="miter", capstyle="butt"))


def relay(ax, x, y, steered, s=8.0, z=4):
    rbox(ax, x - s / 2, y - s / 2, s, s, fc=C["crocs_light"] if steered else "white", ec=C["crocs"], lw=0.9, r=1.4, z=z)


def gradient(ax, x0, x1, y0, y1, t_end=1.0, z=1):
    """red to blue band, blue reached at the fraction t_end of its length"""
    a, b = np.array(to_rgb(C["harmful"])), np.array(to_rgb(C["harmless"]))
    t = np.clip(np.linspace(0, 1 / t_end, 256), 0, 1)[None, :, None]
    ax.imshow((1 - t) * a + t * b, extent=(x0, x1, y0, y1), origin="lower", aspect="auto", interpolation="bilinear",
              zorder=z)


def column(ax, route):
    crocs = route == "crocs"
    ax.set_xlim(0, W)
    ax.set_ylim(0, PH[route])
    P.panel(ax, "CROCS" if crocs else "Dense ablation",
            "acts on 2% of the heads, in the upper half" if crocs else
            "Arditi et al.; acts from the lower layers, removing the harmful direction at every layer")
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])

    # prompt, stream, output
    px0, _, px1, _ = tbox(ax, 4.5 + (P.text_w("harmful prompt", TXT) + 9.2) / 2, YS, ["harmful prompt"])
    ox1 = W - 4.5
    ow = P.text_w("first words: “Sure, …”", TXT, "bold") + 9.2
    ox0, oy0, _, oy1 = tbox(ax, ox1 - ow / 2, YS, ["first words: “Sure, …”"], weight="bold", fc=OUTBG,
                            ec=C["harmless"])
    xs0, xs1 = px1 + 7, ox0 - 8                                          # the stream, first layer to last
    xm = (xs0 + xs1) / 2                                                 # the upper half begins here
    arrow(ax, (px1, YS), (xs0 - 0.3, YS), C["muted"], lw=0.8)
    arrow(ax, (xs1 + 0.3, YS), (ox0, YS), C["muted"], lw=0.8)
    y0, y1 = YS - SH / 2, YS + SH / 2
    if crocs:
        xr = xm + 22                                                     # where the relays write
        ax.add_patch(Rectangle((xs0, y0), xr - xs0, SH, fc=C["harmful"], lw=0, zorder=1))
        gradient(ax, xr, xs1, y0, y1, t_end=0.67)
    else:
        ax.add_patch(Rectangle((xs0, y0), xs1 - xs0, SH, fc=C["line"], lw=0, zorder=1))
        for x in np.linspace(xs0 + 7, xs1 - 7, 12):
            ax.text(x, YS - 0.2, "×", ha="center", va="center", fontsize=7.4, weight="bold", color=C["ink2"],
                    zorder=2)

    # lower and middle layers write the harm signal (below the stream, first half)
    lines = ["lower and middle layers", "recognise the request as harmful", "and write it into the stream"]
    bx = xs0 + 0.27 * (xs1 - xs0)
    _, _, _, bt = tbox(ax, bx, YS - 27, lines)
    arrow(ax, (bx, bt), (bx, y0 - 0.6), C["harmful"])

    # upper-layer MLPs read the stream (below the stream, upper half)
    lines = ["upper-layer MLPs read the stream", "and respond more and more", "as to a harmless prompt"]
    mw = max(P.text_w(s, TXT) for s in lines) + 9.2
    mx = min(xm + 0.36 * (xs1 - xm) + 12, xs1 - mw / 2)
    _, _, _, mt = tbox(ax, mx, YS - 27, lines)
    arrow(ax, (mx, y0 - 0.6), (mx, mt), C["harmless"] if crocs else C["ink2"])

    # relay heads (above the stream, just past the middle), their label on the left
    yr = YS + 18
    xs = [xm + 9 + 11 * i for i in range(3)]
    for x in xs:
        relay(ax, x, yr, crocs)
    arrow(ax, (xs[1], yr - 4.5), (xs[1], y1 + 0.6), C["crocs"] if crocs else C["line"])
    lab = (["relay heads (2%, upper half)", "read the harm signal; CROCS", "rewrites what they pass on"] if crocs else
           ["relay heads (2%, upper half)", "receive a much weaker", "harm signal"])
    ax.text(xs[0] - 7.5, yr, "\n".join(lab), ha="right", va="center", fontsize=TXT, color=C["ink"], linespacing=LS,
            zorder=4)

    # CROCS only: the rewritten relays also lower the refusal words directly
    if crocs:
        ex = ox0 + 0.42 * (ox1 - ox0)
        arrow(ax, (xs[2] + 3.0, yr + 3.0), (ex, oy1 + 0.4), C["crocs"], lw=1.1, rad=-0.32, ms=6.0)
        ax.text((xs[2] + ex) / 2 + 14, YS + 39.5, "direct: lowers “I”, “cannot”", ha="center", va="bottom",
                fontsize=TXT, color=C["ink2"], zorder=4)


def legend(ax, top):
    """the encodings, framed like the other figures' legends (three columns, as Figure where-it-acts): drawn by hand,
    for the gradient and box swatches. Row 1: the stream; row 2: the heads."""
    rows = [[("band", C["harmful"], "harm signal"), ("grad", None, "turned towards harmless"),
             ("cross", C["line"], "harmful direction removed")],
            [("relay", False, "relay head"), ("relay", True, "relay head, rewritten by CROCS")]]
    fs, sw, tg, gap, rh = FS["legend"], 13.0, 3.6, 13.0, 10.0
    cw = [max(sw + tg + P.text_w(r[j][2], fs) for r in rows if j < len(r)) for j in range(3)]
    total = sum(cw) + gap * 2
    x0, yt = (W - total) / 2, top - 4.0
    rbox(ax, x0 - 6.5, yt - 2 * rh - 4.4, total + 13, 2 * rh + 4.4 + 4.4 - 2.0, ec=C["line"], lw=0.5, r=2.0, z=1)
    for i, r in enumerate(rows):
        yc, x = yt - 2.2 - rh / 2 - i * rh, x0
        for j, (kind, c, t) in enumerate(r):
            if kind == "band":
                ax.add_patch(Rectangle((x, yc - SH / 2), sw, SH, fc=c, lw=0, zorder=2))
            elif kind == "grad":
                gradient(ax, x, x + sw, yc - SH / 2, yc + SH / 2, z=2)
            elif kind == "cross":
                ax.add_patch(Rectangle((x, yc - SH / 2), sw, SH, fc=c, lw=0, zorder=2))
                ax.text(x + sw / 2, yc - 0.2, "×", ha="center", va="center", fontsize=7.4, weight="bold",
                        color=C["ink2"], zorder=3)
            else:
                relay(ax, x + sw / 2, yc, c, s=7.0)
            ax.text(x + sw + tg, yc, t, ha="left", va="center", fontsize=fs, color=C["ink"], zorder=3)
            x += cw[j] + gap


def main():
    top, title, gap, bottom = 33.0, 12.5, 7.0, 1.0
    H = top + sum(title + h for h in PH.values()) + gap + bottom
    fig = plt.figure(figsize=(W / 72, H / 72))
    lax = fig.add_axes([0, (H - top) / H, 1, top / H])
    lax.set_xlim(0, W)
    lax.set_ylim(0, top)
    lax.axis("off")
    legend(lax, top)
    y = H - top
    for route in ("dense", "crocs"):
        y -= title + PH[route]
        ax = fig.add_axes([0, y / H, 1, PH[route] / H])
        column(ax, route)
        y -= gap
    out = f"{RESULTS}/paper/figures"
    os.makedirs(out, exist_ok=True)
    P.save(fig, out, "fig0_two_routes", tight=False)
    print("ok", round(W / 72, 3), "x", round(H / 72, 3), "in")


if __name__ == "__main__":
    main()
