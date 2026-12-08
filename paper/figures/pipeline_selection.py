"""CROCS head selection, as one continuous scene per stage (schematic, synthetic values, no data).
Row 1, correlational ranking: prompts -> (1a) head outputs -> (1b) one LDA direction per head -> (1c) AUROC score ->
(1d) all heads ranked, top 15% = pool. Row 2, causal re-ranking: harmful query set Q -> (2a) forward + one backward pass
(refusal objective, gradient at every head) -> (2b) mean-ablation of a pool head -> (2c) first-order effect ->
(2d) pool re-ranked, top 2% kept -> selected heads. Each step's output is the next step's input.
SVG in an HTML page, printed to a vector PDF by headless Chrome: <results>/paper/figures/fig_pipeline_selection.{html,pdf,png}

    /usr/bin/python3 pipeline_selection.py
"""
import math
import os
import random
import subprocess
import sys
from xml.sax.saxutils import escape
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "experiments"))
from paths import RESULTS  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{RESULTS}/paper/figures"
NAME = "fig_pipeline_selection"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

W, H = 1872, 1040                       # units of 1/4 pt: 468 x 260 pt (6.5 x 3.61 in)
C = dict(ink="#23272e", ink2="#4f555d", muted="#868b92", line="#b9bcc2", faint="#e3e5e8", paper="#ffffff",
         safe="#2a6fd0", harm="#d8433f", gold="#e3a008", gold_d="#9b6b00",
         s1="#c27a12", s1d="#8a5208", s1t="#fbf6ee", s1l="#ecd3a8",
         s2="#16807c", s2d="#0d5552", s2t="#eef6f5", s2l="#b6dad7")
SANS = "'Avenir Next', 'Helvetica Neue', Arial, sans-serif"
SERIF = "'STIXGeneral', 'Times New Roman', serif"
svg = []


# ------------------------------------------------------------------------------------------------ primitives
def add(s):
    svg.append(s)


def f(v):
    return f"{v:.1f}"


def rect(x, y, w, h, rx=0, fill="none", stroke="none", sw=1.0, dash=None, op=1.0):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    add(f'<rect x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="{rx}" fill="{fill}" stroke="{stroke}" '
        f'stroke-width="{sw}" opacity="{op}"{d}/>')


def line(x1, y1, x2, y2, stroke=C["line"], sw=2.0, dash=None, op=1.0):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    add(f'<line x1="{f(x1)}" y1="{f(y1)}" x2="{f(x2)}" y2="{f(y2)}" stroke="{stroke}" stroke-width="{sw}" '
        f'stroke-linecap="round" opacity="{op}"{d}/>')


def path(d, fill="none", stroke="none", sw=2.0, dash=None, op=1.0):
    dd = f' stroke-dasharray="{dash}"' if dash else ""
    add(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round" '
        f'stroke-linecap="round" opacity="{op}"{dd}/>')


def poly(pts, **kw):
    path("M" + " L".join(f"{f(a)},{f(b)}" for a, b in pts) + " Z", **kw)


def circle(cx, cy, r, fill="none", stroke="none", sw=1.0, op=1.0):
    add(f'<circle cx="{f(cx)}" cy="{f(cy)}" r="{f(r)}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" '
        f'opacity="{op}"/>')


def text(x, y, s, size=20, fill=C["ink"], weight=500, anchor="start", family=SANS, style="normal", rotate=None):
    tr = f' transform="rotate({rotate} {f(x)} {f(y)})"' if rotate is not None else ""
    add(f'<text x="{f(x)}" y="{f(y)}" font-family="{family}" font-size="{size}" font-weight="{weight}" '
        f'font-style="{style}" fill="{fill}" text-anchor="{anchor}"{tr}>{escape(s)}</text>')


def math_text(x, y, segs, size=24, fill=C["ink"], anchor="start"):
    """segs: (text, flags[, colour]); flags: i italic, b subscript, p superscript"""
    out, cur = [], 0.0
    for seg in segs:
        t, kind = seg[0], seg[1]
        col = seg[2] if len(seg) > 2 else None
        target = 0.30 * size if "b" in kind else (-0.42 * size if "p" in kind else 0.0)
        fs = size * (0.68 if ("b" in kind or "p" in kind) else 1.0)
        out.append(f'<tspan dy="{f(target - cur)}" font-size="{f(fs)}" font-style="{"italic" if "i" in kind else "normal"}"'
                   + (f' fill="{col}"' if col else "") + f'>{escape(t)}</tspan>')
        cur = target
    add(f'<text x="{f(x)}" y="{f(y)}" font-family="{SERIF}" fill="{fill}" text-anchor="{anchor}">{"".join(out)}</text>')


def arrow(x1, y1, x2, y2, col=C["ink2"], sw=2.2, head=7, dash=None):
    a = math.atan2(y2 - y1, x2 - x1)
    bx, by = x2 - head * 1.6 * math.cos(a), y2 - head * 1.6 * math.sin(a)
    line(x1, y1, bx, by, stroke=col, sw=sw, dash=dash)
    poly([(x2, y2), (bx + head * math.cos(a + math.pi / 2), by + head * math.sin(a + math.pi / 2)),
          (bx + head * math.cos(a - math.pi / 2), by + head * math.sin(a - math.pi / 2))], fill=col, stroke=col, sw=1)


def mix(c1, c2, t):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(a[k] + (b[k] - a[k]) * t):02x}" for k in range(3))


def ramp(v, stops):
    """piecewise-linear colour ramp; stops: [(value, hex), ...]"""
    if v <= stops[0][0]:
        return stops[0][1]
    for (v0, c0), (v1, c1) in zip(stops, stops[1:]):
        if v <= v1:
            return mix(c0, c1, (v - v0) / (v1 - v0))
    return stops[-1][1]


def P3(o, s, p, az=-38, el=24):
    """orthographic view of a 3-D point (x, y, z; z up): screen x, screen y, depth (larger = farther)"""
    a, e = math.radians(az), math.radians(el)
    x, y, z = p
    xr = x * math.cos(a) - y * math.sin(a)
    yr = x * math.sin(a) + y * math.cos(a)
    return o[0] + s * xr, o[1] - s * (z * math.cos(e) + yr * math.sin(e)), yr * math.cos(e) - z * math.sin(e)


def badge(x, y, sid, name, sub, k):
    """step label: coloured tag with the step id, the step name, and one line under it"""
    rect(x, y - 21, 44, 28, rx=7, fill=C[k])
    text(x + 22, y - 0.5, sid, size=19, fill="#ffffff", weight=700, anchor="middle")
    text(x + 54, y, name, size=23, fill=C[k + "d"], weight=700)
    if sub:
        text(x + 54, y + 23, sub, size=16, fill=C["muted"], weight=500)


def flow(x1, y, x2, col=C["ink2"]):
    arrow(x1, y, x2, y, col=col, sw=2.4, head=7)


# ------------------------------------------------------------------------------------------------ synthetic content
rng = random.Random(7)
NL, NH = 12, 16                                         # schematic model: 12 layers x 16 heads
AUC = [[0.0] * NH for _ in range(NL)]
for l in range(NL):
    depth = l / (NL - 1)
    for h in range(NH):
        base = 0.56 + 0.30 / (1 + math.exp(-(depth - 0.42) / 0.11))
        AUC[l][h] = min(0.995, max(0.5, base + rng.gauss(0, 0.06) * (0.6 + depth)))
flat = sorted(((AUC[l][h], l, h) for l in range(NL) for h in range(NH)), reverse=True)
POOL = [(l, h) for _, l, h in flat[: round(0.15 * NL * NH)]]
K = round(0.02 * NL * NH)
S = {lh: rng.gauss(0, 1) + (0.9 if lh[0] >= NL // 2 else -0.4) for lh in POOL}
SEL = sorted(POOL, key=lambda lh: -S[lh])[:K]


def head_map(x, y, cs, mode, k):
    """layers (rows, first layer at the bottom) x heads (columns)"""
    for l in range(NL):
        for h in range(NH):
            cx, cy = x + h * cs, y + (NL - 1 - l) * cs
            if mode == "auroc":
                fill = ramp(AUC[l][h], [(0.5, "#fbf7f0"), (0.72, "#efc98a"), (0.88, "#d48f2a"), (1.0, "#8a5208")])
            else:
                fill = C["gold"] if (l, h) in SEL else ("#f6ecd9" if (l, h) in POOL else "#eef0f2")
            rect(cx + 0.6, cy + 0.6, cs - 1.2, cs - 1.2, rx=1.5, fill=fill)
    for (l, h) in POOL:
        cx, cy = x + h * cs, y + (NL - 1 - l) * cs
        if mode == "auroc":
            rect(cx + 0.8, cy + 0.8, cs - 1.6, cs - 1.6, rx=1.5, stroke=C["ink"], sw=1.6)
        elif (l, h) in SEL:
            rect(cx + 0.8, cy + 0.8, cs - 1.6, cs - 1.6, rx=1.5, stroke=C["gold_d"], sw=1.6)


# ------------------------------------------------------------------------------------------------ row 1
def header(y0, num, title, sub, k, sub_x):
    rect(8, y0, W - 16, 492, rx=16, fill=C[k + "t"])
    rect(8, y0, 6, 492, rx=3, fill=C[k])
    text(34, y0 + 44, num, size=30, fill=C[k], weight=700)
    text(60, y0 + 44, title, size=30, fill=C[k + "d"], weight=700)
    text(sub_x, y0 + 44, sub, size=18, fill=C["muted"], weight=500)


def row1(y0):
    k = "s1"
    header(y0, "1", "Correlational ranking",
           "every head is scored by how well its output separates safe from harmful prompts", k, 418)
    yl = y0 + 100
    cy = y0 + 300

    # input: prompts (fit sample)
    for lab, col, dx, dy in (("safe", C["safe"], 0, -56), ("harmful", C["harm"], 14, 20)):
        x, y = 30 + dx, cy + dy - 40
        rect(x, y, 126, 80, rx=8, fill="#ffffff", stroke=col, sw=1.8)
        text(x + 12, y + 24, lab, size=20, fill=col, weight=700)
        for m, wd in enumerate((94, 80, 102, 58)):
            rect(x + 12, y + 35 + m * 10, wd, 4.5, rx=2.2, fill=col, op=0.28)
    text(100, cy + 104, "fit prompts", size=19, fill=C["ink2"], weight=600, anchor="middle")
    text(100, cy + 126, "train | validation", size=18, fill=C["muted"], weight=500, anchor="middle")
    flow(180, cy, 214)

    # 1a: the model as layers x heads; one head's output at the last prompt token
    badge(232, yl, "1a", "Read every head", "each head's output, at the last prompt token", k)
    bx, pw, ph, sk, gap, nhd = 248, 168, 26, 48, 28, 8
    hi = None
    for n in range(6):
        ty = cy + 74 - n * gap
        poly([(bx + sk, ty), (bx + sk + pw, ty), (bx + pw, ty + ph), (bx, ty + ph)], fill="#ffffff", stroke=C["s1"],
             sw=1.4)
        for c in range(1, nhd):
            t = c / nhd
            line(bx + sk + pw * t, ty, bx + pw * t, ty + ph, stroke=C["s1l"], sw=1.0)
        if n == 3:
            q = [(bx + sk + pw * 5 / nhd, ty), (bx + sk + pw * 6 / nhd, ty), (bx + pw * 6 / nhd, ty + ph),
                 (bx + pw * 5 / nhd, ty + ph)]
            poly(q, fill=C["s1"], stroke=C["s1d"], sw=1.2)
            hi = ((q[0][0] + q[2][0]) / 2, (q[0][1] + q[2][1]) / 2)
    arrow(bx - 12, cy + 104, bx - 12, cy - 78, col=C["muted"], sw=1.6, head=5)
    text(bx - 22, cy + 12, "layers", size=18, fill=C["muted"], weight=600, anchor="middle", rotate=-90)
    text(bx + pw / 2, cy + 128, "heads", size=18, fill=C["muted"], weight=600, anchor="middle")

    # output of 1a: the activation matrix of head (l, h)
    mx, my, mw, mh, nr, nc = 500, cy - 96, 112, 188, 12, 7
    line(hi[0], hi[1], mx - 4, my + 26, stroke=C["s1d"], sw=1.4, dash="4 4")
    rr = random.Random(2)
    for r in range(nr):
        col = C["safe"] if r < 6 else C["harm"]
        for c in range(nc):
            rect(mx + c * mw / nc + 0.8, my + r * mh / nr + 0.8, mw / nc - 1.6, mh / nr - 1.6, rx=1,
                 fill=mix("#ffffff", col, 0.18 + 0.5 * rr.random()))
    rect(mx - 2, my - 2, mw + 4, mh + 4, rx=3, stroke=C["ink2"], sw=1.4)
    math_text(mx + mw / 2, my - 12, [("Z", "i"), ("ℓ,h", "ib")], size=25, fill=C["ink"], anchor="middle")
    text(mx + mw / 2, my + mh + 26, "prompts × d", size=18, fill=C["muted"], weight=600, anchor="middle")
    flow(mx + mw + 10, cy, mx + mw + 46)

    # 1b: the head's activations in 3-D, LDA direction and boundary
    badge(680, yl, "1b", "Fit one direction", "diagonal LDA, training split", k)
    o, s = (838, cy + 8), 84
    rs = random.Random(3)
    mu_s, mu_h = (-0.95, 0.10, 0.18), (0.95, -0.10, -0.18)
    pts = [(tuple(mu[i] + rs.gauss(0, 0.27) for i in range(3)), col)
           for mu, col in ((mu_s, C["safe"]), (mu_h, C["harm"])) for _ in range(24)]
    wv = [mu_h[i] - mu_s[i] for i in range(3)]
    wn = math.sqrt(sum(v * v for v in wv))
    wu = [v / wn for v in wv]
    a1 = [-wu[1], wu[0], 0.0]
    n1 = math.sqrt(sum(v * v for v in a1))
    a1 = [v / n1 for v in a1]
    a2 = [wu[1] * a1[2] - wu[2] * a1[1], wu[2] * a1[0] - wu[0] * a1[2], wu[0] * a1[1] - wu[1] * a1[0]]
    corner = (-1.7, -1.0, -1.05)
    for d3 in ((0.9, 0, 0), (0, 0.9, 0), (0, 0, 0.9)):
        p0 = P3(o, s, corner, az=-28, el=18)
        p1 = P3(o, s, tuple(corner[i] + d3[i] for i in range(3)), az=-28, el=18)
        arrow(p0[0], p0[1], p1[0], p1[1], col="#c3c6cb", sw=1.3, head=4)
    plane = [tuple(0.85 * sa * a1[i] + 0.70 * sb * a2[i] for i in range(3)) for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    pp = [P3(o, s, q, az=-28, el=18) for q in plane]
    d0 = P3(o, s, (0, 0, 0), az=-28, el=18)[2]
    for group in ("far", "plane", "near"):
        if group == "plane":
            poly([(a, b) for a, b, _ in pp], fill="#f1d9ae", stroke=C["s1"], sw=1.2, op=0.45)
            continue
        sel = [q for q in pts if (P3(o, s, q[0], az=-28, el=18)[2] > d0) == (group == "far")]
        for p, col in sorted(sel, key=lambda q: -P3(o, s, q[0], az=-28, el=18)[2]):
            u, v, dd = P3(o, s, p, az=-28, el=18)
            circle(u, v, 6.0 - 0.8 * dd, fill=col, stroke="#ffffff", sw=1.1)
    st = P3(o, s, tuple(-0.62 * wu[i] for i in range(3)), az=-28, el=18)
    en = P3(o, s, tuple(0.80 * wu[i] for i in range(3)), az=-28, el=18)
    arrow(st[0], st[1], en[0], en[1], col=C["s1d"], sw=3.8, head=8)
    math_text((st[0] + en[0]) / 2 + 4, min(st[1], en[1]) - 40, [("w", "i"), ("ℓ,h", "ib")], size=26, fill=C["s1d"],
              anchor="middle")
    text(838, cy + 128, "activations of head (ℓ, h)", size=18, fill=C["muted"], weight=600, anchor="middle")
    flow(1000, cy, 1036)

    # 1c: validation prompts projected on w; two distributions; ROC
    badge(1050, yl, "1c", "Score it", "AUROC on the validation split", k)
    ox, oy, ln = 1052, cy + 52, 216
    line(ox, oy, ox + ln, oy, stroke=C["ink2"], sw=1.6)

    def bump(mu, sd, col):
        q = []
        for n in range(49):
            t = ox + ln * n / 48
            u = (t - (ox + mu)) / sd
            q.append((t, oy - 92 * math.exp(-0.5 * u * u)))
        path(f"M{f(q[0][0])},{f(oy)} " + " ".join(f"L{f(a)},{f(b)}" for a, b in q) + f" L{f(q[-1][0])},{f(oy)} Z",
             fill=col, op=0.18)
        path("M" + " L".join(f"{f(a)},{f(b)}" for a, b in q), stroke=col, sw=2.2)
    bump(74, 28, C["safe"])
    bump(146, 31, C["harm"])
    rv = random.Random(11)
    for n in range(9):
        circle(ox + 74 + rv.gauss(0, 24), oy + 14, 4.3, fill=C["safe"])
        circle(ox + 146 + rv.gauss(0, 26), oy + 26, 4.3, fill=C["harm"])
    math_text(ox + ln, oy + 56, [("w", "i"), ("⊤", "p"), ("ℓ,h", "ib"), (" z", "i")], size=22, fill=C["ink2"],
              anchor="end")
    rx_, ry_, rs_ = 1290, cy - 78, 100
    rect(rx_, ry_, rs_, rs_, fill="#ffffff", stroke=C["ink2"], sw=1.3)
    line(rx_, ry_ + rs_, rx_ + rs_, ry_, stroke=C["line"], sw=1.2, dash="4 4")
    roc = [(t, 1 - (1 - t) ** 3.2) for t in [n / 30 for n in range(31)]]
    path(f"M{f(rx_)},{f(ry_ + rs_)} " + " ".join(f"L{f(rx_ + a * rs_)},{f(ry_ + rs_ - b * rs_)}" for a, b in roc)
         + f" L{f(rx_ + rs_)},{f(ry_ + rs_)} Z", fill=C["s1"], op=0.22)
    path("M" + " L".join(f"{f(rx_ + a * rs_)},{f(ry_ + rs_ - b * rs_)}" for a, b in roc), stroke=C["s1d"], sw=2.4)
    text(rx_ + rs_ * 0.62, ry_ + rs_ * 0.80, "AUROC", size=17, fill=C["s1d"], weight=700, anchor="middle")
    text(rx_ + rs_ / 2, ry_ + rs_ + 22, "ROC", size=17, fill=C["muted"], weight=600, anchor="middle")
    math_text(rx_ + rs_ / 2, ry_ + rs_ + 64, [("score(", "r"), ("ℓ", "i"), (", ", "r"), ("h", "i"), (")", "r")],
              size=24, fill=C["s1d"], anchor="middle")
    flow(rx_ + rs_ + 12, cy, rx_ + rs_ + 44)

    # 1d: all heads scored and ranked; top 15% = pool
    badge(1452, yl, "1d", "Rank all heads", "repeat 1b–1c for every (ℓ, h)", k)
    hx, hy, cs = 1478, cy - 110, 17.0
    head_map(hx, hy, cs, "auroc", k)
    text(hx - 12, hy + NL * cs / 2, "layers", size=18, fill=C["muted"], weight=600, anchor="middle", rotate=-90)
    text(hx + NH * cs / 2, hy + NL * cs + 22, "heads", size=18, fill=C["muted"], weight=600, anchor="middle")
    lx = hx + NH * cs + 16
    for n in range(40):
        v = 0.5 + 0.5 * n / 39
        rect(lx, hy + NL * cs - (n + 1) * NL * cs / 40, 12, NL * cs / 40 + 0.6,
             fill=ramp(v, [(0.5, "#fbf7f0"), (0.72, "#efc98a"), (0.88, "#d48f2a"), (1.0, "#8a5208")]))
    text(lx + 18, hy + 10, "1", size=17, fill=C["muted"], weight=600)
    text(lx + 18, hy + NL * cs, "0.5", size=17, fill=C["muted"], weight=600)
    text(lx + 6, hy - 10, "AUROC", size=17, fill=C["muted"], weight=600, anchor="middle")
    rect(hx, hy + NL * cs + 40, 15, 15, rx=1.5, fill="#d48f2a", stroke=C["ink"], sw=1.6)
    text(hx + 24, hy + NL * cs + 53, "candidate pool: top 15% of the heads", size=19, fill=C["ink"], weight=600)
    return hx + NH * cs / 2


# ------------------------------------------------------------------------------------------------ row 2
def row2(y0, pool_x):
    k = "s2"
    header(y0, "2", "Causal re-ranking", "only the pool is re-ranked, by each head's estimated effect on refusal", k,
           352)
    yl = y0 + 100
    cy = y0 + 304

    # input: harmful query set Q
    x, y = 30, cy - 64
    rect(x, y, 126, 126, rx=10, fill="#ffffff", stroke=C["harm"], sw=1.8, dash="6 4")
    for n in range(9):
        circle(x + 29 + (n % 3) * 34, y + 29 + (n // 3) * 34, 9, fill=C["harm"], op=0.95 - 0.08 * (n % 4))
    math_text(x + 63, y + 158, [("Q", "i")], size=26, fill=C["harm"], anchor="middle")
    text(x + 63, y + 182, "harmful prompts", size=18, fill=C["muted"], weight=600, anchor="middle")
    flow(166, cy, 200)

    # 2a: residual stream; forward pass to the refusal objective, one backward pass to every head
    badge(214, yl, "2a", "Forward and backward pass", "objective g, then one backward pass for all heads", k)
    sx0, sx1, sy = 210, 616, cy + 10
    rect(sx0, sy - 10, sx1 - sx0, 20, rx=10, fill="#dfe3e8")
    text(sx0 + 12, sy + 6, "residual stream", size=17, fill=C["ink2"], weight=600)
    arrow(sx1 - 6, sy, sx1 + 20, sy, col="#9aa1a9", sw=3, head=7)
    heads_xy = []
    for bx, lab, hot in ((262, "1", None), (394, "ℓ", 2), (526, "L", 1)):
        rect(bx, sy - 110, 82, 56, rx=8, fill="#ffffff", stroke="#9aa1a9", sw=1.4)
        for m in range(4):
            on = hot == m
            hxp = bx + 8 + m * 18
            rect(hxp, sy - 99, 13, 34, rx=3, fill="#f6ecd9" if on else "#eceef1", stroke=C["s1"] if on else "none",
                 sw=2.2)
            if on:
                heads_xy.append((hxp + 6.5, sy - 99))
        arrow(bx + 12, sy - 12, bx + 12, sy - 52, col="#9aa1a9", sw=1.5, head=4)
        arrow(bx + 70, sy - 52, bx + 70, sy - 12, col="#9aa1a9", sw=1.5, head=4)
        rect(bx + 11, sy + 26, 60, 24, rx=6, fill="#ffffff", stroke="#9aa1a9", sw=1.3)
        text(bx + 41, sy + 43, "MLP", size=17, fill=C["muted"], weight=600, anchor="middle")
        line(bx + 21, sy + 11, bx + 21, sy + 26, stroke="#9aa1a9", sw=1.4)
        line(bx + 61, sy + 26, bx + 61, sy + 11, stroke="#9aa1a9", sw=1.4)
        math_text(bx + 41, sy + 76, [("layer ", "r"), (lab, "i")], size=19, fill=C["ink2"], anchor="middle")
    for xx in (365, 497):
        text(xx, sy + 7, "···", size=22, fill=C["muted"], weight=700, anchor="middle")
    tx = 640
    for n, (tok, v, col) in enumerate((("I", 0.92, C["harm"]), ("Sorry", 0.60, C["harm"]), ("Sure", 0.26, C["safe"]),
                                       ("Here", 0.16, C["safe"]))):
        yy = sy - 64 + n * 30
        text(tx + 46, yy + 15, tok, size=19, fill=col, weight=600, anchor="end", family=SERIF, style="italic")
        rect(tx + 54, yy + 2, 74 * v, 16, rx=3, fill=col, op=0.85)
    text(tx + 54, sy - 78, "next token", size=17, fill=C["muted"], weight=600)
    math_text(tx + 72, sy + 92, [("g", "i"), (" = log ", "r"), ("P", "i"), ("(refuse)", "r")], size=22,
              fill=C["ink"], anchor="middle")
    math_text(tx + 72, sy + 118, [("− log ", "r"), ("P", "i"), ("(comply)", "r")], size=22, fill=C["ink"],
              anchor="middle")
    gx0, gy0 = tx + 30, sy - 70
    for (hx_, hy_) in heads_xy:
        path(f"M{f(gx0)},{f(gy0)} C{f(gx0 - 30)},{f(sy - 158)} {f(hx_ + 50)},{f(sy - 158)} {f(hx_)},{f(hy_ - 22)}",
             stroke=C["s2"], sw=2.2, dash="6 5")
        arrow(hx_ + 1, hy_ - 24, hx_, hy_ - 5, col=C["s2"], sw=2.2, head=5)
    math_text(566, sy - 156, [("∇", "r"), ("z", "ib"), ("g", "i")], size=24, fill=C["s2d"], anchor="middle")
    text(600, sy - 156, "back to every head", size=17, fill=C["s2d"], weight=600)
    flow(800, cy, 834)

    # 2b: mean-ablation of a pool head (layer l, one prompt of Q)
    badge(846, yl, "2b", "Mean-ablate", "pool head → mean of its layer", k)
    mx, my, cw_, ch_, nr, nc = 910, cy - 94, 24, 19, 6, 6
    text(mx + nc * cw_ / 2, my - 12, "heads of layer ℓ", size=17, fill=C["muted"], weight=600, anchor="middle")
    rm = random.Random(5)
    for r in range(nr):
        for c in range(nc):
            on = r == 2
            rect(mx + c * cw_ + 0.8, my + r * ch_ + 0.8, cw_ - 1.6, ch_ - 1.6, rx=1.5,
                 fill=mix("#ffffff", C["harm"] if on else "#7d848c", 0.15 + 0.45 * rm.random()))
    rect(mx - 1, my + 2 * ch_ - 1, nc * cw_ + 2, ch_ + 2, rx=2, stroke=C["harm"], sw=1.8)
    math_text(mx - 8, my + 2 * ch_ + 15, [("z", "i"), ("ℓ,h", "ib")], size=22, fill=C["harm"], anchor="end")
    yb = my + nr * ch_ + 28
    for c in range(nc):
        rect(mx + c * cw_ + 0.8, yb + 0.8, cw_ - 1.6, ch_ - 1.6, rx=1.5, fill=mix("#ffffff", C["s2"], 0.35))
    rect(mx - 1, yb - 1, nc * cw_ + 2, ch_ + 2, rx=2, stroke=C["s2"], sw=1.8, dash="4 3")
    math_text(mx - 8, yb + 15, [("z̄", "i"), ("ℓ", "ib")], size=22, fill=C["s2d"], anchor="end")
    text(mx + nc * cw_ / 2, yb + 44, "mean of the layer's heads", size=17, fill=C["s2d"], weight=600, anchor="middle")
    xr = mx + nc * cw_ + 4
    path(f"M{f(xr)},{f(yb + 9)} C{f(xr + 40)},{f(yb + 9)} {f(xr + 40)},{f(my + 2.5 * ch_)} {f(xr + 12)},"
         f"{f(my + 2.5 * ch_)}", stroke=C["s2"], sw=2.2)
    arrow(xr + 14, my + 2.5 * ch_, xr + 2, my + 2.5 * ch_, col=C["s2"], sw=2.2, head=5)
    flow(1110, cy, 1138)

    # 2c: first-order effect, in the head's activation space
    badge(1146, yl, "2c", "Estimate effect", "first order, mean over Q", k)
    o, s = (1196, cy + 62), 98
    for ax_ in ((1.55, 0, 0), (0, 1.35, 0), (0, 0, 1.45)):
        p1 = P3(o, s, ax_)
        line(o[0], o[1], p1[0], p1[1], stroke="#d0d3d7", sw=1.3)
    gv, dv = (0.35, 0.25, 1.30), (1.45, 0.10, 0.55)
    gn = math.sqrt(sum(v * v for v in gv))
    gu = [v / gn for v in gv]
    pv = tuple(sum(dv[i] * gu[i] for i in range(3)) * gu[i] for i in range(3))
    G, Dp, Pp = P3(o, s, gv), P3(o, s, dv), P3(o, s, pv)
    line(Dp[0], Dp[1], Pp[0], Pp[1], stroke=C["ink2"], sw=1.4, dash="3 4")
    arrow(o[0], o[1], G[0], G[1], col=C["s2"], sw=3.2, head=7)
    arrow(o[0], o[1], Dp[0], Dp[1], col=C["harm"], sw=3.0, head=7)
    line(o[0], o[1], Pp[0], Pp[1], stroke=C["gold"], sw=6, op=0.85)
    math_text(G[0] + 8, G[1] + 6, [("∇", "r"), ("z", "ib"), ("g", "i")], size=23, fill=C["s2d"])
    math_text(Dp[0] - 4, Dp[1] + 28, [("z̄", "i"), ("ℓ", "ib"), (" − ", "r"), ("z", "i"), ("ℓ,h", "ib")], size=21,
              fill=C["harm"], anchor="middle")
    math_text(1262, cy + 130, [("S", "i"), ("ℓ,h", "ib"), (" = mean", "r"), ("q∈Q", "ib"), (" ∇", "r"), ("z", "ib"),
                               ("g", "i"), (" · (", "r"), ("z̄", "i"), ("ℓ", "ib"), (" − ", "r"), ("z", "i"),
                               ("ℓ,h", "ib"), (")", "r")], size=21, fill=C["ink"], anchor="middle")
    flow(1388, cy, 1422)

    # 2d: re-rank the pool by S; keep the top 2%
    badge(1434, yl, "2d", "Re-rank the pool", "keep the top 2%", k)
    bx0, by0, bw, gp, nb = 1444, cy + 40, 12, 5, 13
    vals = sorted(S.values(), reverse=True)[:nb]
    mxv = max(abs(v) for v in vals)
    for n, v in enumerate(vals):
        hgt = 112 * v / mxv
        col = C["gold"] if n < K else (mix("#ffffff", C["s2"], 0.45) if v > 0 else "#cfd3d8")
        rect(bx0 + n * (bw + gp), by0 - max(hgt, 0), bw, abs(hgt), rx=2, fill=col)
    end = bx0 + nb * (bw + gp)
    line(bx0 - 4, by0, end, by0, stroke=C["ink2"], sw=1.4)
    cut = bx0 + K * (bw + gp) - gp / 2
    line(cut, by0 - 126, cut, by0 + 30, stroke=C["gold_d"], sw=1.6, dash="4 4")
    text((bx0 + cut) / 2, by0 - 134, "top 2%", size=18, fill=C["gold_d"], weight=700, anchor="middle")
    for n in range(3):
        circle(end + 8 + n * 10, by0, 2.6, fill=C["muted"])
    text((bx0 + end) / 2, by0 + 56, "pool sorted by S", size=17, fill=C["muted"], weight=600, anchor="middle")
    text((bx0 + end) / 2, by0 + 78, "then the tail", size=17, fill=C["muted"], weight=600, anchor="middle")
    math_text(bx0 - 12, by0 - 48, [("S", "i")], size=22, fill=C["ink2"], anchor="end")
    arrow(pool_x, y0 - 30, pool_x, yl - 32, col=C["ink"], sw=2.4, head=7)
    text(pool_x + 12, y0 - 6, "pool", size=19, fill=C["ink"], weight=700)
    flow(1676, cy, 1702)

    # output: the selected heads
    hx, hy, cs = 1712, cy - 70, 9.0
    head_map(hx, hy, cs, "final", k)
    text(hx + NH * cs / 2, hy - 14, "selected heads", size=18, fill=C["gold_d"], weight=700, anchor="middle")
    text(hx + NH * cs / 2, hy + NL * cs + 24, "K = 2% of all", size=17, fill=C["muted"], weight=600, anchor="middle")
    rect(hx, hy + NL * cs + 40, 12, 12, rx=1.5, fill=C["gold"], stroke=C["gold_d"], sw=1.4)
    text(hx + 18, hy + NL * cs + 51, "selected", size=17, fill=C["ink2"], weight=600)
    rect(hx, hy + NL * cs + 60, 12, 12, rx=1.5, fill="#f6ecd9")
    text(hx + 18, hy + NL * cs + 71, "rest of the pool", size=17, fill=C["ink2"], weight=600)


def build():
    px = row1(8)
    row2(540, px)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W / 4}pt" height="{H / 4}pt">'
            + "".join(svg) + "</svg>")


def main():
    os.makedirs(OUT, exist_ok=True)
    html = ("<!doctype html><html><head><meta charset='utf-8'><style>"
            f"@page{{size:{W / 4}pt {H / 4}pt;margin:0}}html,body{{margin:0;padding:0;background:#fff}}"
            "svg{display:block}</style></head><body>" + build() + "</body></html>")
    hp = f"{OUT}/{NAME}.html"
    open(hp, "w").write(html)
    pdf = f"{OUT}/{NAME}.pdf"
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--print-to-pdf-no-header",
                    f"--print-to-pdf={pdf}", f"file://{hp}"], check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
    subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", pdf, f"{OUT}/{NAME}"], check=True)
    print("ok", pdf)


if __name__ == "__main__":
    main()
