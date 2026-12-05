"""Figure 7: checkerboard and period-two cell rules (Proposition prop:periodic), n = 3.

(a) the checkerboard cell rule C_1 on the facet x_3 = +1; (b) C_2 on the same facet, with the edges
of C_1 and the diagonals of Phi_1 that it contains drawn thick (geometry from
code/exp12_checker.checker; containment checked here); (c) the 729 nested level-independent cell
rules of period two: certified relative increase b/a - 1 between the exact upper bound a on level 1
and the exact lower bound b on level 2 (results/monotonicity/exp12/period2_certs.json), stacked by
the matrix used (A_5 or A_5'). The checkerboard bounds 201/100 < 101/50 for A_5 are read from
results/monotonicity/exp12/exp12_certs.json.
"""

import json, os, glob, collections
from fractions import Fraction as Fr
import numpy as np
from figstyle import plt, save, grid, RES, TEXTWIDTH, BLUE, ORANGE, AQUA, INK, GRAY, LIGHT, FAINT

from exp12_checker import checker
from exp11_fans import freud

P = json.load(open(os.path.join(RES, "monotonicity", "exp12", "period2_certs.json")))
assert len(P) == 729 and len({p["rule"] for p in P}) == 729
A5 = [[-2, -2, -1], [1, 0, 2], [-2, -2, 1]]
gap5 = [float(Fr(p["b"]) / Fr(p["a"]) - 1) for p in P if p["A"] == A5]
gap5p = [float(Fr(p["b"]) / Fr(p["a"]) - 1) for p in P if p["A"] != A5]
assert len(gap5) == 648 and len(gap5p) == 81 and all(Fr(p["b"]) > Fr(p["a"]) for p in P)
C = json.load(open(os.path.join(RES, "monotonicity", "exp12", "exp12_certs.json")))["checker"][0]
assert C["A"] == A5 and C["a"] == "201/100" and C["b"] == "101/50"

fig = plt.figure(figsize=(TEXTWIDTH, 2.55), constrained_layout=True)
gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 0.8, 1.35])
def facet_edges(F, K):
    E = set()
    for c in F.cones:
        pts = [F.rays[i] for i in c]
        if all(p[2] == K for p in pts):
            q = [(p[0] / K, p[1] / K) for p in pts]
            for a, b in ((0, 1), (1, 2), (2, 0)):
                E.add(tuple(sorted((q[a], q[b]))))
    return E


E1, E2, EPhi1 = facet_edges(checker(1), 1), facet_edges(checker(2), 2), facet_edges(freud(1), 1)


def on_fine(e, Efine):
    """segment e is a union of segments of Efine (both endpoints and midpoint lie on Efine edges)"""
    (x0, y0), (x1, y1) = e
    for t in (0.25, 0.75):
        px, py = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
        hit = False
        for (a, b), (c, d) in Efine:
            cr = (c - a) * (py - b) - (d - b) * (px - a)
            if abs(cr) < 1e-12 and min(a, c) - 1e-12 <= px <= max(a, c) + 1e-12 and min(b, d) - 1e-12 <= py <= max(b, d) + 1e-12:
                hit = True; break
        if not hit:
            return False
    return True


assert all(on_fine(e, E2) for e in E1) and all(on_fine(e, E2) for e in EPhi1)
assert min(gap5 + gap5p) > 0.0025 and max(gap5 + gap5p) < 0.008
for k, (E, title, extra) in enumerate(((E1, r"(a) $C_1$ on $x_3=1$", None), (E2, r"(b) $C_2$ on $x_3=1$", (E1, EPhi1)))):
    bx = fig.add_subplot(gs[0, k])
    for (a, b) in E:
        bx.plot([a[0], b[0]], [a[1], b[1]], color=GRAY, lw=0.5, zorder=2)
    if extra:
        for (a, b) in extra[0]:
            bx.plot([a[0], b[0]], [a[1], b[1]], color=BLUE, lw=1.4, zorder=3)
        for (a, b) in extra[1] - extra[0]:
            bx.plot([a[0], b[0]], [a[1], b[1]], color=ORANGE, lw=1.4, ls=(0, (3, 1.5)), zorder=3)
    pts = np.array(sorted({p for e in E for p in e}))
    bx.plot(pts[:, 0], pts[:, 1], "o", ms=2.6, color=INK, zorder=4)
    bx.set_aspect("equal"); bx.set_xlim(-1.08, 1.08); bx.set_ylim(-1.08, 1.08)
    bx.set_xticks([-1, 0, 1]); bx.set_yticks([-1, 0, 1])
    bx.set_title(title, loc="left")
cx = fig.add_subplot(gs[0, 2])
g5 = [100 * g for g in gap5]; g5p = [100 * g for g in gap5p]
bins = np.arange(0.25, 0.80, 0.025)
_, _, pp = cx.hist([g5, g5p], bins=bins, stacked=True, color=[BLUE, ORANGE], edgecolor="white", lw=0.5,
        hatch=None, label=[r"$A_5$ (648 rules)", r"$A_5'$ (81 rules)"], zorder=2)
for patch in pp[1]:
    patch.set_hatch("////")
cx.set_xlabel(r"certified increase $b/a-1$ (%) from level 1 to 2")
cx.set_ylabel("rules")
grid(cx)
cx.set_ylim(0, 240)
cx.legend(loc="upper right")
h = [plt.Line2D([], [], color=GRAY, lw=0.6), plt.Line2D([], [], color=BLUE, lw=1.4),
     plt.Line2D([], [], color=ORANGE, lw=1.4, ls=(0, (3, 1.5)))]
fig.legend(h, [r"edge of $C_K$", r"edge of $C_1$ (in $C_2$)", r"diagonal of $\Phi_1$ (in $C_2$)"],
           loc="outside lower left", ncol=3, handlelength=2.0, columnspacing=1.2)
cx.set_title("(c) all 729 period-two rules", loc="left")
print("period-two gaps: min", min(gap5 + gap5p), "max", max(gap5 + gap5p))
save(fig, "fig_07_checkerboard_period_two")
