"""Figure 6: the arrangement H(R_1) (Lemma lem:arrangement, Theorem thm:universal, Corollary cor:thirty).

H(R_1) = the 25 planes span{a, b} of pairs of non-parallel rays of R_1 (the 26 rays of Phi_1),
traced on the facet x_3 = +1 of the cube. Vertices of the arrangement on that facet are
marked by the infinity norm of their primitive integer direction (1, 2, 3 or 5; the lcm is
30, whence K_2 = 30). Circled: directions where the relative interiors of two 2-dimensional
cones spanned by rays of R_1 cross (results/monotonicity/exp12/crossings.json, 168 in total).
Global counts (25 planes, 336 cells, 194 vertices) are recomputed here and checked against
results/monotonicity/exp11/universal/universal_K1.json and the text.
"""
import json, os, itertools
from math import gcd
import numpy as np
from figstyle import plt, save, RES, TEXTWIDTH, BLUE, ORANGE, AQUA, INK, GRAY, LIGHT
from exp11_fans import freud, prim
from exp11_universal import planes_of


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


R1 = freud(1).rays
H = planes_of(R1)
assert len(H) == 25
# vertices of the arrangement: directions of the intersection lines of two planes
V = set()
for h, g in itertools.combinations(H, 2):
    d = cross(h, g)
    if any(d):
        p = prim(d)
        V.add(p); V.add(tuple(-x for x in p))
assert len(V) == 194, len(V)
norms_all = {v: max(abs(x) for x in v) for v in V}
assert set(norms_all.values()) == {1, 2, 3, 5}

# facet x_3 = +1
fv = [v for v in V if v[2] > 0 and v[2] == max(abs(x) for x in v)]
pt = {v: (v[0] / v[2], v[1] / v[2]) for v in fv}
# cells on the facet by Euler's formula for the planar graph of the traces inside the square
E = 0
for h in H:
    on = [v for v in fv if h[0] * v[0] + h[1] * v[1] + h[2] * v[2] == 0]
    if len(on) >= 2:
        E += len(on) - 1
cells = E - len(fv) + 1
print("facet x3=1: vertices", len(fv), "edges", E, "cells", cells)
assert cells * 6 == 336

U = json.load(open(os.path.join(RES, "monotonicity", "exp11", "universal", "universal_K1.json")))
assert U["planes_H(R1)"] == 25 and U["cells"] == 336
cr = json.load(open(os.path.join(RES, "monotonicity", "exp12", "crossings.json")))["1"]
crd = [tuple(int(x) for x in k.strip("()").split(",")) for k in cr]
assert len(crd) == 168
fcr = [d for d in crd if d[2] > 0 and d[2] == max(abs(x) for x in d)]

fig, ax = plt.subplots(figsize=(TEXTWIDTH * 0.62, TEXTWIDTH * 0.5), constrained_layout=True)
t = np.linspace(-1, 1, 2)
for h in H:
    a, b, c = h
    if b != 0:
        xs = np.linspace(-1, 1, 400); ys = -(a * xs + c) / b
        m = np.abs(ys) <= 1 + 1e-12
        if m.any():
            ax.plot(xs[m], ys[m], color=GRAY, lw=0.5, zorder=1)
    elif a != 0:
        x0 = -c / a
        if abs(x0) <= 1:
            ax.plot([x0, x0], [-1, 1], color=GRAY, lw=0.5, zorder=1)
sty = {1: ("o", BLUE, 4.6), 2: ("s", ORANGE, 4.0), 3: ("^", AQUA, 4.6), 5: ("D", INK, 3.6)}
for nrm in (1, 2, 3, 5):
    P = np.array([pt[v] for v in fv if norms_all[v] == nrm])
    mk, col, ms = sty[nrm]
    ax.plot(P[:, 0], P[:, 1], mk, color=col, ms=ms, mec="white", mew=0.5, zorder=3,
            label=rf"$\|d\|_\infty={nrm}$ ({len(P)})")
# on this facet the crossing directions are exactly the vertices outside R_1
assert {prim(d) for d in fcr} == {v for v in fv if norms_all[v] > 1}
ax.annotate(r"$(1,1,2)$", xy=(0.5, 0.5), xytext=(1.12, 0.78), fontsize=8, annotation_clip=False,
            arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK, shrinkA=1, shrinkB=5))
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_aspect("equal")
ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05)
ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
ax.set_xlabel(r"$x_1/x_3$"); ax.set_ylabel(r"$x_2/x_3$")
ax.legend(loc="upper left", bbox_to_anchor=(1.03, 0.62), borderaxespad=0, handletextpad=0.4,
          title=f"vertices on $x_3=1$\n(primitive direction $d$)", title_fontsize=8, alignment="left")
print("facet vertex norms:", {n: sum(1 for v in fv if norms_all[v] == n) for n in (1, 2, 3, 5)}, "crossings on facet:", len(fcr))
save(fig, "fig_06_arrangement_R1")
