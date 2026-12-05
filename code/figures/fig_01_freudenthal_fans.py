"""Figure 1: the Freudenthal fans Phi_K (Definition def:PhiK).

Top: n = 2, K = 1, 2, 3; rays = grid points of mesh 1/K on the boundary of the square, cones
between consecutive rays. Bottom: n = 3, the triangulation of the facet x_3 = +1 for
K = 1, 2, 4, with the edges of the coarser level drawn thicker (Phi_K' refines Phi_K, K | K').
Data: generated from the definition by code/fanlp.py (n = 2) and code/exp11_fans.freud (n = 3).
"""
import numpy as np
from figstyle import plt, save, panel, TEXTWIDTH, BLUE, ORANGE, INK, GRAY, LIGHT
from fanlp import fan_rays
from exp11_fans import freud


def facet_edges(K, j=2, sg=1):
    F = freud(K)
    E = set()
    for c in F.cones:
        pts = [F.rays[i] for i in c]
        if all(p[j] == sg * K for p in pts):
            q = [tuple(v / K for k, v in enumerate(p) if k != j) for p in pts]
            for a, b in ((0, 1), (1, 2), (2, 0)):
                E.add(tuple(sorted((q[a], q[b]))))
    return E, F


fig, axes = plt.subplots(2, 3, figsize=(TEXTWIDTH, 3.75))
letters = "abcdef"
for col, K in enumerate((1, 2, 3)):
    ax = axes[0, col]
    R = np.array(fan_rays(2, K), float) / K
    ang = np.arctan2(R[:, 1], R[:, 0])
    R = R[np.argsort(ang)]
    sq = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1], [1, 1]])
    ax.plot(sq[:, 0], sq[:, 1], color=LIGHT, lw=0.8, zorder=1)
    for r in R:
        ax.plot([0, r[0]], [0, r[1]], color=GRAY, lw=0.6, zorder=2)
    ax.plot(R[:, 0], R[:, 1], "o", ms=3.6, color=BLUE, mec="white", mew=0.5, zorder=3)
    ax.plot(0, 0, "o", ms=2.5, color=INK, zorder=3)
    ax.set_aspect("equal")
    ax.set_xlim(-1.18, 1.18); ax.set_ylim(-1.18, 1.18)
    ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
    ax.set_title(rf"({letters[col]}) $n=2$, $\Phi_{K}$: {len(R)} rays")

prev = None
for col, K in enumerate((1, 2, 4)):
    ax = axes[1, col]
    E, F = facet_edges(K)
    for (a, b) in E:
        ax.plot([a[0], b[0]], [a[1], b[1]], color=GRAY, lw=0.45, zorder=2)
    if prev is not None:
        for (a, b) in prev:
            ax.plot([a[0], b[0]], [a[1], b[1]], color=ORANGE, lw=1.1, zorder=3)
    pts = np.array(sorted({p for e in E for p in e}), float)
    ax.plot(pts[:, 0], pts[:, 1], "o", ms=3.0, color=BLUE, mec="white", mew=0.4, zorder=4)
    ntri = sum(1 for c in F.cones if all(F.rays[i][2] == K for i in c))
    ax.set_aspect("equal")
    ax.set_xlim(-1.12, 1.12); ax.set_ylim(-1.12, 1.12)
    ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
    ax.set_xlabel(r"$x_1$", labelpad=1)
    ax.set_ylabel(r"$x_2$", labelpad=0)
    ax.set_title(rf"({letters[3 + col]}) $n=3$, $\Phi_{K}$ on $x_3=1$")
    print("facet triangles", K, ntri)
    prev = E if K in (1, 2) else prev

fig.tight_layout(h_pad=0.6, w_pad=0.8)
save(fig, "fig_01_freudenthal_fans")
