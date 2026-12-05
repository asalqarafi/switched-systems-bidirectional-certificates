"""Figure 5: two fans with the same 98 rays (those of Phi_2, n = 3) and different values for B.

Top row: Phi_2 (Freudenthal), lambda*(Phi_2; B) >= sqrt 2 (Proposition prop:nonmono).
Bottom row: Psi_2, the adapted fan of the Phi_1 certificate y of B (faces of P = conv{r/y_r},
18 facets) refined by stellar insertion of the rays of Phi_2 (Section sec:adapted);
z = G_y on its rays satisfies M z <= (6/5) z, re-verified here in exact arithmetic.
Each cone is drawn through its radial projection onto the boundary of the cube, facet by
facet; edges present in only one of the two fans are highlighted.
Data: construction of code/exp11_adapted.py (adapted_fan, stellar), results in
results/monotonicity/exp11/adapted_B.json.
"""
from fractions import Fraction as Fr
import numpy as np
from figstyle import plt, save, TEXTWIDTH, BLUE, ORANGE, INK, GRAY, LIGHT
from exp11_fans import freud, stellar, prim
from exp11_adapted import adapted_fan, face_fan_gauge, verify

B = [[-1, 0, -1], [-1, 0, 2], [2, 0, 2]]
F1 = freud(1)
y = []
for r in F1.rays:
    s = r[0] + r[2]
    y.append(Fr(25 * abs(s)) if s != 0 else (Fr(5) if r[0] != 0 else Fr(2)))
G, planes = face_fan_gauge(F1, y)
Psi, _, _ = adapted_fan(F1, y)
F2 = freud(2)
P2 = Psi
for r in F2.rays:
    P2 = stellar(P2, r)
assert P2.check_complete()[0]
assert {prim(r) for r in P2.rays} == {prim(r) for r in F2.rays} and len(P2.rays) == 98 and len(P2.cones) == 192
ok, worst = verify(P2, [G(r) for r in P2.rays], Fr(6, 5), B)
assert ok, worst
print("Psi_2: 98 rays, 192 cones, exact rate on G_y values:", worst)


def edges(F):
    E = set()
    for c in F.cones:
        for a, b in ((0, 1), (1, 2), (2, 0)):
            E.add(frozenset((prim(F.rays[c[a]]), prim(F.rays[c[b]]))))
    return E


E_phi, E_psi = edges(F2), edges(P2)
only_phi, only_psi, both = E_phi - E_psi, E_psi - E_phi, E_phi & E_psi
print("edges: Phi_2", len(E_phi), "Psi_2", len(E_psi), "shared", len(both))
facets = [(j, sg) for j in range(3) for sg in (1, -1)]
ts = np.linspace(0.0, 1.0, 600)


def draw_edge(ax, e, j, sg, **kw):
    u, v = (np.array(p, float) for p in e)
    u = u / np.abs(u).max(); v = v / np.abs(v).max()
    P = (1 - ts)[:, None] * u + ts[:, None] * v
    P = P / np.abs(P).max(axis=1)[:, None]
    on = (np.abs(P[:, j]) >= 1 - 1e-12) & (np.sign(P[:, j]) == sg)
    fr = [k for k in range(3) if k != j]
    if on.sum() >= 2:
        Q = P[on][:, fr]
        ax.plot([Q[0, 0], Q[-1, 0]], [Q[0, 1], Q[-1, 1]], **kw)


fig, axes = plt.subplots(2, 6, figsize=(TEXTWIDTH, 2.35), constrained_layout=True)
for row, (E_same, E_diff, col, name) in enumerate(((both, only_phi, BLUE, r"$\Phi_2$"), (both, only_psi, ORANGE, r"$\Psi_2$"))):
    for f, (j, sg) in enumerate(facets):
        ax = axes[row, f]
        for e in E_same:
            draw_edge(ax, e, j, sg, color=GRAY, lw=0.45, zorder=2)
        for e in E_diff:
            draw_edge(ax, e, j, sg, color=col, lw=1.15, zorder=3, ls="-" if row == 1 else (0, (3, 1.2)))
        fr = [k for k in range(3) if k != j]
        pts = np.array([[r[fr[0]] / 2, r[fr[1]] / 2] for r in F2.rays if r[j] == 2 * sg])
        ax.plot(pts[:, 0], pts[:, 1], "o", ms=2.0, color=INK, zorder=4)
        ax.set_aspect("equal"); ax.set_xlim(-1.06, 1.06); ax.set_ylim(-1.06, 1.06)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if row == 0:
            ax.set_title(rf"$x_{j + 1}={'+' if sg > 0 else '-'}1$", fontsize=8, pad=2)
        if f == 0:
            ax.set_ylabel(name, rotation=0, ha="right", va="center", labelpad=4)
h = [plt.Line2D([], [], color=GRAY, lw=0.6), plt.Line2D([], [], color=BLUE, lw=1.15, ls=(0, (3, 1.2))),
     plt.Line2D([], [], color=ORANGE, lw=1.15), plt.Line2D([], [], color=INK, marker="o", ms=2.5, ls="none")]
fig.legend(h, ["edge in both fans", r"edge only in $\Phi_2$", r"edge only in $\Psi_2$", "ray (98 in both)"],
           loc="outside lower center", ncol=4, handlelength=2.0, columnspacing=1.2)
print("only in Phi_2:", len(only_phi), " only in Psi_2:", len(only_psi))
save(fig, "fig_05_adapted_fan_B")
