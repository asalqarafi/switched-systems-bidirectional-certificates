"""Figure 3: the certified, non-convex interpolant V_y of the matrix B on Phi_1 (n = 3).

B = [[-1,0,-1],[-1,0,2],[2,0,2]] (Proposition prop:nonmono, item 2); y_r = 25|r_1+r_3| if
r_1+r_3 != 0, y_r = 5 if r_1+r_3 = 0 and r_1 != 0, y_{+-e_2} = 2 (the certificate printed in
the proof, M y <= (6/5) y, checked exactly here before plotting).
(a) the ratio V_y / G_y on the six facets of the cube, where V_y is the interpolant of y on
    Phi_1 and G_y the gauge of Lemma lem:gauge (convex envelope; maximum of the 18 facet forms
    of P = conv{r/y_r}); the ratio is 1 exactly where V_y is linear like G_y.
(b) for each of the 26 rays, the row ratio (M y)_k / y_k = V_y(B r_k)/y_k of the template
    and the smaller G_y(B r_k)/y_k, against the certified rate 6/5 and jsr(B) = 1.
"""
from fractions import Fraction as Fr
import numpy as np
import matplotlib.colors as mcolors
from figstyle import plt, save, grid, TEXTWIDTH, BLUE, ORANGE, INK, GRAY, LIGHT
from exp11_fans import freud
from exp11_adapted import face_fan_gauge, verify

B = [[-1, 0, -1], [-1, 0, 2], [2, 0, 2]]
F1 = freud(1)
y = []
for r in F1.rays:
    s = r[0] + r[2]
    y.append(Fr(25 * abs(s)) if s != 0 else (Fr(5) if r[0] != 0 else Fr(2)))
ok, worst = verify(F1, y, Fr(6, 5), B)
assert ok and worst == Fr(6, 5), (ok, worst)
G_exact, planes = face_fan_gauge(F1, y)
assert len(planes) == 18
Pl = np.array([[float(v) for v in k] for k in planes])
yf = np.array([float(v) for v in y])


def G(x):
    return float((Pl @ np.asarray(x, float)).max())


def V(x):
    return sum(c * yf[s] for s, c in F1.coords(x).items())


# exact values at the rays and at their images
rowV = [sum(c * y[s] for s, c in F1.coords(Bx, exact=True).items()) / y[k]
        for k, Bx in enumerate([[sum(B[a][b] * r[b] for b in range(3)) for a in range(3)] for r in F1.rays])]
rowG = [G_exact([sum(B[a][b] * r[b] for b in range(3)) for a in range(3)]) / y[k] for k, r in enumerate(F1.rays)]
assert max(rowV) == Fr(6, 5) and all(g <= v for g, v in zip(rowG, rowV))
assert all(g == v for g, v in zip(rowG, rowV)) and set(rowV) == {Fr(0), Fr(6, 5)}
assert all(G_exact(r) == y[k] for k, r in enumerate(F1.rays))

fig = plt.figure(figsize=(TEXTWIDTH, 3.75))
gs = fig.add_gridspec(2, 7, height_ratios=[1.0, 2.0], width_ratios=[1, 1, 1, 1, 1, 1, 0.09],
                      hspace=0.42, wspace=0.18)
cmap = mcolors.LinearSegmentedColormap.from_list("seqblue", ["#f2f7fe", "#9dc8f7", "#257de0", "#0e3d7e"])
n = 161
t = np.linspace(-1, 1, n)
U, W = np.meshgrid(t, t)
facets = [(j, sg) for j in range(3) for sg in (1, -1)]
ratios = []
for (j, sg) in facets:
    Z = np.empty_like(U)
    fr = [k for k in range(3) if k != j]
    for a in range(n):
        for b in range(n):
            x = [0.0, 0.0, 0.0]
            x[j] = sg; x[fr[0]] = U[a, b]; x[fr[1]] = W[a, b]
            Z[a, b] = V(x) / G(x)
    ratios.append(Z)
vmax = max(Z.max() for Z in ratios)
for f, ((j, sg), Z) in enumerate(zip(facets, ratios)):
    ax = fig.add_subplot(gs[0, f])
    im = ax.imshow(Z, origin="lower", extent=(-1, 1, -1, 1), cmap=cmap, norm=mcolors.LogNorm(vmin=1.0, vmax=vmax), interpolation="nearest")
    fr = [k for k in range(3) if k != j]
    pts = [(r[fr[0]], r[fr[1]]) for r in F1.rays if r[j] == sg]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], "o", ms=2.6, color=INK, mec="white", mew=0.4, clip_on=False, zorder=4)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(LIGHT)
    ax.set_title(rf"$x_{j + 1}={'+' if sg > 0 else '-'}1$", fontsize=8, pad=2)
    ax.set_xlabel(rf"$x_{fr[0] + 1}\rightarrow$", fontsize=8, labelpad=1)
    if f == 0:
        ax.set_ylabel(rf"$x_{fr[1] + 1}\rightarrow$", fontsize=8, labelpad=1)
        ax.text(-0.25, 1.32, r"(a) $V_y/G_y$ on the facets of the cube", transform=ax.transAxes, fontsize=9, ha="left")
cax = fig.add_subplot(gs[0, 6])
cb = fig.colorbar(im, cax=cax)
cb.set_ticks([1, 1.5, 2, 3, 5, 7]); cb.set_ticklabels(["1", "1.5", "2", "3", "5", "7"]); cb.minorticks_off()
cb.ax.tick_params(labelsize=8, length=2)
cb.outline.set_visible(False)

# (b), (c): the plane spanned by u = (1,0,-1) and e_2, which cuts the region where V_y > G_y
u = np.array([1.0, 0.0, -1.0]) / np.sqrt(2.0); e2 = np.array([0.0, 1.0, 0.0])
th = np.linspace(0, 2 * np.pi, 4001)
dirs = [np.cos(a) * u + np.sin(a) * e2 for a in th]
Vd = np.array([V(d) for d in dirs]); Gd = np.array([G(d) for d in dirs])
ax = fig.add_subplot(gs[1, 0:3])
ax.plot(np.cos(th) / Gd, np.sin(th) / Gd, "-", color=BLUE, lw=1.3, label=r"$G_y=1$")
ax.plot(np.cos(th) / Vd, np.sin(th) / Vd, "--", color=ORANGE, lw=1.3, label=r"$V_y=1$")
inplane = [k for k, r in enumerate(F1.rays) if r[0] + r[2] == 0]
for k in inplane:
    r = np.array(F1.rays[k], float)
    p = r / yf[k]
    ax.plot(p @ u, p @ e2, "o", ms=4.0, color=INK, mec="white", mew=0.5, zorder=4)
ax.plot([], [], "o", ms=4.0, color=INK, mec="white", mew=0.5, label=r"$r/y_r$")
ax.set_aspect("equal")
ax.set_xlabel("coordinate along (1,0,\u22121)/\u221a2")
ax.set_ylabel(r"coordinate along $e_2$")
ax.set_title(r"(b) unit sets in the plane $x_1+x_3=0$", loc="left")
ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), handlelength=1.8, borderaxespad=0.0)
grid(ax, "both")
ax2 = fig.add_subplot(gs[1, 4:6])
ax2.plot(np.degrees(th), Vd / Gd, "-", color=INK, lw=1.1)
ax2.set_xlim(0, 360); ax2.set_xticks([0, 90, 180, 270, 360])
ax2.set_xlabel(r"angle $\theta$ in the plane (degrees)")
ax2.set_ylabel(r"$V_y/G_y$")
ax2.set_title(r"(c) ratio along the slice", loc="left")
grid(ax2)
print("max V/G on the cube:", vmax, " max row V:", max(rowV), " max row G:", max(rowG))
save(fig, "fig_03_nonconvex_certificate_B")
