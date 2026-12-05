"""Figure 9: a stable system with a certificate of template infeasibility (Section sec:examples).

A_1 = (2/3)[[1,-1],[0,1]], A_2 = (2/3)[[1,1],[-1,-1]].
(a) The dual certificate on Phi_1 at lambda = 1: masses mu_1(-1,1) = 2000/3003 and
    mu_2(-1,0) = 1003/3003, the images A_1(-1,1) and A_2(-1,0), and the redistribution of the
    barycentric lift onto the rays; re-verified here in exact arithmetic (certs.verify_dual).
(b) lambda*(Phi_K) of the scaled family for K = 1, 2, 4, 8, 16, 32 (floating-point bisection on
    the template LP, fanlp.lam_star; equal to 2/3 of the values printed in the text for the
    unscaled pair), against 1 and against (2/3) * 1.3195079108, the lower bound on the joint
    spectral radius from products of length <= 14 (unscaled value from the text, recomputed
    here with products of length <= 12 as a check).
"""
from fractions import Fraction as Fr
import numpy as np
from figstyle import plt, save, grid, TEXTWIDTH, BLUE, ORANGE, AQUA, INK, GRAY, LIGHT
from fanlp import Fan, lam_star, jsr_lower
from certs import verify_dual

T = Fr(2, 3)
A1 = [[T, -T], [0, T]]
A2 = [[T, T], [-T, -T]]
F = Fan(2, 1)
Mex = [F.lift(A1, exact=True), F.lift(A2, exact=True)]
mu1 = [Fr(0)] * len(F.rays); mu2 = [Fr(0)] * len(F.rays)
mu1[F.index[(-1, 1)]] = Fr(2000, 3003)
mu2[F.index[(-1, 0)]] = Fr(1003, 3003)
ok = verify_dual(Mex, [mu1, mu2], Fr(1))
assert ok[0], ok
print("dual certificate on Phi_1 at rate 1:", ok)

U = [[1, -1], [0, 1]]; W = [[1, 1], [-1, -1]]
paper = {1: 1.6180339887, 2: 1.4655712319, 4: 1.3379443348, 8: 1.3275115976, 32: 1.3205589855}
Ks = [1, 2, 4, 8, 16, 32]
val = {}
for K in Ks:
    FK = Fan(2, K)
    val[K] = lam_star([FK.lift(U), FK.lift(W)], tol=1e-11)
    if K in paper:
        assert abs(val[K] - paper[K]) < 2e-9, (K, val[K], paper[K])
lb12 = jsr_lower([np.array(U, float), np.array(W, float)], 12)
assert lb12 <= 1.3195079108 + 1e-9
print("unscaled lambda*:", val, "jsr lower (<=12):", lb12)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.75), gridspec_kw={"width_ratios": [1, 1.2]},
                             constrained_layout=True)
R = np.array(F.rays, float)
sq = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1], [1, 1]])
ax.plot(sq[:, 0], sq[:, 1], color=LIGHT, lw=0.8, zorder=1)
for r in R:
    ax.plot([0, r[0]], [0, r[1]], color=LIGHT, lw=0.6, zorder=1)
ax.plot(R[:, 0], R[:, 1], "o", ms=3.5, color=GRAY, zorder=2)
p1, p2 = np.array([-1.0, 1.0]), np.array([-1.0, 0.0])
im1 = np.array([float(sum(A1[a][b] * p1[b] for b in range(2))) for a in range(2)])   # (-4/3, 2/3)
im2 = np.array([float(sum(A2[a][b] * p2[b] for b in range(2))) for a in range(2)])   # (-2/3, 2/3)
ax.plot(*p1, "o", ms=10, color=BLUE, mec=INK, mew=0.6, zorder=4)
ax.plot(*p2, "s", ms=8, color=AQUA, mec=INK, mew=0.6, zorder=4)
ax.plot(*im1, "o", ms=4.5, mfc="white", mec=BLUE, mew=1.0, zorder=5)
ax.plot(*im2, "s", ms=4.0, mfc="white", mec=AQUA, mew=1.0, zorder=5)
kw = dict(arrowstyle="-|>", lw=1.1, shrinkA=5, shrinkB=3)
ax.annotate("", xy=im1, xytext=p1, arrowprops=dict(color=BLUE, connectionstyle="arc3,rad=0.35", **kw), zorder=3)
ax.annotate("", xy=im2, xytext=p2, arrowprops=dict(color=AQUA, connectionstyle="arc3,rad=-0.35", **kw), zorder=3)
kd = dict(arrowstyle="-|>", lw=0.7, color=INK, ls=(0, (2, 1.5)), shrinkA=3, shrinkB=6)
ax.annotate("", xy=p1, xytext=im1, arrowprops=kd, zorder=3)
ax.annotate("", xy=p2, xytext=im1, arrowprops=kd, zorder=3)
ax.annotate("", xy=p1, xytext=im2, arrowprops=kd, zorder=3)
ax.text(im1[0] - 0.07, im1[1], r"$A_1(-1,1)$", fontsize=8, ha="right", va="center")
ax.annotate(r"$A_2(-1,0)$", xy=im2, xytext=(-0.45, 1.3), fontsize=8, ha="left", va="center",
            arrowprops=dict(arrowstyle="-", lw=0.5, color=GRAY, shrinkA=1, shrinkB=4))
ax.text(-1.32, 0.98, r"$\times\frac{2}{3}$", fontsize=8, ha="right", va="center")
ax.text(-1.22, 0.25, r"$\times\frac{2}{3}$", fontsize=8, ha="right", va="center")
ax.text(-0.72, 0.93, r"$\times\frac{2}{3}$", fontsize=8, ha="left", va="center")
ax.text(-1.1, 1.2, r"$\mu_1(-1,1)=\frac{2000}{3003}$", fontsize=8, ha="right", va="bottom")
ax.text(-1.15, -0.02, r"$\mu_2(-1,0)$" "\n" r"$=\frac{1003}{3003}$", fontsize=8, ha="right", va="top")
ax.text(-2.1, -1.32, "inflow at $(-1,1)$: $\\frac{2}{3}(\\mu_1+\\mu_2)=\\frac{2002}{3003}\\geq\\mu_1$\n"
        "inflow at $(-1,0)$: $\\frac{2}{3}\\mu_1=\\frac{4000}{9009}\\geq\\mu_2$", fontsize=8, ha="left", va="top", linespacing=1.6)
ax.set_aspect("equal")
ax.set_xlim(-2.4, 1.15); ax.set_ylim(-2.05, 1.55)
ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
ax.set_title(r"(a) dual certificate on $\Phi_1$ at $\lambda=1$", loc="left")

xs = np.array(Ks)
v = np.array([float(T) * val[K] for K in Ks])
bx.axhline(1.0, color=INK, lw=0.8, ls="-", zorder=1)
bx.axhline(float(T) * 1.3195079108, color=GRAY, lw=0.9, ls=":", zorder=1)
bx.plot(xs, v, "-", color=GRAY, lw=1.0, zorder=2)
bad = v >= 1
bx.plot(xs[bad], v[bad], "v", color=ORANGE, ms=7, mec=INK, mew=0.5, zorder=3, label="TEMPLATE INFEASIBLE at rate 1")
bx.plot(xs[~bad], v[~bad], "o", color=BLUE, ms=5.5, mec=INK, mew=0.5, zorder=3, label=r"STABLE ($\lambda^*<1$)")
bx.annotate(r"$\frac{2}{3}\varphi\approx1.0787$ (Fibonacci selection)", xy=(1, v[0]), xytext=(1.6, 1.035), fontsize=8, va="center",
            arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK, shrinkA=1, shrinkB=5))
bx.annotate(r"rate $76/77$ certified on $\Phi_2$", xy=(2, 76 / 77), xytext=(4.5, 0.962), fontsize=8, va="center",
            arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK, shrinkA=1, shrinkB=5))
bx.plot([2], [76 / 77], "_", color=INK, ms=9, mew=1.2, zorder=4)
bx.text(32, float(T) * 1.3195079108 - 0.004, r"$\frac{2}{3}\times1.31951\leq\hat\rho$", fontsize=8, ha="right", va="top")
bx.set_xscale("log", base=2)
bx.set_xticks(Ks); bx.set_xticklabels([str(K) for K in Ks])
bx.set_xlabel(r"mesh parameter $K$")
bx.set_ylabel(r"$\lambda^*(\Phi_K)$ of the scaled pair")
bx.set_ylim(0.855, 1.10)
grid(bx)
bx.legend(loc="upper right", borderaxespad=0.2)
bx.set_title(r"(b) template value versus $K$", loc="left")
save(fig, "fig_09_dual_certificate_example")
