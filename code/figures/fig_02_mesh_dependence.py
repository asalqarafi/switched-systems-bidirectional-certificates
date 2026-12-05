"""Figure 2: the template value is not monotone in the mesh (Proposition prop:nonmono, Theorem thm:mono).

(a) n = 2, A = [[2,1],[-2,2]], jsr(A) = rho(A) = sqrt(6): lambda*(Phi_K) = rho(M_K) for K = 1..24
    (one mode, Theorem thm:spectral; floating-point eigenvalues of the lift = numerical
    observation), the divisibility chains 1|2|4|8|16 and 3|6|12|24 (nonincreasing by
    Theorem thm:mono), and the two exact certificates lambda*(Phi_2) <= 123/50 < 247/100 <= lambda*(Phi_3)
    (results/monotonicity/certs/cex_n2_K2_K3.json, re-verified in exact arithmetic here).
(b) n = 3, B = [[-1,0,-1],[-1,0,2],[2,0,2]], jsr(B) = 1: lambda*(Phi_K) for K = 1, 2, 3, 4, 6
    (floating point) with the exact bounds of the paper: <= 6/5 on Phi_1, >= sqrt 2 on Phi_2,
    <= 21/20 on Phi_4, and <= 6/5 on the adapted fan Psi_2 with the same 98 rays as Phi_2.
"""
import json, os
from fractions import Fraction as Fr
import numpy as np
from figstyle import plt, save, grid, RES, TEXTWIDTH, BLUE, ORANGE, AQUA, INK, GRAY, LIGHT
from fanlp import Fan
from certs import verify_primal, verify_dual
from exp11_fans import freud


def rho(M):
    return float(max(abs(np.linalg.eigvals(M))))


# ---------------------------------------------------------------- (a) n = 2
A = [[2, 1], [-2, 2]]
Ks = list(range(1, 25))
lam2 = {K: rho(Fan(2, K).lift(A)) for K in Ks}
d = json.load(open(os.path.join(RES, "monotonicity", "certs", "cex_n2_K2_K3.json")))
assert d["lamP"] == "123/50" and d["lamD"] == "247/100"
okP = verify_primal([Fan(2, 2).lift(A, exact=True)], [Fr(v) for v in d["y"]], Fr(123, 50))
okD = verify_dual([Fan(2, 3).lift(A, exact=True)], [[Fr(v) for v in d["mu"][0]]], Fr(247, 100))
okP = okP[0] if isinstance(okP, tuple) else okP
okD = okD[0] if isinstance(okD, tuple) else okD
assert okP and okD, (okP, okD)
assert lam2[2] <= 123 / 50 < 247 / 100 <= lam2[3]

# ---------------------------------------------------------------- (b) n = 3
B = [[-1, 0, -1], [-1, 0, 2], [2, 0, 2]]
K3 = [1, 2, 3, 4, 6]
lam3 = {K: rho(freud(K).lift(B)) for K in K3}
assert lam3[1] <= 1.2 + 1e-9 and lam3[2] >= np.sqrt(2) - 1e-9 and lam3[4] <= 1.05 + 1e-9

fig, (ax, bx) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.65), gridspec_kw={"width_ratios": [1.35, 1]},
                             constrained_layout=True)
j = np.sqrt(6)
rel = {K: lam2[K] / j - 1 for K in Ks}
ax.plot(Ks, [rel[K] for K in Ks], "o", ms=3.4, color=LIGHT, mec=GRAY, mew=0.4, zorder=2, label=r"all $K\leq 24$")
c1 = [1, 2, 4, 8, 16]
c3 = [3, 6, 12, 24]
ax.plot(c1, [rel[K] for K in c1], "-o", color=BLUE, ms=4.2, lw=1.2, mec="white", mew=0.5, zorder=3,
        label=r"chain $1\,|\,2\,|\,4\,|\,8\,|\,16$")
ax.plot(c3, [rel[K] for K in c3], "--s", color=AQUA, ms=3.8, lw=1.2, mec="white", mew=0.5, zorder=3,
        label=r"chain $3\,|\,6\,|\,12\,|\,24$")
# exact bounds drawn at their true K, hollow so the computed values underneath stay visible
ax.plot([2], [123 / 50 / j - 1], "v", mfc="none", mec=ORANGE, ms=8.0, mew=1.3, zorder=5,
        label=r"$\lambda^*(\Phi_2)\leq 123/50$ (exact)")
ax.plot([3], [247 / 100 / j - 1], "^", mfc="none", mec=ORANGE, ms=8.0, mew=1.3, zorder=5,
        label=r"$\lambda^*(\Phi_3)\geq 247/100$ (exact)")
ax.set_yscale("log")
ax.set_xlabel(r"mesh parameter $K$")
ax.set_ylabel(r"$\lambda^*(\Phi_K)/\hat\rho(A)-1$")
ax.set_xlim(0, 25)
ax.set_ylim(5e-5, 0.6)
ax.set_xticks([1, 2, 3, 4, 6, 8, 12, 16, 24])
grid(ax)
ax.legend(loc="upper right", handlelength=2.2, borderaxespad=0.2)
ax.set_title("(a) $n=2$, $A$, $\\hat\\rho(A)=$\u221a6", loc="left")

bx.axhline(1.0, color=GRAY, lw=0.9, ls=":", zorder=1)
bx.plot(K3, [lam3[K] for K in K3], "-o", color=BLUE, ms=4.2, lw=1.2, mec="white", mew=0.5, zorder=3,
        label=r"$\lambda^*(\Phi_K;B)$")
bx.plot([1], [1.2], "v", color=ORANGE, ms=6.5, mec=INK, mew=0.5, zorder=4, label="exact bound")
bx.plot([2], [np.sqrt(2)], "^", color=ORANGE, ms=6.5, mec=INK, mew=0.5, zorder=4)
bx.plot([4], [1.05], "v", color=ORANGE, ms=6.5, mec=INK, mew=0.5, zorder=4)
bx.plot([2], [1.2], "D", color=AQUA, ms=5.0, mec=INK, mew=0.5, zorder=4, label=r"adapted fan $\Psi_2$")
bx.annotate(r"$\leq 6/5$", xy=(1, 1.2), xytext=(1.0, 1.33), fontsize=8, ha="center",
            arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK, shrinkA=1, shrinkB=4))
bx.annotate("\u2265\u221a2", xy=(2, np.sqrt(2)), xytext=(2.0, 1.53), fontsize=8, ha="center",
            arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK, shrinkA=1, shrinkB=4))
bx.annotate(r"$\leq 6/5$", xy=(2, 1.2), xytext=(2.75, 1.03), fontsize=8, ha="center",
            arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK, shrinkA=1, shrinkB=4))
bx.annotate(r"$\leq 21/20$", xy=(4, 1.05), xytext=(4.6, 1.16), fontsize=8, ha="center",
            arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK, shrinkA=1, shrinkB=4))
bx.text(5.0, 0.985, r"$\hat\rho(B)=1$", ha="center", va="top", fontsize=8)
bx.set_xlabel(r"mesh parameter $K$")
bx.set_ylabel(r"$\lambda^*$")
bx.set_xticks(K3)
bx.set_xlim(0.5, 6.5)
bx.set_ylim(0.9, 1.62)
grid(bx)
bx.legend(loc="upper right", handlelength=1.6)
bx.set_title(r"(b) $n=3$, $B$, $\hat\rho(B)=1$", loc="left")
print("n=2:", {K: round(v, 6) for K, v in lam2.items()})
print("n=3:", {K: round(v, 6) for K, v in lam3.items()})
save(fig, "fig_02_mesh_dependence")
