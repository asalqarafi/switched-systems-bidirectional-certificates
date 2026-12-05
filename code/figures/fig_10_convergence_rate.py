"""Figure 10: convergence of lambda*(Phi_K) to the joint spectral radius against the bound of
Theorem thm:conv (numerical observation, Section sec:experiments).

Data: results/exp05.txt (code/exp05_rate_hadamard.py): 12 random pairs of 2x2 integer matrices
with entries in {-3,...,3}; for K = 1, 2, 4, ..., 64 the relative gap lambda*(Phi_K)/lb - 1,
where lb = max_{|w|<=12} rho(A_w)^{1/|w|}; the gauge N of Theorem thm:conv is the certificate on
Phi_128 (rate lambda = lambda*(Phi_128) = lb (1 + e_128), eccentricity <= kappa), so the bound
reads lambda (1 + kappa/K) / lb - 1. Gaps below 1e-9 (floating-point agreement with lb) are
drawn on the bottom line as "exact".
"""
import os, re
import numpy as np
from figstyle import plt, save, grid, RES, TEXTWIDTH, BLUE, ORANGE, INK, GRAY, LIGHT

txt = open(os.path.join(RES, "exp05.txt")).read().split("== convergence rate (n=2)")[1]
rows = []
for line in txt.strip().splitlines():
    if not line.startswith("lb="):
        continue
    lb = float(re.search(r"lb=([0-9.]+)", line).group(1))
    e128 = float(re.search(r"lam_big/lb-1=([-0-9.e]+)", line).group(1))
    kap = float(re.search(r"kappa<=([0-9.]+)", line).group(1))
    viol = int(re.search(r"viol=(\d+)", line).group(1))
    gaps = {int(k): float(v) for k, v in re.findall(r"K(\d+):([-0-9.e]+)", line)}
    rows.append(dict(lb=lb, e=e128, kappa=kap, viol=viol, gaps=gaps))
assert len(rows) == 12 and all(r["viol"] == 0 for r in rows)
Ks = [1, 2, 4, 8, 16, 32, 64]
FLOOR = 1e-9
for r in rows:
    r["bound"] = {K: (1 + r["e"]) * (1 + r["kappa"] / K) - 1 for K in Ks}
    assert all(r["gaps"][K] <= r["bound"][K] for K in Ks)
    exact = [K for K in Ks if all(r["gaps"][k] < FLOOR for k in Ks if k >= K)]
    r["exactK"] = exact[0] if exact else None
nexact = sum(r["exactK"] is not None for r in rows)
assert nexact == 10 and sum(r["exactK"] is not None and r["exactK"] <= 16 for r in rows) == 9
slow = [r for r in rows if r["exactK"] is None]
assert len(slow) == 2

fig, ax = plt.subplots(figsize=(TEXTWIDTH, 3.9), constrained_layout=True)
yfloor = 2.2e-6
for r in rows:
    if r["exactK"] is None:
        continue
    pts = [(K, r["gaps"][K]) for K in Ks if r["gaps"][K] >= FLOOR]
    if len(pts) >= 2:
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-", color=LIGHT, lw=0.9, zorder=1)
    if pts:
        ax.plot([pts[-1][0]], [pts[-1][1]], "o", color=LIGHT, ms=2.8, zorder=1)
ax.plot([], [], "-", color=LIGHT, lw=0.9, label=r"10 pairs that reach lb (shown while gap $\geq10^{-9}$)")
cols = [(BLUE, "o", "-"), (ORANGE, "s", "--")]
for (c, m, ls), r in zip(cols, slow):
    ax.plot(Ks, [r["gaps"][K] for K in Ks], ls, marker=m, color=c, ms=4.5, mec="white", mew=0.5, lw=1.3, zorder=3,
            label=rf"pair with lb $={r['lb']:.4f}$: gap")
    ax.plot(Ks, [r["bound"][K] for K in Ks], ls, color=c, lw=0.9, alpha=0.9, zorder=2,
            marker=m, mfc="white", mec=c, ms=3.5, label=rf"its bound $\lambda(1+\kappa/K)$, $\kappa\leq{r['kappa']:.2f}$")
ref = np.array([1, 64.0])
ax.plot(ref, 0.45 / ref, ":", color=INK, lw=0.9, zorder=2, label=r"slope $1/K$")
xe = sorted(r["exactK"] for r in rows if r["exactK"] is not None)
from collections import Counter
for K, cnt in Counter(xe).items():
    ax.plot([K], [yfloor], "v", color=GRAY, ms=5.5, mec=INK, mew=0.4, zorder=4)
    ax.text(K * 1.13, yfloor * 1.5, f"{cnt}", fontsize=8, ha="left", va="bottom", color=INK)
ax.plot([], [], "v", color=GRAY, mec=INK, mew=0.4, ms=5, label=r"first $K$ from which gap $<10^{-9}$ (number of pairs)")
ax.set_xscale("log", base=2); ax.set_yscale("log")
ax.set_xticks(Ks); ax.set_xticklabels([str(K) for K in Ks])
ax.set_ylim(1e-6, 30)
ax.set_xlim(0.85, 75)
ax.set_xlabel(r"mesh parameter $K$")
ax.set_ylabel(r"relative gap $\lambda^*(\Phi_K)/\mathrm{lb}-1$")
grid(ax)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, borderaxespad=0, columnspacing=1.2)
print("exact from K:", xe, " slow pairs:", [(round(r["lb"], 6), r["kappa"]) for r in slow])
save(fig, "fig_10_convergence_rate")
