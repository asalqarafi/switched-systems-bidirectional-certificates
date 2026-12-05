"""Figure 11: outputs of Algorithm alg:three in the validation experiments (Section sec:experiments).

Data: results/exp04/*.jsonl (all 3240 pairs of 2x2 matrices in {-1,0,1}, five scalings,
16 200 instances) and results/exp06/*.jsonl (2000 random pairs of 3x3 matrices in {-1,0,1},
four scalings, 8000 instances). Reference class from the independent floating-point bracket
[alpha*lb, alpha*ub] with tolerance 1e-9, exactly as in code/analyze04.py and analyze06.py.
(a) output by reference class; (b) mesh K at which STABLE was returned; (c) length of the word
returned with UNSTABLE.
"""
import json, glob, os, collections
from fractions import Fraction
import numpy as np
from figstyle import plt, save, grid, RES, TEXTWIDTH, BLUE, AQUA, INK, GRAY, LIGHT, FAINT


def load(name):
    recs = [json.loads(l) for f in sorted(glob.glob(os.path.join(RES, name, f"{name}_shard*.jsonl"))) for l in open(f)]
    for r in recs:
        a = float(Fraction(r["alpha"]))
        lo, hi = a * r["lb"], a * r["ub"]
        if hi < 1 - 1e-9:
            r["truth"] = "<1"
        elif lo > 1 + 1e-9:
            r["truth"] = ">1"
        else:
            r["truth"] = "=1"      # jsr = 1 or bracket containing 1
    return recs


R2, R3 = load("exp04"), load("exp06")
assert len(R2) == 16200 and len(R3) == 8000
assert not any("CONFLICT" in r for r in R2 + R3)
t2 = collections.Counter((r["truth"], r["out"]) for r in R2)
t3 = collections.Counter((r["truth"], r["out"]) for r in R3)
assert t2[("<1", "STABLE")] == 7720 and t2[(">1", "UNSTABLE")] == 6900 and t2[("=1", "INCONCLUSIVE")] == 1580
assert t3[("<1", "STABLE")] == 2046 and t3[(">1", "UNSTABLE")] == 5496 and t3[("=1", "INCONCLUSIVE")] == 447
assert t3[("<1", "INCONCLUSIVE")] == 3 and t3[(">1", "INCONCLUSIVE")] == 8
assert sum(v for (tr, o), v in t2.items() if (tr, o) not in {("<1", "STABLE"), (">1", "UNSTABLE"), ("=1", "INCONCLUSIVE")}) == 0

fig = plt.figure(figsize=(TEXTWIDTH, 4.4), constrained_layout=True)
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05])
ax = fig.add_subplot(gs[0, :])
cls = [("2", "<1"), ("2", ">1"), ("2", "=1"), ("3", "<1"), ("3", ">1"), ("3", "=1")]
lab = {"<1": r"$\hat\rho<1$", ">1": r"$\hat\rho>1$", "=1": r"$\hat\rho=1$ or bracket $\ni1$"}
outs = [("STABLE", "STABLE", BLUE, None), ("UNSTABLE", "UNSTABLE", AQUA, "////"), ("INCONCLUSIVE", "no output", FAINT, "....")]
ys = np.arange(len(cls))[::-1]
for (o, name, col, hatch) in outs:
    left = np.zeros(len(cls))
    for i, (n, tr) in enumerate(cls):
        T = t2 if n == "2" else t3
        tot = sum(v for (tt, oo), v in T.items() if tt == tr)
        left[i] = sum(T[(tr, oo)] for (oo, _, _, _) in outs[:[x[0] for x in outs].index(o)]) / tot
    w = []
    for i, (n, tr) in enumerate(cls):
        T = t2 if n == "2" else t3
        tot = sum(v for (tt, oo), v in T.items() if tt == tr)
        w.append(T[(tr, o)] / tot)
    ax.barh(ys, w, left=left, height=0.64, color=col, edgecolor="white" if hatch != "...." else GRAY,
            lw=0.5, hatch=hatch, label=name, zorder=2)
for i, (n, tr) in enumerate(cls):
    T = t2 if n == "2" else t3
    tot = sum(v for (tt, oo), v in T.items() if tt == tr)
    parts = [f"{T[(tr, o)]}" for (o, _, _, _) in outs if T[(tr, o)] > 0]
    names = [nm for (o, nm, _, _) in outs if T[(tr, o)] > 0]
    ax.text(1.015, ys[i], " + ".join(f"{p} {nm}" for p, nm in zip(parts, names)), va="center", ha="left", fontsize=8)
ax.set_yticks(ys)
ax.set_yticklabels([rf"$n={n}$, " + lab[tr] for n, tr in cls])
ax.set_xlim(0, 1); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xticklabels(["0", "25%", "50%", "75%", "100%"])
ax.set_xlabel("share of the instances of each reference class")
ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.32), ncol=3, borderaxespad=0.0)
ax.set_title("(a) output by reference class", loc="left")
for s in ("right",):
    ax.spines[s].set_visible(False)

bx = fig.add_subplot(gs[1, 0])
kc2 = collections.Counter(r["K"] for r in R2 if r["out"] == "STABLE")
kc3 = collections.Counter(r["K"] for r in R3 if r["out"] == "STABLE")
Ks = [1, 2, 4]
x = np.arange(len(Ks))
bx.bar(x - 0.19, [kc2[K] for K in Ks], 0.36, color=BLUE, edgecolor="white", lw=0.5, label=r"$n=2$", zorder=2)
bx.bar(x + 0.19, [kc3[K] for K in Ks], 0.36, color="#eaf3fd", edgecolor=BLUE, lw=0.7, hatch="\\\\\\\\", label=r"$n=3$", zorder=2)
bx.set_yscale("log"); bx.set_ylim(5, 2.5e4)
bx.set_xticks(x); bx.set_xticklabels([rf"$\Phi_{K}$" for K in Ks])
bx.set_ylabel("instances (log scale)")
bx.set_xlabel(r"fan $\Phi_K$")
grid(bx)
bx.legend(loc="upper right")
bx.set_title("(b) STABLE", loc="left")
print("STABLE by K:", dict(kc2), dict(kc3))

cx = fig.add_subplot(gs[1, 1])
wl2 = collections.Counter(len(r["word"]) for r in R2 if r["out"] == "UNSTABLE")
wl3 = collections.Counter(len(r["word"]) for r in R3 if r["out"] == "UNSTABLE")
L = list(range(1, 8))
x = np.arange(len(L))
cx.bar(x - 0.19, [wl2[l] for l in L], 0.36, color=AQUA, edgecolor="white", lw=0.5, label=r"$n=2$", zorder=2)
cx.bar(x + 0.19, [wl3[l] for l in L], 0.36, color="#e5f7f2", edgecolor=AQUA, lw=0.7, hatch="\\\\\\\\", label=r"$n=3$", zorder=2)
cx.set_yscale("log"); cx.set_ylim(1, 2.5e4)
cx.set_xticks(x); cx.set_xticklabels([str(l) for l in L])
cx.set_xlabel(r"word length $|w|$")
grid(cx)
cx.legend(loc="upper right")
cx.set_title("(c) UNSTABLE", loc="left")
print("UNSTABLE by |w|:", dict(wl2), dict(wl3))
save(fig, "fig_11_validation_outcomes")
