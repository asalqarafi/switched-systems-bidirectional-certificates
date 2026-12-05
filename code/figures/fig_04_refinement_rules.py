"""Figure 4 (refinement rules): exhaustive scan of the 19 683 single matrices with entries in {-1,0,1}
(n = 3) along nested families of fans (Proposition prop:fixed and Section sec:experiments):
increases of lambda* flagged in floating point (relative > 1e-8; lambda* = rho of the lift for one
matrix) and the subset confirmed by an exact primal certificate on the coarser fan and an exact dual
certificate on the finer fan. Data: results/monotonicity/exp11/exhaust/*.jsonl (code/exp11_exhaust.py).
"""

import json, os, glob, collections
from fractions import Fraction as Fr
import numpy as np
from figstyle import plt, save, grid, RES, TEXTWIDTH, BLUE, ORANGE, AQUA, INK, GRAY, LIGHT, FAINT

D = os.path.join(RES, "monotonicity", "exp11", "exhaust")
rows = [json.loads(l) for f in glob.glob(os.path.join(D, "*.jsonl")) for l in open(f)]
summ = [r for r in rows if "summary" in r]
rows = [r for r in rows if "summary" not in r]
nmat = collections.defaultdict(int)
for s in summ:
    nmat[s["family"]] += s["matrices"]
assert all(v == 19683 for v in nmat.values()), dict(nmat)
flag = collections.Counter(tuple(r["step"]) for r in rows)
cert = collections.Counter(tuple(r["step"]) for r in rows if r["cert"] and r["cert"]["exact"])
steps = [(("freud1", "freud2"), r"$\Phi_1\to\Phi_2$"), (("freud2", "freud4"), r"$\Phi_2\to\Phi_4$"),
         (("octa1", "octa2"), r"$O_1\to O_2$"), (("octa2", "octa4"), r"$O_2\to O_4$"), (("octa4", "octa8"), r"$O_4\to O_8$"),
         (("octa1", "octa3"), r"$O_1\to O_3$"), (("octa3", "octa6"), r"$O_3\to O_6$"),
         (("ujack1", "ujack2"), r"$U_1\to U_2$"), (("ujack2", "ujack4"), r"$U_2\to U_4$"),
         (("octa1", "octa1b"), r"$O_1\to O_1^{(1)}$"), (("octa1b", "octa1bb"), r"$O_1^{(1)}\to O_1^{(2)}$")]
assert set(cert) <= {s for s, _ in steps}
assert cert[("freud2", "freud4")] == 12 and cert[("octa2", "octa4")] == 48 and cert[("octa4", "octa8")] == 240
assert cert[("octa3", "octa6")] == 72 and sum(cert.values()) == 372

fig, ax = plt.subplots(figsize=(TEXTWIDTH, 2.95), constrained_layout=True)
ys = np.arange(len(steps))[::-1]
fl = np.array([flag[s] for s, _ in steps]); ce = np.array([cert[s] for s, _ in steps])
ax.barh(ys, fl, height=0.62, color=FAINT, edgecolor=GRAY, lw=0.5, label="flagged in floating point", zorder=2)
ax.barh(ys, ce, height=0.62, color=BLUE, edgecolor="white", lw=0.5, hatch="////", label="confirmed by exact certificates", zorder=3)
for yv, c, f in zip(ys, ce, fl):
    ax.text(max(f, c) + 8, yv, f"{c}", va="center", ha="left", fontsize=8, color=INK)
ax.set_yticks(ys); ax.set_yticklabels([lab for _, lab in steps])
ax.set_xlabel(r"single matrices in $\{-1,0,1\}^{3\times3}$ (out of $19\,683$) with an increase of $\lambda^*$")
ax.set_xlim(0, 450)
grid(ax, "x")
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.02))
print({lab: (int(f), int(c)) for (s, lab), f, c in zip(steps, fl, ce)})


save(fig, "fig_04_refinement_rules")
