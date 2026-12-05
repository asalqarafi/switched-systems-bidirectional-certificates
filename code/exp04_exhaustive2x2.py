"""Exhaustive validation on all unordered pairs of 2x2 matrices with entries in {-1,0,1},
scaled by rational alpha. Ground truth bracket for the unscaled JSR: lb = max_{|w|<=12} rho^(1/|w|),
ub = lambda*(Phi_32) (float). Run the exact three-outcome procedure on alpha*A and check
consistency with the bracket.
Usage: exp04_exhaustive2x2.py SHARD NSHARDS OUT.jsonl
"""
import sys, json, itertools, time
from fractions import Fraction as Fr
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from fanlp import Fan, lam_star, jsr_lower
from trichotomy import trichotomy

shard, nsh, outp = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
ALPHAS = [Fr(1, 2), Fr(2, 3), Fr(4, 5), Fr(9, 10), Fr(1)]
mats = [np.array(v).reshape(2, 2) for v in itertools.product((-1, 0, 1), repeat=4)]
pairs = [(i, j) for i in range(len(mats)) for j in range(i + 1, len(mats))]
F32 = Fan(2, 32)
with open(outp, "w") as fo:
    for idx, (i, j) in enumerate(pairs):
        if idx % nsh != shard:
            continue
        A, B = mats[i], mats[j]
        t0 = time.time()
        lb = jsr_lower([A, B], 12)
        ub = lam_star([F32.lift(A), F32.lift(B)]) if lb > 0 else 0.0
        if lb == 0 and ub == 0:
            pass
        for a in ALPHAS:
            As = [[[a * int(v) for v in row] for row in M] for M in (A, B)]
            out, cert, log = trichotomy(As)
            rec = {"i": i, "j": j, "A": A.tolist(), "B": B.tolist(), "alpha": str(a),
                   "lb": lb, "ub": ub, "out": out,
                   "K": (cert or {}).get("K"), "word": (cert or {}).get("word"),
                   "lam": str((cert or {}).get("lam")) if out == "STABLE" else None,
                   "levels": [[K, o] for K, o in log], "sec": round(time.time() - t0, 3)}
            al = float(a)
            if out == "STABLE" and al * lb >= 1 - 1e-12:
                rec["CONFLICT"] = "stable but alpha*lb>=1"
            if out == "UNSTABLE" and al * ub <= 1 + 1e-12:
                rec["CONFLICT"] = "unstable but alpha*ub<=1"
            fo.write(json.dumps(rec) + "\n"); fo.flush()
