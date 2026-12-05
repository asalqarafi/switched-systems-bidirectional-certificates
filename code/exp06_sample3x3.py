"""Random sample of pairs of 3x3 matrices with entries in {-1,0,1}; same protocol as exp04 with
K in (1,2,4), words <= 8; reference bracket lb (words <= 10), ub = lambda*(Phi_6).
Usage: exp06_sample3x3.py SHARD NSHARDS NPAIRS OUT.jsonl"""
import sys, json, time
from fractions import Fraction as Fr
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from fanlp import Fan, lam_star, jsr_lower
from trichotomy import trichotomy
shard, nsh, npairs, outp = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
rng = np.random.default_rng(2026)
pairs = [(rng.integers(-1, 2, size=(3, 3)), rng.integers(-1, 2, size=(3, 3))) for _ in range(npairs)]
ALPHAS = [Fr(1, 2), Fr(2, 3), Fr(4, 5), Fr(1)]
F6 = Fan(3, 6)
with open(outp, "w") as fo:
    for idx, (A, B) in enumerate(pairs):
        if idx % nsh != shard:
            continue
        t0 = time.time()
        lb = jsr_lower([A, B], 10)
        ub = lam_star([F6.lift(A), F6.lift(B)], tol=1e-8) if lb > 0 else 0.0
        for a in ALPHAS:
            As = [[[a * int(v) for v in row] for row in M] for M in (A, B)]
            out, cert, log = trichotomy(As, Ks=(1, 2, 4), max_len=8)
            rec = {"idx": idx, "A": A.tolist(), "B": B.tolist(), "alpha": str(a), "lb": lb, "ub": ub,
                   "out": out, "K": (cert or {}).get("K"), "word": (cert or {}).get("word"),
                   "lam": str((cert or {}).get("lam")) if out == "STABLE" else None,
                   "levels": [[K, o] for K, o in log], "sec": round(time.time() - t0, 3)}
            al = float(a)
            if out == "STABLE" and al * lb >= 1 - 1e-12: rec["CONFLICT"] = "stable but alpha*lb>=1"
            if out == "UNSTABLE" and al * ub <= 1 + 1e-12: rec["CONFLICT"] = "unstable but alpha*ub<=1"
            fo.write(json.dumps(rec) + "\n"); fo.flush()
