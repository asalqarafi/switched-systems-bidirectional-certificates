"""Does dropping the convexity constraints of the convex CPA LP (Palacios Roman and Hafstein 2024)
change the template value? n = 2, all unordered pairs of 2x2 matrices with entries in {-1,0,1}.
lam_free(K) = inf{lam : y >= 1, M_i y <= lam y}                      (this paper)
lam_cvx(K)  = inf{lam : same + local convexity y_k <= a_k y_{k-1} + b_k y_{k+1}}  (convex CPA)
Reports how often lam_cvx > lam_free (relative gap > 1e-7) per K.
Usage: exp07_convexity.py SHARD NSHARDS OUT.jsonl"""
import sys, json, itertools, math
import numpy as np
from scipy.optimize import linprog
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from fanlp import Fan

def ordered(F):
    ang = [math.atan2(r[1], r[0]) for r in F.rays]
    return sorted(range(len(F.rays)), key=lambda j: ang[j])

def convexity_rows(F):
    order = ordered(F); N = len(order); rows = []
    R = np.array(F.rays, float)
    for k in range(N):
        p, c, q = order[k - 1], order[k], order[(k + 1) % N]
        # r_c = a r_p + b r_q
        a, b = np.linalg.solve(np.column_stack([R[p], R[q]]), R[c])
        row = np.zeros(N); row[c] = 1.0; row[p] -= a; row[q] -= b   # y_c - a y_p - b y_q <= 0
        rows.append(row)
    return np.array(rows)

def feasible(Ms, lam, C=None):
    N = Ms[0].shape[0]
    c = np.zeros(N + 1); c[-1] = -1.0
    blocks = [np.hstack([M - lam * np.eye(N), np.ones((N, 1))]) for M in Ms]
    if C is not None:
        blocks.append(np.hstack([C, np.zeros((C.shape[0], 1))]))
    A = np.vstack(blocks)
    res = linprog(c, A_ub=A, b_ub=np.zeros(A.shape[0]), bounds=[(1, None)] * N + [(None, 1)],
                  method="highs", options={"time_limit": 20.0})
    return res.status == 0 and -res.fun >= 0

def lam_of(Ms, C=None, tol=1e-9):
    lo, hi = 0.0, max(np.abs(M).sum(axis=1).max() for M in Ms) + 1.0
    if C is not None and not feasible(Ms, hi * 4, C):
        return float("inf")
    if C is not None:
        hi *= 4
    while hi - lo > tol * max(1.0, hi):
        mid = (lo + hi) / 2
        if feasible(Ms, mid, C): hi = mid
        else: lo = mid
    return hi

shard, nsh, outp = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
mats = [np.array(v).reshape(2, 2) for v in itertools.product((-1, 0, 1), repeat=4)]
pairs = [(i, j) for i in range(len(mats)) for j in range(i + 1, len(mats))]
fans = {K: (Fan(2, K), None) for K in (1, 2, 4, 8)}
fans = {K: (F, convexity_rows(F)) for K, (F, _) in fans.items()}
with open(outp, "w") as fo:
    for idx, (i, j) in enumerate(pairs):
        if idx % nsh != shard:
            continue
        rec = {"i": i, "j": j}
        for K, (F, C) in fans.items():
            Ms = [F.lift(mats[i]), F.lift(mats[j])]
            rec[f"free{K}"] = lam_of(Ms); rec[f"cvx{K}"] = lam_of(Ms, C)
        fo.write(json.dumps(rec) + "\n"); fo.flush()
