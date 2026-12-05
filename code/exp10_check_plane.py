"""Numerical check of the planar lemmas (n = 2, K | K2).
For random instances: lam = (1+eps) * lam*(Phi_K) (float); Neumann iteration y <- 1 + max_i M_i y / lam to its fixed point ybar;
 (A) Lemma A/B: I_K ybar is convex  <=>  for consecutive rays p, c, q with r_c = a r_p + b r_q: y_c <= a y_p + b y_q;
 (B) Theorem: y' = (I_K ybar)(fine rays) satisfies M'_i y' <= lam y' on Phi_K2 and y' >= 1.
usage: check_plane.py seed count out.txt"""
import sys, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from fanlp import Fan, lam_star
seed, count, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
rng = np.random.default_rng(seed)
PAIRS = [(1, 2), (1, 3), (2, 4), (2, 6), (3, 6), (1, 5), (4, 8), (3, 9), (4, 12)]
def cyc(F):
    R = np.array(F.rays, float) / F.K
    return list(np.argsort(np.arctan2(R[:, 1], R[:, 0]))), R
stats = dict(inst=0, pairs=0, skipped=0, convex_fail=0, feas_fail=0, worst_convex=0.0, worst_feas=0.0)
fans = {K: Fan(2, K) for K in set(sum(PAIRS, ()))}
for it in range(count):
    m = int(rng.integers(1, 4)); b = int(rng.integers(1, 4))
    As = [rng.integers(-b, b + 1, size=(2, 2)).astype(float) for _ in range(m)]
    if max(abs(A).max() for A in As) == 0: continue
    stats['inst'] += 1
    for K, K2 in PAIRS:
        F, F2 = fans[K], fans[K2]
        Ms = [F.lift(A) for A in As]
        ls = lam_star(Ms, tol=1e-12)
        if ls < 1e-6: stats['skipped'] += 1; continue
        lam = ls * 1.05
        y = np.ones(len(F.rays)); ok = False
        for j in range(20000):
            z = 1 + np.max([M @ y for M in Ms], axis=0) / lam
            if np.max(np.abs(z - y)) < 1e-13 * np.max(z): ok = True; y = z; break
            y = z
            if not np.isfinite(y).all() or y.max() > 1e12: break
        if not ok: stats['skipped'] += 1; continue
        stats['pairs'] += 1
        order, R = cyc(F); N = len(order); wc = 0.0
        for j in range(N):
            p, c, q = order[j - 1], order[j], order[(j + 1) % N]
            ab = np.linalg.solve(np.array([R[p], R[q]]).T, R[c])
            wc = max(wc, (y[c] - ab[0] * y[p] - ab[1] * y[q]) / y[c])
        stats['worst_convex'] = max(stats['worst_convex'], wc); stats['convex_fail'] += wc > 1e-9
        # restriction to the fine fan: y'(r') = interpolant of y at r'
        y2 = np.array([sum(c * y[s] for s, c in F.conic_coords(np.array(r, float) / F2.K).items()) for r in F2.rays])
        wf = max(float(np.max((F2.lift(A) @ y2 - lam * y2) / y2)) for A in As)
        stats['worst_feas'] = max(stats['worst_feas'], wf); stats['feas_fail'] += (wf > 1e-9) or (y2.min() < 1 - 1e-12)
open(out, 'w').write(str(stats) + '\n'); print(stats)
