"""Single matrix (m = 1): lam*(Phi_K) = rho(M_K), computed by eigenvalues (no LP).
Random matrices; all pairs K < K2 from KS; counts relative excess rho(M_K2)/rho(M_K) - 1 > tol, split divisible / non-divisible.
usage: single_eig.py n family seed count KS out.json   (family: intB | gauss)"""
import sys, json, itertools, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from fanlp import Fan
n, fam, seed, count, KS, out = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), [int(v) for v in sys.argv[5].split(',')], sys.argv[6]
rng = np.random.default_rng(seed); fans = {K: Fan(n, K) for K in KS}; TOL = 1e-7
st = dict(n=n, family=fam, seed=seed, KS=KS, tol=TOL, instances=0, inst_div_viol=0, inst_nondiv_viol=0, max_div_excess=-1.0, max_nondiv_excess=-1.0, pair_div={}, top_div=[])
for it in range(count):
    A = rng.integers(-int(fam[3:]), int(fam[3:]) + 1, size=(n, n)).astype(float) if fam.startswith('int') else rng.normal(size=(n, n))
    v = {K: float(np.max(np.abs(np.linalg.eigvals(fans[K].lift(A))))) for K in KS}
    if max(v.values()) < 1e-6: continue      # nilpotent-like lifts: relative excess undefined
    st['instances'] += 1; dv = nd = False
    for K, K2 in itertools.combinations(KS, 2):
        if v[K] < 1e-6:
            ex = float('inf') if v[K2] > 1e-3 else 0.0
        else: ex = v[K2] / v[K] - 1
        if K2 % K == 0:
            key = '%d->%d' % (K, K2); c = st['pair_div'].setdefault(key, [0, 0]); c[0] += 1
            if ex > TOL:
                c[1] += 1; dv = True
                st['top_div'].append([min(ex, 1e9), K, K2, A.tolist(), v[K], v[K2]])
            if ex < 1e9: st['max_div_excess'] = max(st['max_div_excess'], ex)
        else:
            nd |= ex > TOL
            if ex < 1e9: st['max_nondiv_excess'] = max(st['max_nondiv_excess'], ex)
    st['inst_div_viol'] += dv; st['inst_nondiv_viol'] += nd
    st['top_div'] = sorted(st['top_div'], key=lambda t: -t[0])[:20]
json.dump(st, open(out, 'w')); print({k: v for k, v in st.items() if k != 'top_div'})
