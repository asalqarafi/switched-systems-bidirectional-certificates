"""Counterexample hunt for monotonicity of lambda*(Phi_K) in K (float screen).
usage: mono_search.py n m family seed count out.jsonl
Families: int3 (entries in -3..3), int2, int1, rat (entries p/q small), rot (scaled near-rotations, n=2), single handled by m=1.
For each instance computes lam*(Phi_K) for K in KS and records every pair K<K' with lam*(K') > lam*(K)*(1+1e-7)."""
import sys, json, itertools, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from fanlp import Fan, lam_star

n, m, fam, seed, count, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
KS = [1, 2, 3, 4, 5, 6, 8, 9, 12] if n == 2 else [1, 2, 3, 4, 6]
if len(sys.argv) > 7:
    KS = [int(v) for v in sys.argv[7].split(',')]
rng = np.random.default_rng(seed)
fans = {K: Fan(n, K) for K in KS}

def draw():
    if fam.startswith('int'):
        b = int(fam[3:])
        return [rng.integers(-b, b + 1, size=(n, n)).tolist() for _ in range(m)], 1
    if fam == 'rat':
        d = int(rng.integers(1, 7))
        return [rng.integers(-2 * d, 2 * d + 1, size=(n, n)).tolist() for _ in range(m)], d
    if fam == 'sparse':
        As = []
        for _ in range(m):
            A = rng.integers(-2, 3, size=(n, n)) * (rng.random((n, n)) < 0.6)
            As.append(A.tolist())
        return As, 1
    raise SystemExit('family')

fo = open(out, 'a')
nviol = 0
for it in range(count):
    As, d = draw()
    Af = [np.array(A, float) / d for A in As]
    if max(abs(A).max() for A in Af) == 0:
        continue
    vals = {}
    try:
        for K in KS:
            vals[K] = lam_star([fans[K].lift(A) for A in Af], tol=1e-11)
    except Exception as e:
        continue
    viol = [(K, K2, vals[K2] - vals[K]) for K, K2 in itertools.combinations(KS, 2)
            if vals[K2] > vals[K] * (1 + 1e-7) + 1e-9]
    rec = {'n': n, 'm': m, 'fam': fam, 'seed': seed, 'it': it, 'A': As, 'den': d, 'vals': vals, 'viol': viol}
    if viol:
        nviol += 1
    fo.write(json.dumps(rec) + '\n'); fo.flush()
print('done', n, m, fam, seed, 'instances', count, 'with violations', nviol)
