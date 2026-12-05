"""Adversarial search, single matrix (m = 1): lambda*(Phi_K) = rho(M_K) (spectral formula with one mode).
Maximise  rho(M_K2)/rho(M_K1) - 1  over real n x n matrices A by random-restart hill climbing.
usage: adv_single.py n K1 K2 seed restarts steps out.jsonl"""
import sys, json, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from fanlp import Fan
n, K1, K2, seed, restarts, steps, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), sys.argv[7]
rng = np.random.default_rng(seed)
F1, F2 = Fan(n, K1), Fan(n, K2)
def rho(F, A):
    return float(np.max(np.abs(np.linalg.eigvals(F.lift(A)))))
def obj(A):
    a = rho(F1, A)
    if a < 1e-9: return -1.0
    return rho(F2, A) / a - 1.0
fo = open(out, 'a'); gbest = -1
for rs in range(restarts):
    mode = rs % 3
    if mode == 0: A = rng.normal(size=(n, n))
    elif mode == 1: A = rng.integers(-2, 3, size=(n, n)).astype(float)
    else: A = rng.integers(-1, 2, size=(n, n)).astype(float) + 0.3 * rng.normal(size=(n, n))
    if np.abs(A).max() == 0: continue
    f = obj(A); sig = 0.3
    for st in range(steps):
        B = A + sig * rng.normal(size=(n, n)) * (rng.random((n, n)) < 0.5)
        g = obj(B)
        if g > f: A, f = B, g; sig = min(sig * 1.3, 1.0)
        else: sig = max(sig * 0.93, 1e-4)
    gbest = max(gbest, f)
    fo.write(json.dumps({'n': n, 'K1': K1, 'K2': K2, 'seed': seed, 'restart': rs, 'obj': f, 'A': A.tolist(),
                         'rho1': rho(F1, A), 'rho2': rho(F2, A)}) + '\n'); fo.flush()
print('done', n, K1, K2, seed, 'best obj', gbest)
