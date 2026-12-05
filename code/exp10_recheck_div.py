"""Re-examine float-flagged divisible violations (K | K2) without LP: policy value v(K) = rho(M_pi) for the
selection pi returned by value iteration + Howard improvement (a lower bound of lam*(Phi_K), independent of LP tolerances).
A flagged pair is 'confirmed' only if exact certificates exist (exact_cex.run)."""
import sys, json, glob, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from fanlp import Fan
from exact_cex import run
def policy_value(Ms):
    N = Ms[0].shape[0]; x = np.ones(N); S = np.stack(Ms)
    rho = lambda pi: float(np.max(np.abs(np.linalg.eigvals(S[pi, np.arange(N), :]))))
    for _ in range(3000):
        z = np.max(S @ x, axis=0) + 1e-12 * x.mean(); x = z / z.max()
    pi = np.argmax(S @ x, axis=0); best = rho(pi)
    for _ in range(50):
        M = S[pi, np.arange(N), :] + 1e-13
        w, V = np.linalg.eig(M); v = np.abs(V[:, np.argmax(w.real)].real)
        pi2 = np.argmax(S @ v, axis=0); r2 = rho(pi2)
        if r2 <= best + 1e-13: break
        pi, best = pi2, r2
    return best
pat, out = sys.argv[1], sys.argv[2]
fans = {}; res = dict(flagged=0, exact_confirmed=0, policy_excess_max=-1.0, float_excess_max=0.0, rows=[])
for f in sorted(glob.glob(pat)):
    for l in open(f):
        r = json.loads(l)
        for K, K2, g in r['viol']:
            if K2 % K: continue
            n = r['n']; res['flagged'] += 1
            Af = [np.array(A, float) / r['den'] for A in r['A']]
            for k in (K, K2):
                if (n, k) not in fans: fans[(n, k)] = Fan(n, k)
            v1 = policy_value([fans[(n, K)].lift(A) for A in Af]); v2 = policy_value([fans[(n, K2)].lift(A) for A in Af])
            rel = g / r['vals'][str(K)]; pex = v2 / v1 - 1 if v1 > 1e-6 else float('nan')
            ex = None
            if rel > 1e-4:
                try: e = run(r['A'], r['den'], K, K2); ex = bool(e and e['exact'])
                except Exception as err: ex = None
            res['exact_confirmed'] += bool(ex)
            res['float_excess_max'] = max(res['float_excess_max'], rel) if n == 2 else res['float_excess_max']
            if pex == pex: res['policy_excess_max'] = max(res['policy_excess_max'], pex)
            res['rows'].append({'n': n, 'A': r['A'], 'den': r['den'], 'K': K, 'K2': K2, 'float_rel_excess': rel, 'policy_v1': v1, 'policy_v2': v2, 'policy_rel_excess': pex, 'exact': ex})
json.dump(res, open(out, 'w'))
print({k: v for k, v in res.items() if k != 'rows'})
