"""exp11: adversarial search for an increase of lambda* = rho(lift) under one nested
refinement step of a fixed family of fans in R^3 (single matrix).  Random-restart hill
climbing on real matrices, then rounding to small rationals and exact certification
(certify() of exp11_search: rational primal on the coarse fan, rational dual on the fine fan).

usage: exp11_adv.py FAMILY J SEED RESTARTS STEPS OUT.jsonl    (step: level J -> J+1)
"""
import sys, json, time
from fractions import Fraction as Fr
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from exp11_search import chain, certify


def rho(F, A):
    return float(np.max(np.abs(np.linalg.eigvals(F.lift(A)))))


if __name__ == '__main__':
    fam, J, seed, restarts, steps, outp = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
    fans = chain(fam)
    Fc, Ff = fans[J], fans[J + 1]
    rng = np.random.default_rng(seed)

    def obj(A):
        a = rho(Fc, A)
        if a < 1e-9:
            return -1.0
        return rho(Ff, A) / a - 1.0
    fo = open(outp, 'a')
    t0 = time.time()
    for rs in range(restarts):
        mode = rs % 3
        if mode == 0:
            A = rng.normal(size=(3, 3))
        elif mode == 1:
            A = rng.integers(-2, 3, size=(3, 3)).astype(float)
        else:
            A = rng.integers(-1, 2, size=(3, 3)).astype(float) + 0.3 * rng.normal(size=(3, 3))
        if np.abs(A).max() == 0:
            continue
        f = obj(A)
        sig = 0.3
        for st in range(steps):
            B = A + sig * rng.normal(size=(3, 3)) * (rng.random((3, 3)) < 0.5)
            g = obj(B)
            if g > f:
                A, f = B, g
                sig = min(sig * 1.3, 1.0)
            else:
                sig = max(sig * 0.93, 1e-4)
        rec = {'family': fam, 'step': [Fc.name, Ff.name], 'restart': rs, 'obj': f, 'A': A.tolist()}
        if f > 1e-3:
            # round to small denominators and certify the best rounded matrix with a clear gap
            best = None
            s = np.abs(A).max()
            for d in (1, 2, 3, 4, 5, 10, 20):
                Ar = np.round(A / s * d).astype(int)
                if np.abs(Ar).max() == 0:
                    continue
                lc, lf = rho(Fc, Ar), rho(Ff, Ar)
                if lc > 1e-9 and lf > lc * (1 + 1e-3):
                    best = (Ar.tolist(), lc, lf)
                    break
            if best:
                Ar, lc, lf = best
                rec.update({'A_int': Ar, 'rho_coarse': lc, 'rho_fine': lf,
                            'cert': certify(Fc, Ff, Ar, lc, lf)})
        fo.write(json.dumps(rec) + '\n')
        fo.flush()
    print('done', fam, J, seed, time.time() - t0)
