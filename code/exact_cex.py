"""Exact verification of a monotonicity violation lam*(Phi_K2) > lam*(Phi_K1).
usage: exact_cex.py '<json As>' den K1 K2
Finds rational lam with: exact primal certificate on Phi_K1 at lam  (=> lam*(Phi_K1) <= lam)
                         exact dual certificate on Phi_K2 at lam2 > lam (=> lam*(Phi_K2) >= lam2).
All final checks in fractions.Fraction (verify_primal / verify_dual from certs.py)."""
import sys, json, numpy as np
from fractions import Fraction as Fr
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from fanlp import Fan, lam_star
from certs import exact_lift, primal_lp, dual_lp, rat, verify_primal, verify_dual

def run(As, den, K1, K2, lamP=None, lamD=None, verbose=True):
    n = len(As[0])
    Aex = [[[Fr(v, den) for v in row] for row in A] for A in As]
    Af = [np.array(A, float) / den for A in As]
    F1, F2 = Fan(n, K1), Fan(n, K2)
    M1, M2 = [F1.lift(A) for A in Af], [F2.lift(A) for A in Af]
    l1, l2 = lam_star(M1, tol=1e-12), lam_star(M2, tol=1e-12)
    if l2 <= l1 + 1e-8:
        return None
    E1, E2 = exact_lift(F1, Aex), exact_lift(F2, Aex)
    gap = l2 - l1
    lamP = Fr(lamP) if lamP else Fr(l1 + gap / 3).limit_denominator(10**6)      # primal rate, above lam*(K1)
    lamD = Fr(lamD) if lamD else Fr(l1 + 2 * gap / 3).limit_denominator(10**6)  # dual rate, below lam*(K2)
    assert lamP < lamD
    okP = okD = False
    for d in (10**6, 10**9, 10**12):
        t, y = primal_lp(M1, (l1 + float(lamP)) / 2)
        if y is None: break
        yr = [max(rat(v, d), Fr(1)) for v in y]
        okP, worst = verify_primal(E1, yr, lamP)
        if okP: break
    for d in (10**6, 10**9, 10**12):
        out = dual_lp(M2, (l2 + float(lamD)) / 2)
        if out is None: break
        mr = [[(rat(v, d) if v > 1e-13 else Fr(0)) for v in mu] for mu in out[0]]
        okD, kind = verify_dual(E2, mr, lamD)
        if okD: break
    res = {'A': As, 'den': den, 'K1': K1, 'K2': K2, 'lam1_float': l1, 'lam2_float': l2,
           'lamP': str(lamP), 'lamD': str(lamD), 'primal_ok': bool(okP), 'dual_ok': bool(okD),
           'exact': bool(okP and okD)}
    if okP and okD:
        res['y'] = [str(v) for v in yr]; res['mu'] = [[str(v) for v in mu] for mu in mr]; res['dual_kind'] = kind
    return res

if __name__ == '__main__':
    As = json.loads(sys.argv[1]); den = int(sys.argv[2]); K1 = int(sys.argv[3]); K2 = int(sys.argv[4])
    lp = sys.argv[6] if len(sys.argv) > 6 else None; ld = sys.argv[7] if len(sys.argv) > 7 else None
    r = run(As, den, K1, K2, lp, ld)
    if r is None: print('no float violation'); sys.exit()
    print({k: v for k, v in r.items() if k not in ('y', 'mu')})
    if len(sys.argv) > 5 and sys.argv[5] != '-': json.dump(r, open(sys.argv[5], 'w'), default=float)
