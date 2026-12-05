"""exp11: exact certificates of value increases for the fixed nested families octa and
bary (n = 3, single matrix), saved to results/monotonicity/exp11/certs/*.json.
Each file holds A, the two fans (by family name and level), the rates a < b, a rational
primal y >= 1 on the coarse fan with M y <= a y, and a rational dual mu >= 0 on the fine
fan with (M^T - b I) mu >= 0, mu != 0.  Checked again from scratch by verify_paper.py.

usage: exp11_certs.py OUTDIR [NAME ...]
"""
import sys, os, json
from fractions import Fraction as Fr
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from exp11_fans import octa, bary, ujack
from certs import primal_lp, dual_lp, rat, verify_primal, verify_dual


def fam(name):
    return {'octa2': lambda: octa(2), 'octa4': lambda: octa(4), 'octa3': lambda: octa(3), 'octa6': lambda: octa(6),
            'bary1': lambda: bary(octa(1)), 'ujack1': lambda: ujack(1), 'ujack2': lambda: ujack(2), 'bary2': lambda: bary(bary(octa(1)))}[name]()


def make(A, cname, fname, a, b):
    Fc, Ff = fam(cname), fam(fname)
    Mc, Mf = Fc.lift(A), Ff.lift(A)
    Ec, Ef = Fc.lift(A, exact=True), Ff.lift(A, exact=True)
    rc, rf = float(max(abs(np.linalg.eigvals(Mc)))), float(max(abs(np.linalg.eigvals(Mf))))
    y = mu = None
    for d in (10**4, 10**6, 10**9, 10**12):
        t, yf = primal_lp([Mc], (rc + float(a)) / 2)
        if yf is None:
            break
        yr = [max(rat(v, d), Fr(1)) for v in yf]
        if verify_primal([Ec], yr, a)[0]:
            y = yr
            break
    for d in (10**4, 10**6, 10**9, 10**12):
        out = dual_lp([Mf], (rf + float(b)) / 2)
        if out is None:
            break
        mr = [(rat(v, d) if v > 1e-13 else Fr(0)) for v in out[0][0]]
        if verify_dual([Ef], [mr], b)[0]:
            mu = mr
            break
    return {'A': A, 'coarse': cname, 'fine': fname, 'a': str(a), 'b': str(b), 'rho_coarse_float': rc,
            'rho_fine_float': rf, 'y': [str(v) for v in y] if y else None, 'mu': [str(v) for v in mu] if mu else None}


if __name__ == '__main__':
    od = sys.argv[1]
    os.makedirs(od, exist_ok=True)
    jobs = [
        ('octa_O2_O4', [[1, -1, -1], [-1, 0, 0], [0, -1, 0]], 'octa2', 'octa4', Fr(21, 20), Fr(6, 5)),
        ('octa_O3_O6_nilpotent', [[1, 0, 1], [-1, 0, 1], [-1, 0, -1]], 'octa3', 'octa6', Fr(1, 100), Fr(3, 10)),
        ('ujack_UJ1_UJ2', [[-2, 1, 1], [-2, -1, 0], [-1, 2, 1]], 'ujack1', 'ujack2', Fr(21, 20), Fr(23, 20)),
        ('bary_P', [[1, 0, 1], [-2, -1, 2], [1, -1, 0]], 'bary1', 'bary2', Fr(4790, 2801), Fr(15245, 8914)),
    ]
    sel = sys.argv[2:]
    for name, A, c, f, a, b in jobs:
        if sel and name not in sel:
            continue
        r = make(A, c, f, a, b)
        json.dump(r, open(os.path.join(od, name + '.json'), 'w'))
        print(name, 'primal' if r['y'] else 'NO PRIMAL', 'dual' if r['mu'] else 'NO DUAL', r['rho_coarse_float'], r['rho_fine_float'])
