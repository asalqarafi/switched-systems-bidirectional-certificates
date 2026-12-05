"""exp11: search for value increases under nested refinement for fixed (A-independent)
families of simplicial fans in R^3, single matrix (lambda* = rho(M), Theorem spectral).
Flagged increases are certified exactly: rational primal certificate on the coarse fan
at lamP and rational dual certificate on the fine fan at lamD > lamP.

usage: exp11_search.py FAMILY SEED COUNT ENTRY OUT.jsonl
FAMILY in {freud, ujack, octa, octa3, baryocta, baryfreud}; ENTRY = max |entry| (integers).
"""
import sys, json, time
from fractions import Fraction as Fr
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from exp11_fans import freud, ujack, octa, bary, refines
from certs import primal_lp, dual_lp, rat, verify_primal, verify_dual


def chain(fam):
    if fam == 'freud':
        return [freud(1), freud(2), freud(4)]
    if fam == 'ujack':
        return [ujack(1), ujack(2), ujack(4)]
    if fam == 'octa':
        return [octa(1), octa(2), octa(4), octa(8)]
    if fam == 'octa3':
        return [octa(1), octa(3), octa(6)]
    if fam == 'baryocta':
        F = octa(1)
        return [F, bary(F), bary(bary(F))]
    if fam == 'baryfreud':
        F = freud(1)
        return [F, bary(F), bary(bary(F))]
    raise ValueError(fam)


def rho(M):
    return float(max(abs(np.linalg.eigvals(M))))


def certify(Fc, Ff, A, lc, lf):
    gap = lf - lc
    lamP = Fr(lc + gap / 3).limit_denominator(10**4)
    lamD = Fr(lc + 2 * gap / 3).limit_denominator(10**4)
    if not (lamP < lamD and lamP > lc and lamD < lf):
        return None
    Mc, Mf = Fc.lift(A), Ff.lift(A)
    Ec, Ef = Fc.lift(A, exact=True), Ff.lift(A, exact=True)
    okP = okD = False
    for d in (10**6, 10**9, 10**12):
        t, y = primal_lp([Mc], (lc + float(lamP)) / 2)
        if y is None:
            break
        yr = [max(rat(v, d), Fr(1)) for v in y]
        okP, _ = verify_primal([Ec], yr, lamP)
        if okP:
            break
    for d in (10**6, 10**9, 10**12):
        out = dual_lp([Mf], (lf + float(lamD)) / 2)
        if out is None:
            break
        mr = [[(rat(v, d) if v > 1e-13 else Fr(0)) for v in mu] for mu in out[0]]
        okD, kind = verify_dual([Ef], mr, lamD)
        if okD:
            break
    return {'lamP': str(lamP), 'lamD': str(lamD), 'primal_ok': bool(okP), 'dual_ok': bool(okD),
            'exact': bool(okP and okD)}


if __name__ == '__main__':
    fam, seed, count, E, outp = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    fans = chain(fam)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    with open(outp, 'w') as fo:
        nest = [refines(fans[j + 1], fans[j])[0] for j in range(len(fans) - 1)]
        fo.write(json.dumps({'family': fam, 'levels': [f.name for f in fans], 'rays': [len(f.rays) for f in fans],
                             'cones': [len(f.cones) for f in fans], 'nested_exact': nest,
                             'complete_exact': [f.check_complete()[0] for f in fans]}) + '\n')
        for it in range(count):
            A = rng.integers(-E, E + 1, size=(3, 3)).tolist()
            if abs(np.linalg.det(np.array(A, float))) < 0.5 and rng.random() < 0.5:
                pass                                   # keep some singular matrices too
            vals = [rho(F.lift(A)) for F in fans]
            rec = {'A': A, 'vals': vals}
            incs = []
            for j in range(len(fans) - 1):
                if vals[j + 1] > vals[j] * (1 + 1e-6) + 1e-9:
                    incs.append(j)
            rec['inc'] = incs
            if incs:
                j = max(incs, key=lambda j: vals[j + 1] / max(vals[j], 1e-12))
                if vals[j + 1] - vals[j] > 1e-3 * max(1.0, vals[j]):
                    rec['cert_step'] = j
                    rec['cert'] = certify(fans[j], fans[j + 1], A, vals[j], vals[j + 1])
            fo.write(json.dumps(rec) + '\n')
            fo.flush()
    print('done', fam, seed, count, time.time() - t0)
