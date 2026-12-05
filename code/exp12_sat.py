"""exp12 (tema-03): is there a fan on R_2 that refines Phi_1 and does not increase the value for
any single matrix of a test set?  Counterexample-guided search with a SAT solver.

Variables: for each of the 48 triangles of Phi_1, one of its 4 triangulations by the 6 points of
R_2 it contains (exp12_refine_bb.choices).  For a matrix A only the triangles that contain an image
A r (r in R_2) in their interior affect the lift; a model that makes rho(Sigma_2; A) exceed
rho(Phi_1; A) is excluded by the clause 'not (this choice on these triangles)'.  Loop until UNSAT
(no refinement survives the test set) or a model survives every matrix.
Floating point is used here only to find the clauses; the clauses of an UNSAT core are then
certified exactly by exp12_certify.py.
"""
import sys, json, itertools, time, pickle
import numpy as np
from multiprocessing import Pool
from pysat.solvers import Cadical153
from exp11_fans import freud
from exp12_refine_bb import setup

F1 = freud(1)
NT = len(F1.cones)

def var(t, ch):
    return 4 * t + ch + 1

def rho_rows(rows):
    S = sorted({s for d in rows.values() for s in d})
    if not S:
        return 0.0
    pos = {s: i for i, s in enumerate(S)}
    M = np.zeros((len(S), len(S)))
    for k, d in rows.items():
        if k in pos:
            for s, v in d.items():
                M[pos[k], pos[s]] += float(v)
    return max(abs(np.linalg.eigvals(M)))

def prep(A):
    rays2, fixed, var_ = setup(F1, A)
    r0 = max(abs(np.linalg.eigvals(F1.lift(A)))) if True else None
    return A, fixed, var_, r0

def check(args):
    """Return (A, restricted assignment) if the model increases the value for A."""
    A, fixed, var_, r0, model = args
    rows = dict(fixed)
    for t, chs in var_.items():
        rows.update(chs[model[t]])
    r = rho_rows(rows)
    if r > r0 * (1 + 1e-7) + 1e-9:
        return (A, {t: model[t] for t in var_}, r, r0)
    return None

def main(which, out, workers=8):
    if which == "ternary":
        mats = [np.array(p).reshape(3, 3).tolist() for p in itertools.product((-1, 0, 1), repeat=9)]
    else:
        rng = np.random.default_rng(int(which))
        mats = [rng.integers(-2, 3, (3, 3)).tolist() for _ in range(20000)]
    t0 = time.time()
    with Pool(workers) as P:
        data = [d for d in P.map(prep, mats, chunksize=200) if d[2]]   # matrices with variable rows
    print(f"{len(mats)} matrices, {len(data)} with choice-dependent lift; prep {time.time()-t0:.0f}s", flush=True)
    S = Cadical153()
    for t in range(NT):
        S.add_clause([var(t, c) for c in range(4)])
        for a, b in itertools.combinations(range(4), 2):
            S.add_clause([-var(t, a), -var(t, b)])
    clauses = []
    it = 0
    with Pool(workers) as P:
        while S.solve():
            it += 1
            m = set(l for l in S.get_model() if l > 0)
            model = [next(c for c in range(4) if var(t, c) in m) for t in range(NT)]
            bad = [b for b in P.imap_unordered(check, [(A, f, v, r0, model) for A, f, v, r0 in data], chunksize=200) if b]
            print(f"iter {it}: model violates {len(bad)} matrices ({time.time()-t0:.0f}s)", flush=True)
            if not bad:
                print("SURVIVOR model:", model)
                json.dump({"status": "SAT", "model": model, "clauses": clauses}, open(out, "w"))
                return
            bad.sort(key=lambda b: len(b[1]))
            for A, asg, r, r0 in bad[:200]:
                S.add_clause([-var(t, c) for t, c in asg.items()])
                clauses.append({"A": A, "assign": {str(t): c for t, c in asg.items()}, "rho": r, "rho0": r0})
    print(f"UNSAT after {it} iterations, {len(clauses)} clauses")
    json.dump({"status": "UNSAT", "clauses": clauses}, open(out, "w"))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
