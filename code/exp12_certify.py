"""exp12 (tema-03): exact certification of the clauses found by exp12_sat_all.py and re-check of
UNSAT with two independent SAT solvers.

A clause is (A, literals): literals ('x', T) say that triangle T is a cone of Sigma_1, ('c', T, k) that
its refinement in Sigma_2 is choice k.  Together they determine the lifts M1 = M^{Sigma_1}(A) and
M2 = M^{Sigma_2}(A) completely (every row r with A r != 0 is located in a listed triangle).  The clause
is certified by rationals a < b with
   y = (I - M1/a)^{-1} 1 > 0          =>  M1 y = a (y - 1) <= a y,  so rho(M1) <= a  (lambda* <= a),
   mu >= 0, mu != 0, M2^T mu >= b mu  =>  rho(M2) >= b               (Collatz-Wielandt, Thm spectral).
usage: exp12_certify.py SAT_OUT.json CERT_OUT.json
"""
import sys, json, itertools
from fractions import Fraction as Fr
import numpy as np
from pysat.solvers import Cadical153, Glucose4
from exp11_fans import solve3
import exp12_sat_all as E

def exact_lift(A, rays, tris_for_row, level, choice):
    """Rows: dict row -> {col: Fraction}."""
    idx = E.R1I if level == 1 else E.R2I
    rows = {}
    Ae = [[Fr(v) for v in r] for r in A]
    for r in rays:
        p = tuple(sum(Ae[i][j] * r[j] for j in range(3)) for i in range(3))
        if all(v == 0 for v in p):
            continue
        ok = False
        for T in tris_for_row:
            tri = E.TRIS[T]
            c = solve3(*tri, p)
            if min(c) < 0:
                continue
            if level == 1:
                rows[idx[r]] = {idx[tri[l]]: c[l] for l in range(3) if c[l] != 0}
            else:
                k = choice.get(T, 0)
                for st in E.SUB[T][k]:
                    cc = solve3(*st, p)
                    if min(cc) >= 0:
                        rows[idx[r]] = {idx[st[l]]: cc[l] for l in range(3) if cc[l] != 0}
                        break
                else:
                    raise ValueError("not located in refinement")
            ok = True
            break
        if not ok:
            raise ValueError("row not determined by the clause")
    return rows

def solve_exact(Mrows, N, a):
    """y = (I - M/a)^{-1} 1 by exact Gauss elimination."""
    M = [[Fr(0)] * N for _ in range(N)]
    for k, d in Mrows.items():
        for s, v in d.items():
            M[k][s] += v
    Aug = [[(Fr(1) if i == j else Fr(0)) - M[i][j] / a for j in range(N)] + [Fr(1)] for i in range(N)]
    for c in range(N):
        p = next((r for r in range(c, N) if Aug[r][c] != 0), None)
        if p is None:
            return None
        Aug[c], Aug[p] = Aug[p], Aug[c]
        piv = Aug[c][c]
        Aug[c] = [x / piv for x in Aug[c]]
        for r in range(N):
            if r != c and Aug[r][c] != 0:
                f = Aug[r][c]
                Aug[r] = [x - f * y for x, y in zip(Aug[r], Aug[c])]
    return [Aug[i][N] for i in range(N)]

def cw(Mrows, N, b):
    M = np.zeros((N, N))
    for k, d in Mrows.items():
        for s, v in d.items():
            M[k, s] += float(v)
    w, V = np.linalg.eig(M.T)
    k = int(np.argmax(w.real))
    v = np.abs(V[:, k].real); v[v < 1e-13 * v.max()] = 0
    for den in (10**8, 10**12, 10**16):
        mu = [Fr(int(round(x / v.max() * den)), den) for x in v]
        Mt = [Fr(0)] * N
        for k2, d in Mrows.items():
            if mu[k2]:
                for s, c in d.items():
                    Mt[s] += c * mu[k2]
        if any(mu) and all(Mt[i] >= b * mu[i] for i in range(N)):
            return mu
    return None

def main(inp, out):
    E.init()
    D = json.load(open(inp))
    res, okcl = [], []
    for cl in D["clauses"]:
        A = cl["A"]
        lits = [tuple(l) for l in cl["lits"]]
        Ts = [l[1] for l in lits if l[0] == "x"]
        choice = {l[1]: l[2] for l in lits if l[0] == "c"}
        M1 = exact_lift(A, E.R1, Ts, 1, choice)
        M2 = exact_lift(A, E.R2, Ts, 2, choice)
        r1, r2 = cl["rho1"], cl["rho2"]
        gap = r2 - r1
        a = Fr(r1 + gap / 3).limit_denominator(10**6)
        b = Fr(r2 - gap / 3).limit_denominator(10**6)
        if not (a < b):
            res.append({"ok": False, "why": "gap"}); continue
        y = solve_exact(M1, 26, a)
        if y is None or min(y) <= 0:
            res.append({"ok": False, "why": "upper"}); continue
        mu = cw(M2, 98, b)
        if mu is None:
            res.append({"ok": False, "why": "lower"}); continue
        res.append({"ok": True, "A": A, "a": str(a), "b": str(b),
                    "y": [str(v) for v in y], "mu": {str(i): str(v) for i, v in enumerate(mu) if v}})
        okcl.append(cl)
    print(f"clauses: {len(D['clauses'])}, certified exactly: {len(okcl)}", flush=True)
    # UNSAT re-check with the certified clauses only, two solvers
    xvar, cvar = D["xvar"], D["cvar"]
    verdict = {}
    for name, Solver in (("cadical", Cadical153), ("glucose", Glucose4)):
        S = Solver()
        for c in D["base"]:
            S.add_clause(c)
        for cl in okcl:
            S.add_clause([-(xvar[l[1]] if l[0] == "x" else cvar[l[1]][l[2]]) for l in cl["lits"]])
        verdict[name] = "SAT" if S.solve() else "UNSAT"
    print("re-check with certified clauses only:", verdict, flush=True)
    json.dump({"verdict": verdict, "n_clauses": len(D["clauses"]), "n_certified": len(okcl),
               "certificates": res}, open(out, "w"))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
