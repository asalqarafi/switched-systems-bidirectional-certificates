"""exp12 (tema-03): the step K = 1 -> 2 in n = 3 for ALL fans on R_1.

Every fan with ray set R_1 is a unimodular triangulation of the 3x3 grid of each facet (exp12_r1cones:
the 192 empty cones all lie in facet cones), 64 per facet.  By the nesting proposition, a fan on R_2
that is monotone with respect to Sigma_1 for every family refines Sigma_1, i.e. triangulates each of the
48 triangles of Sigma_1 by one of the 4 triangulations of its 6 points of R_2.

SAT variables: f[F][t] (facet F uses its triangulation t), c[T][k] (triangle T, if present, uses
refinement k).  For a single matrix A and a model, the lifts on Sigma_1 and Sigma_2 are determined by the
triangles T that contain the images A r (r in R_1 resp. R_2) and by the refinement choices of the
triangles that contain an image A r (r in R_2) in their interior.  If rho(Sigma_2; A) > rho(Sigma_1; A),
the clause 'not (those triangles present with those choices)' is added.  Loop to UNSAT or survivor.
Float arithmetic for the search; clauses are certified exactly afterwards (exp12_certify.py).

usage: exp12_sat_all.py MATRIXSET OUT.json [phi1]   (phi1: fix Sigma_1 = Phi_1)
"""
import sys, json, itertools, time
import numpy as np
from multiprocessing import Pool, Process, Queue
from pysat.solvers import Cadical153
from exp11_fans import freud

R1 = [p for p in itertools.product((-1, 0, 1), repeat=3) if max(map(abs, p)) == 1]

def facets():
    out = []
    for j in range(3):
        for s in (1, -1):
            pts = [p for p in R1 if p[j] == s]
            out.append((j, s, pts))
    return out

def area2(a, b, c, fr):
    u = [b[i] - a[i] for i in fr]; v = [c[i] - a[i] for i in fr]
    return u[0] * v[1] - u[1] * v[0]

def triangulations():
    """Per facet: list of 64 triangulations, each a tuple of 8 triangles (point triples)."""
    allF = []
    for j, s, pts in facets():
        fr = [k for k in range(3) if k != j]
        tris = []
        for a, b, c in itertools.combinations(pts, 3):
            A = area2(a, b, c, fr)
            if abs(A) != 1:
                continue
            # empty (unimodular: no other lattice point inside or on edges)
            tris.append((a, b, c))
        def inside_open_overlap(t1, t2):
            # interiors overlap iff some point strictly inside both: test centroid-of-subdivision points
            # (lattice triangles of area 1/2 on a 2x2 grid: overlap iff they share a point of the
            # half-integer grid / 6 strictly inside both). Exact test on the 1/6-grid.
            def strictly_in(t, q):
                a, b, c = t
                sgn = area2(a, b, c, fr)
                return all(sgn * area2(x, y, q, fr) > 0 for x, y in ((a, b), (b, c), (c, a)))
            grid = [tuple(v / 6 if k in fr else s for k, v in enumerate(q)) for q in []]
            return any(strictly_in(t1, q) and strictly_in(t2, q) for q in GRID[(j, s)])
        GRID[(j, s)] = []
        for u in range(-6, 7):
            for w in range(-6, 7):
                q = [0, 0, 0]; q[j] = s; q[fr[0]] = u / 6; q[fr[1]] = w / 6
                GRID[(j, s)].append(tuple(q))
        ov = [[i != k and inside_open_overlap(tris[i], tris[k]) for k in range(len(tris))] for i in range(len(tris))]
        res = []
        def rec(chosen, start):
            if len(chosen) == 8:
                res.append(tuple(tris[i] for i in chosen)); return
            for i in range(start, len(tris)):
                if not any(ov[i][k] for k in chosen):
                    rec(chosen + [i], i + 1)
        rec([], 0)
        allF.append(res)
    return allF

GRID = {}

def mid(u, v):
    return tuple((a + b) for a, b in zip(u, v))          # scale 2: midpoint of u,v (rays at scale 1)

def sub_choices(T):
    A, B, C = (tuple(2 * x for x in p) for p in T)
    m = lambda u, v: tuple((a + b) // 2 for a, b in zip(u, v))
    mAB, mBC, mCA = m(A, B), m(B, C), m(C, A)
    out = [[(A, mAB, mCA), (B, mBC, mAB), (C, mCA, mBC), (mAB, mBC, mCA)]]
    for (X, Y, Z) in ((A, B, C), (B, C, A), (C, A, B)):
        mm, mYZ, mZX = m(X, Y), m(Y, Z), m(Z, X)
        out.append([(mm, Y, mYZ), (mm, mYZ, Z), (mm, Z, mZX), (mm, mZX, X)])
    return out

TRIS = None; TRI_ID = None; SUB = None; R2 = None; R2I = None; INV1 = None; INVS = None

def init():
    global TRIS, TRI_ID, SUB, R2, R2I, INV1, INVS, FTRI
    FTRI = triangulations()
    TRIS = sorted({t for F in FTRI for tri in F for t in [tuple(sorted(x)) for x in tri]})
    TRI_ID = {t: i for i, t in enumerate(TRIS)}
    R2 = [p for p in itertools.product(range(-2, 3), repeat=3) if max(map(abs, p)) == 2]
    R2I = {r: i for i, r in enumerate(R2)}
    INV1 = np.array([np.linalg.inv(np.array(t, float).T) for t in TRIS])
    SUB = [sub_choices(t) for t in TRIS]
    INVS = np.array([[[np.linalg.inv(np.array(st, float).T) for st in ch] for ch in ST] for ST in SUB])   # (T,4,4,3,3)

R1I = {r: i for i, r in enumerate(R1)}

def prep(A):
    """For each ray r of R_1 / R_2: list of (T, coords dict) for triangles T containing A r;
    for R_2 rays in the interior of T: rows per refinement choice."""
    A = np.array(A, float)
    out1, out2 = {}, {}
    for level, rays, idx, scale in ((1, R1, R1I, 1), (2, R2, R2I, 2)):
        for r in rays:
            p = A @ np.array(r, float)
            if not p.any():
                continue
            C = INV1 @ p                                     # (nT, 3)
            mn = C.min(axis=1)
            tol = 1e-9 * max(1.0, abs(p).max())
            hits = np.where(mn >= -tol)[0]
            ent = []
            for T in hits:
                interior = mn[T] > tol
                if level == 1:
                    row = {R1I[TRIS[T][l]]: C[T, l] for l in range(3) if C[T, l] > tol}
                    ent.append((int(T), None, row))
                else:
                    rows = []
                    for k in range(4):
                        CC = INVS[T, k] @ p                  # (4 subtri, 3)
                        st = int(np.argmax(CC.min(axis=1)))
                        rows.append({R2I[SUB[T][k][st][l]]: CC[st, l] for l in range(3) if CC[st, l] > tol})
                    if not interior:                        # on an edge of T: same for all choices
                        rows = [rows[0]] * 4
                    ent.append((int(T), bool(interior), rows))
            (out1 if level == 1 else out2)[idx[r]] = ent
    return out1, out2

def rho_rows(rows, N):
    S = sorted({s for d in rows.values() for s in d})
    if not S:
        return 0.0
    pos = {s: i for i, s in enumerate(S)}
    M = np.zeros((len(S), len(S)))
    for k, d in rows.items():
        if k in pos:
            for s, v in d.items():
                M[pos[k], pos[s]] += v
    return float(max(abs(np.linalg.eigvals(M))))

def evaluate(args):
    A, P1, P2, present, choice = args
    rows1, rows2, lits = {}, {}, set()
    for k, ent in P1.items():
        T, _, row = next(e for e in ent if e[0] in present)
        rows1[k] = row; lits.add(("x", T))
    for k, ent in P2.items():
        T, interior, rows = next(e for e in ent if e[0] in present)
        ch = choice[T]
        rows2[k] = rows[ch]; lits.add(("x", T))
        if interior:
            lits.add(("c", T, ch))
    r1, r2 = rho_rows(rows1, 26), rho_rows(rows2, 98)
    if r2 > r1 * (1 + 1e-6) + 1e-9:
        return (A, sorted(lits), r1, r2)
    return None

def worker(mats, qin, qout):
    init()
    data = [(A,) + prep(A) for A in mats]
    qout.put(("ready", len(data)))
    while True:
        msg = qin.get()
        if msg is None:
            return
        present, choice = msg
        bad = [b for b in (evaluate((A, p1, p2, present, choice)) for A, p1, p2 in data) if b]
        qout.put(("bad", bad))

def main(which, out, fixphi=False, workers=8):
    init()
    nT = len(TRIS)
    print("triangulations per facet:", [len(F) for F in FTRI], "triangles:", nT, flush=True)
    if which == "ternary":
        mats = [np.array(p).reshape(3, 3).tolist() for p in itertools.product((-1, 0, 1), repeat=9)]
    else:
        rng = np.random.default_rng(int(which))
        mats = [rng.integers(-2, 3, (3, 3)).tolist() for _ in range(20000)]
    mats = [A for A in mats if np.linalg.matrix_rank(np.array(A)) >= 2]
    t0 = time.time()
    if len(sys.argv) > 4:
        extra = json.load(open(sys.argv[4]))
        mats = mats + [A for A in extra]
    qouts = [Queue() for _ in range(workers)]
    qins = [Queue() for _ in range(workers)]
    procs = [Process(target=worker, args=(mats[w::workers], qins[w], qouts[w])) for w in range(workers)]
    for p in procs:
        p.start()
    nprep = sum(q.get()[1] for q in qouts)
    print(f"{nprep} matrices prepped in {time.time()-t0:.0f}s", flush=True)
    # variables
    nv = [0]
    def new():
        nv[0] += 1; return nv[0]
    fvar = [[new() for _ in F] for F in FTRI]
    xvar = [new() for _ in range(nT)]
    cvar = [[new() for _ in range(4)] for _ in range(nT)]
    S = Cadical153()
    base = []
    for Fi, F in enumerate(FTRI):
        base.append([fvar[Fi][t] for t in range(len(F))])
        for a, b in itertools.combinations(range(len(F)), 2):
            base.append([-fvar[Fi][a], -fvar[Fi][b]])
    contains = {T: [] for T in range(nT)}
    for Fi, F in enumerate(FTRI):
        for t, tri in enumerate(F):
            for x in tri:
                contains[TRI_ID[tuple(sorted(x))]].append(fvar[Fi][t])
    for T in range(nT):
        base.append([-xvar[T]] + contains[T])
        for f in contains[T]:
            base.append([-f, xvar[T]])
        base.append([-xvar[T]] + cvar[T])
        for a, b in itertools.combinations(range(4), 2):
            base.append([-cvar[T][a], -cvar[T][b]])
    if fixphi:
        F1 = freud(1)
        phi = {tuple(sorted(F1.rays[i] for i in c)) for c in F1.cones}
        for T in range(nT):
            base.append([xvar[T]] if TRIS[T] in phi else [-xvar[T]])
    for c in base:
        S.add_clause(c)
    clauses = []
    it = 0
    if True:
        while S.solve():
            it += 1
            m = set(l for l in S.get_model() if l > 0)
            present = {T for T in range(nT) if xvar[T] in m}
            choice = {T: next((k for k in range(4) if cvar[T][k] in m), 0) for T in range(nT)}
            for q in qins:
                q.put((present, choice))
            bad = [b for q in qouts for b in q.get()[1]]
            print(f"iter {it}: {len(bad)} violating matrices; clauses {len(clauses)} ({time.time()-t0:.0f}s)", flush=True)
            if not bad:
                json.dump({"status": "SAT", "present": sorted(present), "choice": choice, "tris": TRIS,
                           "clauses": clauses, "base": base, "fvar": fvar, "xvar": xvar, "cvar": cvar}, open(out, "w"))
                print("SURVIVOR", flush=True)
                for q in qins: q.put(None)
                return
            bad.sort(key=lambda b: len(b[1]))
            for A, lits, r1, r2 in bad[:300]:
                cl = [-(xvar[l[1]] if l[0] == "x" else cvar[l[1]][l[2]]) for l in lits]
                S.add_clause(cl)
                clauses.append({"A": A, "lits": lits, "rho1": r1, "rho2": r2})
            if it % 50 == 0:
                json.dump({"status": "RUNNING", "clauses": clauses, "tris": TRIS, "base": base, "fvar": fvar, "xvar": xvar, "cvar": cvar}, open(out, "w"))
    for q in qins: q.put(None)
    print(f"UNSAT after {it} iterations, {len(clauses)} clauses ({time.time()-t0:.0f}s)", flush=True)
    json.dump({"status": "UNSAT", "clauses": clauses, "tris": TRIS, "base": base,
               "fvar": fvar, "xvar": xvar, "cvar": cvar}, open(out, "w"))

if __name__ == "__main__":
    import os
    main(sys.argv[1], sys.argv[2], fixphi=len(sys.argv) > 3 and sys.argv[3] == "phi1", workers=int(os.environ.get("WORKERS", "8")))
