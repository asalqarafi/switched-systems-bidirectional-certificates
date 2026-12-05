"""exp12 (tema-03): counterexample-guided search over ALL nested pairs (Sigma_1, Sigma_2), Sigma_1 in F(R_1),
Sigma_2 in F(R_2) refining Sigma_1 (n = 3), with a growing library of single matrices.

Loop: SAT model (pair) -> check the library (persistent workers) -> if a library matrix increases the value,
learn the clause of exp12_sat_all (it fixes every row of both lifts); otherwise scan the matrices with entries
in {-2,...,2} for this pair (stop after a few certified-looking increases), add them to the library, repeat.
Ends with UNSAT (no nested pair survives the library) or with a pair that survives the whole {-2..2} scan.
usage: exp12_cegar.py OUT.json [phi1]
"""
import sys, os, json, itertools, time
import numpy as np
from multiprocessing import Process, Queue
from pysat.solvers import Cadical153
import exp12_sat_all as E
from exp11_fans import GFan, freud

def pair_fans(present, choice):
    c1 = [tuple(E.R1I[p] for p in E.TRIS[T]) for T in present]
    F1 = GFan(E.R1, c1, "S1")
    c2 = [tuple(E.R2I[p] for p in st) for T in present for st in E.SUB[T][choice[T]]]
    F2 = GFan(E.R2, c2, "S2")
    return F1, F2

def rho(M):
    return float(max(abs(np.linalg.eigvals(M))))

def worker(wid, nw, qin, qout):
    E.init()
    data = []
    qout.put(("ready", 0))
    while True:
        msg = qin.get()
        if msg is None:
            return
        kind = msg[0]
        if kind == "add":
            for A in msg[1]:
                data.append((A,) + E.prep(A))
            qout.put(("added", len(data)))
        elif kind == "eval":
            present, choice = msg[1], msg[2]
            bad = [b for b in (E.evaluate((A, p1, p2, present, choice)) for A, p1, p2 in data) if b]
            qout.put(("bad", bad))
        elif kind == "scan":
            present, choice, want = msg[1], msg[2], msg[3]
            F1, F2 = pair_fans(present, choice)
            found = []
            for k, p in enumerate(itertools.product(range(-2, 3), repeat=9)):
                if k % nw != wid:
                    continue
                A = np.array(p).reshape(3, 3)
                if np.abs(A).max() < 2 or np.linalg.matrix_rank(A) < 2:
                    continue
                A = A.tolist()
                r1, r2 = rho(F1.lift(A)), rho(F2.lift(A))
                if r2 > r1 * (1 + 1e-4) + 1e-9:
                    found.append(A)
                    if len(found) >= want:
                        break
            qout.put(("scan", found))

def main(out, fixphi=False, workers=6):
    E.init()
    nT = len(E.TRIS)
    t0 = time.time()
    qins = [Queue() for _ in range(workers)]
    qouts = [Queue() for _ in range(workers)]
    procs = [Process(target=worker, args=(w, workers, qins[w], qouts[w])) for w in range(workers)]
    for p in procs:
        p.start()
    for q in qouts:
        q.get()
    tern = [np.array(p).reshape(3, 3).tolist() for p in itertools.product((-1, 0, 1), repeat=9)]
    tern = [A for A in tern if np.linalg.matrix_rank(np.array(A)) >= 2]
    lib0 = json.load(open(os.path.join(os.path.dirname(out), "lib0.json")))
    library = lib0 + tern
    def add(mats):
        for w in range(workers):
            qins[w].put(("add", mats[w::workers]))
        return sum(q.get()[1] for q in qouts)
    n = add(library)
    print(f"library {n} prepped ({time.time()-t0:.0f}s)", flush=True)
    nv = [0]
    def new():
        nv[0] += 1; return nv[0]
    fvar = [[new() for _ in F] for F in E.FTRI]
    xvar = [new() for _ in range(nT)]
    cvar = [[new() for _ in range(4)] for _ in range(nT)]
    base = []
    for Fi, F in enumerate(E.FTRI):
        base.append([fvar[Fi][t] for t in range(len(F))])
        for a, b in itertools.combinations(range(len(F)), 2):
            base.append([-fvar[Fi][a], -fvar[Fi][b]])
    contains = {T: [] for T in range(nT)}
    for Fi, F in enumerate(E.FTRI):
        for t, tri in enumerate(F):
            for x in tri:
                contains[E.TRI_ID[tuple(sorted(x))]].append(fvar[Fi][t])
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
            base.append([xvar[T]] if E.TRIS[T] in phi else [-xvar[T]])
    S = Cadical153()
    for c in base:
        S.add_clause(c)
    clauses, scans = [], []
    it = 0
    status = "UNSAT"
    def dump(st):
        json.dump({"status": st, "clauses": clauses, "scans": scans, "tris": E.TRIS, "base": base,
                   "fvar": fvar, "xvar": xvar, "cvar": cvar, "library_extra": library[:len(lib0)] + [A for s in scans for A in s["found"]]},
                  open(out, "w"))
    while S.solve():
        it += 1
        m = set(l for l in S.get_model() if l > 0)
        present = sorted(T for T in range(nT) if xvar[T] in m)
        choice = {T: next((k for k in range(4) if cvar[T][k] in m), 0) for T in range(nT)}
        for q in qins:
            q.put(("eval", set(present), choice))
        bad = [b for q in qouts for b in q.get()[1]]
        if not bad:
            print(f"iter {it}: survivor of the library; scanning {{-2..2}} ({time.time()-t0:.0f}s)", flush=True)
            for q in qins:
                q.put(("scan", present, choice, 3))
            found = [A for q in qouts for A in q.get()[1]]
            scans.append({"present": present, "choice": {str(k): v for k, v in choice.items()}, "found": found})
            print(f"   scan found {len(found)} ({time.time()-t0:.0f}s)", flush=True)
            if not found:
                status = "SURVIVOR"
                break
            add(found)
            for q in qins:
                q.put(("eval", set(present), choice))
            bad = [b for q in qouts for b in q.get()[1]]
            if not bad:
                print("   found matrices not confirmed by the 1e-6 test; stopping", flush=True)
                status = "SURVIVOR?"
                break
        bad.sort(key=lambda b: len(b[1]))
        for A, lits, r1, r2 in bad[:300]:
            S.add_clause([-(xvar[l[1]] if l[0] == "x" else cvar[l[1]][l[2]]) for l in lits])
            clauses.append({"A": A, "lits": lits, "rho1": r1, "rho2": r2})
        if it % 20 == 0:
            print(f"iter {it}: clauses {len(clauses)}, scans {len(scans)} ({time.time()-t0:.0f}s)", flush=True)
            dump("RUNNING")
    for q in qins:
        q.put(None)
    print(f"{status} after {it} iterations, {len(clauses)} clauses, {len(scans)} scans ({time.time()-t0:.0f}s)", flush=True)
    dump(status)

if __name__ == "__main__":
    main(sys.argv[1], fixphi=len(sys.argv) > 2 and sys.argv[2] == "phi1", workers=int(os.environ.get("WORKERS", "6")))
