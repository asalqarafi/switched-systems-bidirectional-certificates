"""exp12 (prescribed meshes): the checkerboard diagonal rule C_K on exactly the rays R_K (n = 3).

On each facet, the grid cell with lower corner (b0, b1) (facet coordinates scaled by K, b in [-K, K-1])
is split by the diagonal through its lower corner if b0 + b1 is even and by the other diagonal if odd.
C_{2K} refines every cell-diagonal triangulation at mesh K, in particular C_K and Phi_K (checked exactly).
Exhaustive test over the 19 683 matrices {-1,0,1}^{3x3} along C_1 -> C_2 -> C_4 (single matrix:
lambda* = rho of the lift); increases are certified in exact arithmetic (coarse primal y, fine dual mu).
usage: exp12_checker.py OUT.json [workers]
"""
import sys, json, itertools, time
from fractions import Fraction as Fr
import numpy as np
from multiprocessing import Pool
from exp11_fans import GFan, freud, refines
from exp12_certify import solve_exact, cw

def checker(K):
    rays, cones, idx = [], [], {}
    def rid(p):
        if p not in idx:
            idx[p] = len(rays); rays.append(p)
        return idx[p]
    for p in itertools.product(range(-K, K + 1), repeat=3):
        if max(map(abs, p)) == K:
            rid(p)
    for j in range(3):
        for sg in (1, -1):
            fr = [k for k in range(3) if k != j]
            def pt(u, v):
                q = [0, 0, 0]; q[j] = sg * K; q[fr[0]] = u; q[fr[1]] = v
                return rid(tuple(q))
            for b0, b1 in itertools.product(range(-K, K), repeat=2):
                c00, c10, c01, c11 = pt(b0, b1), pt(b0 + 1, b1), pt(b0, b1 + 1), pt(b0 + 1, b1 + 1)
                if (b0 + b1) % 2 == 0:
                    cones += [(c00, c10, c11), (c00, c01, c11)]
                else:
                    cones += [(c00, c10, c01), (c10, c11, c01)]
    return GFan(rays, cones, f"C_{K}")

FANS = None
def init():
    global FANS
    FANS = {K: checker(K) for K in (1, 2, 4)}

def rho(M):
    return float(max(abs(np.linalg.eigvals(M))))

def run(A):
    return A, [rho(FANS[K].lift(A)) for K in (1, 2, 4)]

def exact_rows(F, A):
    return {k: row for k, row in enumerate(F.lift(A, exact=True)) if row}

def certify(A, Kc, Kf, rc, rf):
    gap = rf - rc
    a = Fr(rc + gap / 3).limit_denominator(10**6)
    b = Fr(rf - gap / 3).limit_denominator(10**6)
    Fc, Ff = FANS[Kc], FANS[Kf]
    y = solve_exact(exact_rows(Fc, A), len(Fc.rays), a)
    mu = cw(exact_rows(Ff, A), len(Ff.rays), b)
    ok = y is not None and min(y) > 0 and mu is not None and a < b
    return {"A": A, "coarse": f"C_{Kc}", "fine": f"C_{Kf}", "a": str(a), "b": str(b), "ok": ok,
            "y": [str(v) for v in y] if ok else None, "mu": [str(v) for v in mu] if ok else None}

def main(out, workers=2):
    init()
    info = {}
    for K in (1, 2, 4):
        info[f"C_{K}"] = {"rays": len(FANS[K].rays), "cones": len(FANS[K].cones), "complete": FANS[K].check_complete()}
    info["C_2 refines C_1"] = refines(FANS[2], FANS[1])[0]
    info["C_4 refines C_2"] = refines(FANS[4], FANS[2])[0]
    info["C_2 refines Phi_1"] = refines(FANS[2], freud(1))[0]
    info["C_4 refines Phi_2"] = refines(FANS[4], freud(2))[0]
    print(info, flush=True)
    mats = [np.array(p).reshape(3, 3).tolist() for p in itertools.product((-1, 0, 1), repeat=9)]
    t0 = time.time()
    with Pool(workers, initializer=init) as P:
        res = P.map(run, mats, chunksize=200)
    print(f"evaluated {len(res)} in {time.time()-t0:.0f}s", flush=True)
    inc = {"1->2": [], "2->4": []}
    for A, (r1, r2, r4) in res:
        if r2 > r1 * (1 + 1e-6) + 1e-9:
            inc["1->2"].append((r2 / max(r1, 1e-12), A, r1, r2))
        if r4 > r2 * (1 + 1e-6) + 1e-9:
            inc["2->4"].append((r4 / max(r2, 1e-12), A, r2, r4))
    certs = {}
    for step, (Kc, Kf) in (("1->2", (1, 2)), ("2->4", (2, 4))):
        L = sorted(inc[step], reverse=True)
        print(step, "float increases:", len(L), "largest:", L[:3], flush=True)
        certs[step] = [certify(A, Kc, Kf, rc, rf) for _, A, rc, rf in L[:5]]
        print(step, "certified:", sum(c["ok"] for c in certs[step]), "/", len(certs[step]), flush=True)
    json.dump({"info": info, "counts": {k: len(v) for k, v in inc.items()},
               "increases": {k: [(A, rc, rf) for _, A, rc, rf in v] for k, v in inc.items()},
               "certs": certs}, open(out, "w"), default=str)

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2)
