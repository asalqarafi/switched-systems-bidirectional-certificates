"""exp12 (prescribed meshes): single matrices with entries in {-2,...,2} along the checkerboard step C_1 -> C_2
(and, for the flagged ones, C_2 -> C_4).  Float screening (relative increase > 1e-4), exact certification of
every flagged increase (coarse primal y = (I - M/a)^{-1} 1 > 0, fine Collatz-Wielandt mu).
usage: exp12_checker2.py OUT.json WORKERS SHARD NSHARDS
"""
import sys, json, itertools, time
import numpy as np
from multiprocessing import Pool
import exp12_checker as C

def run(A):
    r1 = C.rho(C.FANS[1].lift(A))
    r2 = C.rho(C.FANS[2].lift(A))
    return (A, r1, r2) if r2 > r1 * (1 + 1e-4) + 1e-9 else None

def gen(shard, nsh):
    for k, p in enumerate(itertools.product(range(-2, 3), repeat=9)):
        if k % nsh == shard:
            A = np.array(p).reshape(3, 3)
            if np.linalg.matrix_rank(A) >= 2 and np.abs(A).max() == 2:
                yield A.tolist()

def main(out, workers, shard, nsh):
    C.init()
    t0 = time.time()
    flagged = []
    n = 0
    with Pool(workers, initializer=C.init) as P:
        for r in P.imap_unordered(run, gen(shard, nsh), chunksize=500):
            n += 1
            if r:
                flagged.append(r)
                print("flag", r, flush=True)
            if n % 100000 == 0:
                print(f"{n} done, {len(flagged)} flagged, {time.time()-t0:.0f}s", flush=True)
    print(f"total {n}, flagged {len(flagged)}", flush=True)
    flagged.sort(key=lambda t: -t[2] / max(t[1], 1e-12))
    certs = [C.certify(A, 1, 2, r1, r2) for A, r1, r2 in flagged[:20]]
    print("certified:", sum(c["ok"] for c in certs), "/", len(certs), flush=True)
    json.dump({"n": n, "flagged": flagged, "certs": certs}, open(out, "w"), default=str)

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
