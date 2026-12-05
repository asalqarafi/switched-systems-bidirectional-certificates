"""rho_quad (SDP bisection, numerical) for all unordered pairs of 2x2 matrices with entries in {-1,0,1}.
Usage: exp08_quad_all2x2.py SHARD NSHARDS OUT.jsonl"""
import sys, json, itertools, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from quad import rho_quad
shard, nsh, outp = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
mats = [np.array(v, float).reshape(2, 2) for v in itertools.product((-1, 0, 1), repeat=4)]
pairs = [(i, j) for i in range(81) for j in range(i + 1, 81)]
with open(outp, "w") as fo:
    for idx, (i, j) in enumerate(pairs):
        if idx % nsh != shard: continue
        A, B = mats[i], mats[j]
        if not (A.any() or B.any()): q = 0.0
        else:
            try: q = rho_quad([A, B], tol=1e-7)
            except Exception as e: q = None
        fo.write(json.dumps({"i": i, "j": j, "rq": q}) + "\n"); fo.flush()
