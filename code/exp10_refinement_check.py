import sys, itertools
from fractions import Fraction as Fr
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from fanlp import Fan
from certs import exact_lift, verify_primal, verify_dual
A = [[1, 0, 1], [-2, -1, 2], [1, -1, 0]]
F1, F2 = Fan(3, 1), Fan(3, 2)
M1, M2 = exact_lift(F1, [A]), exact_lift(F2, [A])
y = [1593, 1032, 292, 1631, 1160, 788, 1884, 1566, 1283, 171, 100, 1048, 662, 662, 1048, 100, 171, 1283, 1566, 1884, 788, 1160, 1631, 292, 1032, 1593]
rays = sorted(F1.rays); yv = [None] * 26
for r, v in zip(rays, y): yv[F1.index[r]] = Fr(v)
print('M-01 primal Phi_1 at 1713/1000:', verify_primal(M1, yv, Fr(1713, 1000)))
ok, worst = verify_primal(M1, yv, Fr(10**6)); print('   max ratio of proposed y:', worst, float(worst))
mu = {(-1,0,2):4948,(0,-2,-1):8491,(0,-2,2):32965,(0,0,2):7995,(0,2,-1):2369,(1,-2,0):27439,(1,-2,1):10164,(1,-2,2):100643,(1,-1,2):17770,(1,0,2):36167,(1,1,2):5923,(1,2,0):12202,(1,2,1):97070,(2,-2,-1):56568,(2,-2,0):15246,(2,-2,1):34624,(2,-2,2):33839,(2,-1,0):116135,(2,-1,1):28483,(2,-1,2):45081,(2,0,0):1726,(2,0,1):97753,(2,0,2):28476,(2,1,0):13990,(2,1,1):10538,(2,1,2):65711,(2,2,1):20893,(2,2,2):66789}
mv = [Fr(0)] * len(F2.rays)
for r, v in mu.items(): mv[F2.index[r]] = Fr(v)
print('M-01 dual Phi_2 at 343/200:', verify_dual(M2, [mv], Fr(343, 200)))
import numpy as np
for K, F in ((1, F1), (2, F2)):
    print('   float lam*(Phi_%d) = rho(M) =' % K, max(abs(np.linalg.eigvals(F.lift(np.array(A, float))))))
# M-03: Phi_K2 refines Phi_K: every fine simplex (found as the support of the barycentre of a fine simplex) lies in one coarse simplex
def simplices(F):
    n, K = F.n, F.K; S = set()
    for j in range(n):
        for sgn in (1, -1):
            free = [k for k in range(n) if k != j]
            for base in itertools.product(range(-K, K), repeat=n - 1):
                for perm in itertools.permutations(range(n - 1)):
                    cur = list(base); verts = []
                    for l in range(n):
                        v = [0] * n; v[j] = sgn * K
                        for a, k in enumerate(free): v[k] = cur[a]
                        verts.append(tuple(v))
                        if l < n - 1: cur[perm[l]] += 1
                    S.add(tuple(sorted(verts)))
    return S
for n, K, K2 in ((2, 1, 2), (2, 2, 6), (3, 1, 2), (3, 1, 3), (3, 2, 4), (3, 2, 6), (4, 1, 2)):
    Fc, Ff = Fan(n, K), Fan(n, K2); bad = 0; S = simplices(Ff)
    for sp in S:
        # every vertex of the fine simplex must have its coarse barycentric support inside one common coarse simplex:
        bary = [Fr(sum(v[k] for v in sp), n * K2) for k in range(n)]
        sup_c = set(Fc.conic_coords(bary, exact=True))      # coarse simplex (face) carrying the barycentre
        cs = [Fc.rays[s] for s in sup_c]
        # each fine vertex must be a nonnegative combination of the rays in sup_c: solve via exact coords in that simplex
        import sympy as sp_
        Mx = sp_.Matrix([[sp_.Rational(c[k], K) for c in cs] for k in range(n)])
        for v in sp:
            sol = Mx.solve(sp_.Matrix([sp_.Rational(x, K2) for x in v])) if len(cs) == n else None
            if sol is None or any(c < 0 for c in sol): bad += 1
    print('M-03 n=%d K=%d K2=%d: fine simplices %d, not contained in a coarse simplex: %d' % (n, K, K2, len(S), bad))
