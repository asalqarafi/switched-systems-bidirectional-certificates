"""F-01: the barycentric location is consistent across facets (exact arithmetic).
For random rational points on faces where two coordinates equal +-1, the computed representation
reproduces the point exactly, has positive coefficients and uses only rays of that common face, so it does
not depend on which of the two facets is used."""
import random, sys
from fractions import Fraction as Fr
from fanlp import Fan
random.seed(3)
bad = tot = 0
for n in (3, 4):
    for K in (1, 2, 3):
        F = Fan(n, K)
        for _ in range(400):
            j, k = random.sample(range(n), 2)
            x = [Fr(random.randint(-K * 6, K * 6), K * 6) for _ in range(n)]
            x[j] = Fr(random.choice((-1, 1))); x[k] = Fr(random.choice((-1, 1)))
            c1 = F.conic_coords(x, exact=True)
            rec = [sum(v * Fr(F.rays[r][i], K) for r, v in c1.items()) for i in range(n)]
            ok = rec == x and all(v > 0 for v in c1.values())
            # all rays used must lie on both facets' common face (coordinates j and k equal to x_j, x_k)
            ok &= all(Fr(F.rays[r][j], K) == x[j] and Fr(F.rays[r][k], K) == x[k] for r in c1)
            tot += 1; bad += (not ok)
print(f"points {tot}, failures {bad}")
