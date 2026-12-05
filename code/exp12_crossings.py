"""exp12 (tema-03): crossings of 2-cones spanned by rays of R_K (n = 3), exact integer arithmetic.

For rays a,b,c,d of R_K (integer vectors, max-norm K), with a,b and c,d linearly independent and
span{a,b} != span{c,d}, the line span{a,b} & span{c,d} has direction l = (a x b) x (c x d).
We record the crossings where +l or -l lies in the relative interior of both cone{a,b} and cone{c,d},
and report the max-norms of the primitive directions (l lies in R_M iff ||l_prim||_inf divides M).
"""
import itertools, sys, json
from math import gcd
from collections import Counter

def rays(K, n=3):
    return [p for p in itertools.product(range(-K, K + 1), repeat=n) if max(map(abs, p)) == K]

def cross(u, v):
    return (u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])

def prim(v):
    g = 0
    for x in v: g = gcd(g, abs(x))
    return tuple(x // g for x in v)

def in_relint2(l, a, b):
    """l = alpha a + beta b with alpha, beta > 0 (l assumed in span{a,b})."""
    n = cross(a, b)
    # alpha = (l x b).n / |n|^2, beta = (a x l).n / |n|^2 ; signs suffice
    al = sum(x*y for x, y in zip(cross(l, b), n))
    be = sum(x*y for x, y in zip(cross(a, l), n))
    return al > 0 and be > 0

def main(K):
    R = [prim(r) for r in rays(K)]
    R = sorted(set(R))
    dirs = set(R)
    pairs = [(a, b) for a, b in itertools.combinations(R, 2) if cross(a, b) != (0, 0, 0)]
    planes = {}
    for a, b in pairs:
        planes.setdefault(prim(cross(a, b)) if prim(cross(a, b)) > prim(tuple(-x for x in cross(a, b))) else prim(tuple(-x for x in cross(a, b))), []).append((a, b))
    keys = list(planes)
    out = {}
    for i, j in itertools.combinations(range(len(keys)), 2):
        l0 = cross(keys[i], keys[j])
        if l0 == (0, 0, 0):
            continue
        for l in (prim(l0), prim(tuple(-x for x in l0))):
            if l in dirs or l in out:
                continue
            w1 = next(((a, b) for a, b in planes[keys[i]] if in_relint2(l, a, b)), None)
            if w1 is None: continue
            w2 = next(((c, d) for c, d in planes[keys[j]] if in_relint2(l, c, d)), None)
            if w2 is None: continue
            out[l] = (w1, w2)
    norms = Counter(max(map(abs, l)) for l in out)
    print(f"K={K}: |R_K|={len(R)} directions, crossing directions not in R_K: {len(out)}")
    print("max-norms of primitive crossing directions:", dict(sorted(norms.items())))
    odd = {l: w for l, w in out.items() if max(map(abs, l)) & (max(map(abs, l)) - 1)}
    print("crossings with max-norm not a power of 2:", len(odd))
    ex = sorted(odd.items(), key=lambda t: (max(map(abs, t[0])), t[0]))[:5]
    for l, (w1, w2) in ex:
        print("  l =", l, " in relint cone", w1, " and relint cone", w2)
    return out

if __name__ == "__main__":
    res = {}
    for K in map(int, sys.argv[1:]):
        o = main(K)
        res[K] = {str(l): [list(map(list, w)) for w in ws] for l, ws in o.items()}
    json.dump(res, open("crossings.json", "w"))
