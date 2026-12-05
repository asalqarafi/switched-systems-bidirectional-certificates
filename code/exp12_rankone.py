"""exp12 (tema-03): rank-one families v phi^T and the obstructions of Section 5.3 (exact).

For a centrally symmetric rational polytope Bp = conv{+-r/y_r} with facet forms S_phi (h = max |phi|)
and a symmetric set S_v of points with h = 1, the family A = {v phi^T} has jsr = 1 and
  lambda*(Sigma; A) = max_{v in S_v} I_Sigma[h](v),   Lambda(R; A) = max_v G_{h|R}(v)   (Lemma rank-one).
Checks:
  (1) closed form against the template LP (float bisection) on several fans;
  (2) nesting is necessary: an edge W of Phi_1 that is not a union of cones of the adapted fan Psi_2
      (rays R_2) gives lambda*(Phi_1; A) = 1 < lambda*(Psi_2; A)   (exact);
  (3) Lambda cannot be realised: the crossing l = (-3,-2,-1) of cone{a,b} and cone{c,d} (rays of R_1)
      gives, for Phi_2 and Phi_4 (and any fan without the ray l), exact values > 1 = Lambda(R_1; A).
"""
import sys, json
from fractions import Fraction as Fr
import numpy as np
from scipy.optimize import linprog
from exp11_fans import GFan, freud, stellar, solve3, prim
from exp11_adapted import hull_faces, adapted_fan, dot

def edge_polytope(R, a, b, M=10):
    """Bp = conv{+-r/y_r}, y = 1 on +-a, +-b and M elsewhere. Returns facet forms (exact)."""
    pts = []
    for r in R:
        y = 1 if r in (a, b, tuple(-x for x in a), tuple(-x for x in b)) else M
        pts.append(tuple(Fr(v, y) for v in r))
    faces = hull_faces(pts)
    keys = list(faces)
    ia, ib = R.index(a), R.index(b)
    both = [k for k in keys if ia in faces[k] and ib in faces[k]]
    assert len(both) == 2 and both[0] != both[1], "segment [a,b] is not an edge with two facets"
    for k in keys:   # symmetric
        assert tuple(-x for x in k) in faces
    return keys

def h(keys, x):
    return max(abs(dot(k, x)) for k in keys)

def interp(F, keys, v):
    co = F.coords(v, exact=True)
    return sum(c * h(keys, F.rays[s]) for s, c in co.items())

def family(keys, vs):
    return [[[v[i] * k[j] for j in range(3)] for i in range(3)] for v in vs for k in keys]

def lp_value(F, As, lo=0.5, hi=4.0, it=40):
    Ms = [F.lift([[float(x) for x in row] for row in A]) for A in As]
    N = len(F.rays)
    def feas(lam):
        Aub = np.vstack([Mi - lam * np.eye(N) for Mi in Ms])
        res = linprog(np.zeros(N), A_ub=Aub, b_ub=np.zeros(len(Aub)), bounds=[(1, None)] * N, method="highs")
        return res.status == 0
    for _ in range(it):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if feas(mid) else (mid, hi)
    return hi

def main(out):
    res = {}
    F1, F2, F4 = freud(1), freud(2), freud(4)
    R1 = F1.rays
    # ---------------- (3) crossing obstruction
    a, b, c, d = (-1, -1, -1), (-1, 0, 1), (-1, -1, 0), (-1, 0, -1)
    l = (-3, -2, -1)
    assert solve3(a, b, (0, 0, 0) if False else tuple(np.cross(a, b)), l)[2] == 0
    rows = []
    for (p, q) in ((a, b), (c, d)):
        keys = edge_polytope(R1, p, q)
        al, be, _ = solve3(p, q, tuple(int(x) for x in np.cross(p, q)), l)
        assert al > 0 and be > 0
        v = tuple(Fr(x) + Fr(1, 100) * y for x, y in zip(l, p))     # relint cone{p,q}, near l
        v = tuple(x / h(keys, v) for x in v)
        vs = [v, tuple(-x for x in v)]
        vals = {name: interp(F, keys, v) for name, F in (("Phi_1", F1), ("Phi_2", F2), ("Phi_4", F4))}
        rows.append({"wall": [p, q], "v": [str(x) for x in v], "h(v)": str(h(keys, v)),
                     "I_Sigma h(v)": {k: str(x) for k, x in vals.items()},
                     "LP lambda* Phi_2 (float)": lp_value(F2, family(keys, vs)),
                     "exact max_v I h(v) Phi_2": float(max(interp(F2, keys, w) for w in vs))})
        print("crossing", p, q, {k: float(x) for k, x in vals.items()}, "LP Phi_2:", rows[-1]["LP lambda* Phi_2 (float)"], flush=True)
    res["crossing"] = {"l": l, "walls": rows}
    # ---------------- (2) nesting is necessary: Phi_1 -> Psi_2
    y = []
    for r in R1:
        s = r[0] + r[2]
        y.append(Fr(25 * abs(s)) if s != 0 else (Fr(5) if r[0] != 0 else Fr(2)))
    Psi, ysharp, yv = adapted_fan(F1, y)
    R2 = [r for r in F2.rays]
    Psi2 = Psi
    for r in R2:
        if prim(r) not in {prim(q) for q in Psi2.rays}:
            Psi2 = stellar(Psi2, r)
    ok, msg = Psi2.check_complete()
    print("Psi_2:", len(Psi2.rays), "rays,", len(Psi2.cones), "cones, complete:", ok, msg, flush=True)
    found = None
    for cone in F1.cones:
        for i, j in ((0, 1), (1, 2), (2, 0)):
            p, q = F1.rays[cone[i]], F1.rays[cone[j]]
            for t in (Fr(1, 3), Fr(2, 3)):
                v = tuple((1 - t) * x + t * y_ for x, y_ in zip(p, q))
                co = Psi2.coords(v, exact=True)
                # is v in a cone of Psi_2 contained in span{p,q}?  -> all support rays in the plane
                nrm = np.cross(p, q)
                if any(np.dot(nrm, Psi2.rays[s]) != 0 for s in co):
                    found = (p, q, v)
                    break
            if found: break
        if found: break
    p, q, v = found
    keys = edge_polytope(R1, p, q)
    v = tuple(x / h(keys, v) for x in v)
    vs = [v, tuple(-x for x in v)]
    I1, I2 = interp(F1, keys, v), interp(Psi2, keys, v)
    I1m, I2m = interp(F1, keys, vs[1]), interp(Psi2, keys, vs[1])
    print("nesting: edge", p, q, "v", v, "I_Phi1 =", I1, I1m, " I_Psi2 =", I2, float(I2), I2m, flush=True)
    res["nesting"] = {"edge": [p, q], "v": [str(x) for x in v], "I_Phi1": [str(I1), str(I1m)],
                      "I_Psi2": [str(I2), str(I2m)],
                      "LP Phi_1": lp_value(F1, family(keys, vs)), "LP Psi_2": lp_value(Psi2, family(keys, vs))}
    print(res["nesting"], flush=True)
    json.dump(res, open(out, "w"), indent=1, default=str)

if __name__ == "__main__":
    main(sys.argv[1])
