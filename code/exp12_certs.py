"""exp12 (tema-03): exact certificates printed in Section 5.3 (prescribed meshes).
  (1) checkerboard rule: C_1, C_2, C_4 complete and nested, C_2 refines Phi_1; A_5 = [[-2,-2,-1],[1,0,2],[-2,-2,1]]
      with lambda*(C_1) <= 201/100 < 101/50 <= lambda*(C_2); A_6 likewise with 1.42 < 1.43.
  (2) rank-one families: Phi_1 (centrally symmetric) vs the adapted fan Psi_2 on R_2 (does not refine Phi_1):
      lambda* = max I[h](+-v) = 1 versus 7.
  (3) crossing of cone{(-1,-1,-1),(-1,0,1)} and cone{(-1,-1,0),(-1,0,-1)} at d = (-3,-2,-1):
      max_k I_Sigma[h_k](d)/h_k(d) > 1 for Sigma = Phi_1, Phi_2, Phi_4 and the checkerboard fans.
usage: exp12_certs.py OUTDIR
"""
import sys, os, json
from fractions import Fraction as Fr
import numpy as np
from exp11_fans import freud, refines, stellar, prim
from exp11_adapted import adapted_fan
from exp12_certify import solve_exact, cw
from exp12_checker import checker
from exp12_rankone import edge_polytope, h, interp

def rows(F, A):
    return {k: r for k, r in enumerate(F.lift(A, exact=True)) if r}

def main(outdir):
    os.makedirs(outdir, exist_ok=True)
    C1, C2, C4, P1 = checker(1), checker(2), checker(4), freud(1)
    geo = {"C1": C1.check_complete()[0], "C2": C2.check_complete()[0], "C4": C4.check_complete()[0],
           "C2>C1": refines(C2, C1)[0], "C4>C2": refines(C4, C2)[0], "C2>Phi1": refines(C2, P1)[0],
           "C4>Phi2": refines(C4, freud(2))[0]}
    print(geo, flush=True)
    out = {"geometry": geo, "checker": []}
    for A, a, b in (([[-2, -2, -1], [1, 0, 2], [-2, -2, 1]], Fr(201, 100), Fr(101, 50)),
                    ([[-2, -2, -1], [2, 1, 2], [0, 1, 0]], Fr(142, 100), Fr(143, 100))):
        y = solve_exact(rows(C1, A), len(C1.rays), a)
        mu = cw(rows(C2, A), len(C2.rays), b)
        ok = y is not None and min(y) > 0 and mu is not None
        print(A, "certified", ok, a, b, flush=True)
        out["checker"].append({"A": A, "a": str(a), "b": str(b), "y": [str(v) for v in y],
                               "mu": [str(v) for v in mu] if mu else None, "ok": ok})
    # (2) rank-one families, nesting
    R1 = P1.rays
    yB = [Fr(25 * abs(r[0] + r[2])) if r[0] + r[2] != 0 else (Fr(5) if r[0] != 0 else Fr(2)) for r in R1]
    Psi, _, _ = adapted_fan(P1, yB)
    Psi2 = Psi
    for r in freud(2).rays:
        Psi2 = stellar(Psi2, r)
    p, q = (1, 0, -1), (1, 0, 0)
    keys = edge_polytope(R1, p, q)
    v = (Fr(1), Fr(0), Fr(-2, 3))
    v = tuple(x / h(keys, v) for x in v)
    mv = tuple(-x for x in v)
    vals = {"Phi_1": [str(interp(P1, keys, v)), str(interp(P1, keys, mv))],
            "Psi_2": [str(interp(Psi2, keys, v)), str(interp(Psi2, keys, mv))],
            "Phi_1 centrally symmetric": sorted(tuple(sorted(tuple(-x for x in P1.rays[i]) for i in c)) for c in P1.cones)
                                          == sorted(tuple(sorted(P1.rays[i] for i in c)) for c in P1.cones),
            "Psi_2 refines Phi_1": refines(Psi2, P1)[0]}
    print("rank-one nesting:", vals, flush=True)
    out["nesting"] = {"edge": [p, q], "v": [str(x) for x in v], "facets": [[str(x) for x in k] for k in keys], **vals}
    # (3) crossing at d = (-3,-2,-1)
    a_, b_, c_, d_ = (-1, -1, -1), (-1, 0, 1), (-1, -1, 0), (-1, 0, -1)
    d = (-3, -2, -1)
    assert tuple(2 * x + y for x, y in zip(a_, b_)) == d and tuple(2 * x + y for x, y in zip(c_, d_)) == d
    cr = {}
    for name, F in (("Phi_1", P1), ("Phi_2", freud(2)), ("Phi_4", freud(4)), ("C_2", C2), ("C_4", C4)):
        vk = []
        for (s, t) in ((a_, b_), (c_, d_)):
            kk = edge_polytope(R1, s, t)
            vk.append(interp(F, kk, d) / h(kk, d))
        cr[name] = [str(x) for x in vk]
    print("crossing:", {k: [float(Fr(x)) for x in v] for k, v in cr.items()}, flush=True)
    out["crossing"] = {"d": d, "values": cr}
    json.dump(out, open(os.path.join(outdir, "exp12_certs.json"), "w"), default=str)

if __name__ == "__main__":
    main(sys.argv[1])
