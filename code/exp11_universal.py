"""exp11: universal refinement H(R) (n = 3).

H(R) = central arrangement of all planes span{r_a, r_b} (r_a, r_b non-parallel rays of R).
Sigma' = stellar triangulation (one interior ray per cell) of the common refinement of
H(R) and of a cubical fan Phi_K.  Claim (thm:universal): for every y > 0 on R the gauge
G_y is linear on every cone of H(R); hence for every matrix family and every
lambda > Lambda(R), lambda*(Sigma') <= lambda.

usage: exp11_universal.py K OUT.json
Starts from Sigma = Phi_1 (26 rays), builds Sigma' for Phi_K, checks exactly:
  complete simplicial fan; refines Phi_1, Phi_K and the adapted fan Psi of exp11_adapted;
  for B and y (rate 6/5 on Phi_1): z = G_y on the rays of Sigma' satisfies M z <= (6/5) z;
  and (float) lambda* on Sigma' vs Phi_1 for random integer matrices.
"""
import sys, json, itertools, time
from fractions import Fraction as Fr
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from exp11_fans import GFan, freud, refines, prim
from exp11_adapted import face_fan_gauge, adapted_fan, verify, cross, dot


def planes_of(rays):
    P = set()
    for a, b in itertools.combinations(rays, 2):
        h = cross(a, b)
        if any(h):
            h = prim(h)
            # canonical sign
            for v in h:
                if v != 0:
                    if v < 0:
                        h = tuple(-x for x in h)
                    break
            P.add(h)
    return sorted(P)


def cut(cell, h):
    s = [dot(h, v) for v in cell]
    if all(x >= 0 for x in s) or all(x <= 0 for x in s):
        return [cell]
    pos, neg = [], []
    m = len(cell)
    for i in range(m):
        v, w = cell[i], cell[(i + 1) % m]
        a, b = s[i], s[(i + 1) % m]
        if a >= 0:
            pos.append(v)
        if a <= 0:
            neg.append(v)
        if (a > 0 and b < 0) or (a < 0 and b > 0):
            sg = 1 if a > 0 else -1
            p = prim([sg * (a * w[t] - b * v[t]) for t in range(3)])
            pos.append(p)
            neg.append(p)
    return [pos, neg]


def arrangement_fan(F, planes):
    """Cells of F (its simplicial cones, as cyclic triples) cut by all planes; then each
    cell triangulated from an interior ray (sum of its unit-normalised vertices)."""
    cells = []
    for c in F.cones:
        a, b, cc = (prim(F.rays[i]) for i in c)
        cells.append([a, b, cc])
    for h in planes:
        new = []
        for cell in cells:
            new.extend(cut(cell, h))
        cells = new
    rays, idx, cones = [], {}, []

    def rid(p):
        if p not in idx:
            idx[p] = len(rays)
            rays.append(p)
        return idx[p]
    for cell in cells:
        # drop repeated consecutive vertices
        cl = [v for i, v in enumerate(cell) if v != cell[i - 1]]
        if len(cl) == 3 and True:
            # a triangle may still carry no interior vertex; keep as is
            cones.append(tuple(rid(v) for v in cl))
            continue
        ctr = prim([sum(Fr(v[t], max(abs(x) for x in v)) for v in cl) for t in range(3)])
        ci = rid(ctr)
        for i in range(len(cl)):
            cones.append((ci, rid(cl[i]), rid(cl[(i + 1) % len(cl)])))
    return GFan(rays, cones, "universal"), len(cells)


if __name__ == '__main__':
    K = int(sys.argv[1])
    out = {'K': K}
    t0 = time.time()
    F1, FK = freud(1), freud(K)
    H = planes_of([prim(r) for r in F1.rays])
    # walls of Phi_K: planes through pairs of rays of each cone
    WK = set()
    for c in FK.cones:
        for a, b in itertools.combinations(c, 2):
            h = prim(cross(FK.rays[a], FK.rays[b]))
            for v in h:
                if v != 0:
                    if v < 0:
                        h = tuple(-x for x in h)
                    break
            WK.add(h)
    allp = sorted(set(H) | WK)
    out['planes_H(R1)'] = len(H)
    out['planes_walls_PhiK'] = len(WK)
    out['planes_total'] = len(allp)
    U, ncells = arrangement_fan(FK, allp)
    out['cells'] = ncells
    out['rays'] = len(U.rays)
    out['cones'] = len(U.cones)
    ok, msg = U.check_complete()
    out['complete'] = msg
    out['refines_Phi1'] = refines(U, F1)[0]
    out['refines_PhiK'] = refines(U, FK)[0]
    B = [[-1, 0, -1], [-1, 0, 2], [2, 0, 2]]
    y = []
    for r in F1.rays:
        s = r[0] + r[2]
        y.append(Fr(25 * abs(s)) if s != 0 else (Fr(5) if r[0] != 0 else Fr(2)))
    Psi, _, _ = adapted_fan(F1, y)
    out['refines_adapted_Psi'] = refines(U, Psi)[0]
    G, planesP = face_fan_gauge(F1, y)
    z = [G(r) for r in U.rays]
    okB, w = verify(U, z, Fr(6, 5), B)
    out['B_rate_6_5'] = okB
    out['B_max_ratio'] = str(w)
    out['B_rho_float'] = float(max(abs(np.linalg.eigvals(U.lift(B)))))
    print(out, time.time() - t0, flush=True)
    # random integer matrices: float values on Phi_1 and on U (expect no increase)
    rng = np.random.default_rng(K)
    inc, worst = 0, -1.0
    T = 300
    for it in range(T):
        A = rng.integers(-2, 3, size=(3, 3)).tolist()
        a = float(max(abs(np.linalg.eigvals(F1.lift(A)))))
        b = float(max(abs(np.linalg.eigvals(U.lift(A)))))
        if a > 1e-9:
            worst = max(worst, b / a - 1)
            inc += b > a * (1 + 1e-6)
    out['random_int_matrices'] = T
    out['random_increases_gt_1e-6'] = inc
    out['random_max_rel_change'] = worst
    out['sec'] = time.time() - t0
    json.dump(out, open(sys.argv[2], 'w'), indent=1)
    print(out)
