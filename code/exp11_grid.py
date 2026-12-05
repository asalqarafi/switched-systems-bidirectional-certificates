"""exp11: grid-restricted universal refinement (n = 3).

Cells of the arrangement H(R_1) (R_1 = rays of Phi_1) are convex polygons on the cube
facets with vertices in the grid of mesh 1/K2 (K2 = lcm of the inf-norms of the primitive
arrangement vertices = 30).  Each cell is triangulated using exactly the grid points of
R_{K2} that lie in it (corner fan, then stellar insertion of every other grid point of the
closed cell).  The result is a complete simplicial fan with ray set exactly R_{K2}, refining
H(R_1) and hence Phi_1.  For B and the 6/5 certificate y on Phi_1, z = G_y must satisfy
M z <= (6/5) z (exact check).

usage: exp11_grid.py OUT.json
"""
import sys, json, time, itertools
from fractions import Fraction as Fr
from math import lcm
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from exp11_fans import GFan, freud, refines, prim, solve3, det3
from exp11_universal import planes_of, cut
from exp11_adapted import face_fan_gauge, verify, cross, dot


def cells_of_H(F):
    H = planes_of([prim(r) for r in F.rays])
    cells = [[prim(F.rays[i]) for i in c] for c in F.cones]
    for h in H:
        new = []
        for cell in cells:
            new.extend(cut(cell, h))
        cells = new
    return H, cells


def triangulate_cell(cell, gridpts):
    """cell: cyclic list of primitive corner vectors (convex cone); gridpts: primitive
    vectors of grid rays in the closed cell (corners included).  Returns triangles."""
    pts = list(dict.fromkeys(cell))
    tris = [(pts[0], pts[i], pts[i + 1]) for i in range(1, len(pts) - 1)]
    for p in gridpts:
        if p in pts:
            continue
        pe = [Fr(v) for v in p]
        new = []
        hit = False
        for t in tris:
            co = solve3(t[0], t[1], t[2], pe)
            if min(co) >= 0:
                hit = True
                for l in range(3):
                    if co[l] > 0:
                        u = list(t)
                        u[l] = p
                        new.append(tuple(u))
            else:
                new.append(t)
        assert hit, "grid point not in cell"
        pts.append(p)
        tris = new
    return tris


def build_grid_fan(out):
    F1 = freud(1)
    H, cells = cells_of_H(F1)
    V = {v for c in cells for v in c}
    K2 = 1
    for v in V:
        K2 = lcm(K2, max(abs(x) for x in v))
    out.update({'planes': len(H), 'cells': len(cells), 'arrangement_vertices': len(V), 'K2': K2})
    print(out, flush=True)
    FK = freud(K2)              # only for its ray set R_{K2}
    grid = [prim(r) for r in FK.rays]
    G = np.array(grid, float)
    tris = []
    for cell in cells:
        # orientation of the cell (counter-clockwise seen from outside)
        c0 = cell
        if det3(c0[0], c0[1], c0[2]) < 0:
            c0 = c0[::-1]
        # candidate grid points: inside all edge half-spaces (float prefilter, exact check)
        nrm = [cross(c0[i], c0[(i + 1) % len(c0)]) for i in range(len(c0))]
        Nf = np.array(nrm, float)
        cand = np.where((G @ Nf.T).min(axis=1) >= -1e-9)[0]
        inside = [grid[k] for k in cand if all(dot(nv, grid[k]) >= 0 for nv in nrm)]
        tris.extend(triangulate_cell(list(c0), inside))
    rays = sorted({p for t in tris for p in t})
    idx = {p: i for i, p in enumerate(rays)}
    U = GFan(rays, [tuple(idx[p] for p in t) for t in tris], f"grid{K2}")
    return F1, U, K2, grid


if __name__ == '__main__':
    t0 = time.time()
    out = {}
    F1, U, K2, grid = build_grid_fan(out)
    ok, msg = U.check_complete()
    out['rays'] = len(U.rays)
    out['cones'] = len(U.cones)
    out['complete'] = msg
    out['ray_set_equals_R_K2'] = set(U.rays) == set(grid)
    out['refines_Phi1'] = refines(U, F1)[0]
    print(out, time.time() - t0, flush=True)
    B = [[-1, 0, -1], [-1, 0, 2], [2, 0, 2]]
    y = []
    for r in F1.rays:
        s = r[0] + r[2]
        y.append(Fr(25 * abs(s)) if s != 0 else (Fr(5) if r[0] != 0 else Fr(2)))
    Gy, _ = face_fan_gauge(F1, y)
    z = [Gy(r) for r in U.rays]
    okB, w = verify(U, z, Fr(6, 5), B)
    out['B_rate_6_5'] = okB
    out['B_max_ratio'] = str(w)
    out['sec'] = time.time() - t0
    json.dump(out, open(sys.argv[1], 'w'), indent=1)
    print(out)
