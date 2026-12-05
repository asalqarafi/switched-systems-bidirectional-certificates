"""Adapted fans (exp11): retriangulate the rays along the faces of the polytope
P = conv{r_s / y_s} of a certificate y, then refine by stellar insertion.

Theorem being checked (prop:adapted in the manuscript): if y is feasible at rate lam on
a fan with ray set R, then on the face fan Psi(y) of P (triangulated, all rays of R used)
the values y#_s = G_y(r_s) are feasible at rate lam and their interpolant is the convex
gauge G_y; every stellar refinement Psi' of Psi(y) with values G_y on its rays is again
feasible at rate lam.  Everything below the float hull call is exact (Fraction).

usage: exp11_adapted.py OUT.json
Runs the matrix B of prop:nonmono: certificate on Phi_1 at 6/5 -> adapted fan on the
rays of Phi_1 -> stellar refinement to the rays of Phi_2 (and Phi_4) -> exact check.
"""
import sys, json
from fractions import Fraction as Fr
import numpy as np
from scipy.spatial import ConvexHull
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from exp11_fans import GFan, freud, stellar, det3, solve3, refines, prim


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def hull_faces(pts):
    """Exact facets of conv(pts) (pts: list of Fraction triples, 0 in the interior).
    Returns list of (normal, offset, indices on the face)."""
    H = ConvexHull(np.array([[float(v) for v in p] for p in pts]))
    faces = {}
    for simp in H.simplices:
        a, b, c = (pts[i] for i in simp)
        nrm = cross(sub(b, a), sub(c, a))
        off = dot(nrm, a)
        if off < 0:
            nrm, off = tuple(-v for v in nrm), -off
        assert off > 0
        key = tuple(v / off for v in nrm)              # plane {x: key.x = 1}
        if key in faces:
            continue
        vals = [dot(key, p) for p in pts]
        assert max(vals) == 1, "float hull facet is not a supporting plane"
        faces[key] = [i for i, v in enumerate(vals) if v == 1]
    return faces


def polygon_order(key, idxs, pts):
    """Extreme points of the coplanar set, in cyclic order (exact gift wrapping)."""
    P = {i: pts[i] for i in idxs}

    def orient(i, j, k):        # sign of key . ((pj-pi) x (pk-pi))
        return dot(key, cross(sub(P[j], P[i]), sub(P[k], P[i])))
    start = min(idxs, key=lambda i: tuple(P[i]))
    hull, cur = [], start
    while True:
        hull.append(cur)
        cand = None
        for j in idxs:
            if j == cur:
                continue
            if cand is None:
                cand = j
                continue
            o = orient(cur, cand, j)
            if o < 0 or (o == 0 and dot(sub(P[j], P[cur]), sub(P[j], P[cur])) > dot(sub(P[cand], P[cur]), sub(P[cand], P[cur]))):
                cand = j
        cur = cand
        if cur == start:
            break
        assert len(hull) <= len(idxs)
    return hull


def adapted_fan(F, y):
    """Face fan of P = conv{r_s/y_s}, faces fan-triangulated, then all remaining rays
    of F inserted by stellar subdivision.  Returns (Psi, ysharp)."""
    pts = [tuple(Fr(v) / y[s] for v in r) for s, r in enumerate(F.rays)]
    faces = hull_faces(pts)
    cones = []
    used = set()
    for key, idxs in faces.items():
        poly = polygon_order(key, idxs, pts)
        used.update(poly)
        for t in range(1, len(poly) - 1):
            cones.append((poly[0], poly[t], poly[t + 1]))
    # rays: only polygon vertices first (keep F's ray numbering through a map)
    vert = sorted(used)
    rmap = {s: j for j, s in enumerate(vert)}
    Psi = GFan([F.rays[s] for s in vert], [tuple(rmap[s] for s in c) for c in cones], "adapted")
    yv = {F.rays[s]: y[s] for s in vert}
    for s, r in enumerate(F.rays):
        if s not in rmap:
            Psi = stellar(Psi, r)
    ok, msg = Psi.check_complete()
    assert ok, msg
    ysharp = gauge_values(Psi, yv, Psi.rays)
    return Psi, ysharp, yv


def gauge_values(Psi, yv, rays):
    """G_y at the given rays, evaluated as the interpolant of the vertex values yv on Psi
    (equal to G_y because every cone of Psi lies in a face cone of P)."""
    out = []
    for r in rays:
        if r in yv:
            out.append(yv[r])
            continue
        # locate r in the hull-face cones: use the vertex values only
        co = Psi.coords(r, exact=True)
        out.append(None if any(Psi.rays[s] not in yv for s in co) else sum(c * yv[Psi.rays[s]] for s, c in co.items()))
    return out


def face_fan_gauge(F, y):
    """Return a function x -> G_y(x) computed on the exact face fan (vertices only)."""
    pts = [tuple(Fr(v) / y[s] for v in r) for s, r in enumerate(F.rays)]
    faces = hull_faces(pts)
    planes = list(faces.keys())

    def G(x):
        return max(dot(k, [Fr(v) for v in x]) for k in planes)   # gauge of P = max of facet forms
    return G, planes


def verify(Fn, yv, lam, A):
    Mex = Fn.lift(A, exact=True)
    worst = Fr(0)
    for k, row in enumerate(Mex):
        lhs = sum(c * yv[s] for s, c in row.items())
        if lhs > lam * yv[k]:
            return False, k
        worst = max(worst, lhs / yv[k])
    return True, worst


if __name__ == '__main__':
    out = {}
    B = [[-1, 0, -1], [-1, 0, 2], [2, 0, 2]]
    F1 = freud(1)
    y = []
    for r in F1.rays:
        s = r[0] + r[2]
        y.append(Fr(25 * abs(s)) if s != 0 else (Fr(5) if r[0] != 0 else Fr(2)))
    ok, w = verify(F1, y, Fr(6, 5), B)
    out['phi1_cert'] = {'ok': ok, 'max_ratio': str(w)}
    print('Phi_1 certificate at 6/5:', ok, w)
    G, planes = face_fan_gauge(F1, y)
    out['P_facets'] = len(planes)
    # y# = G_y on the rays of Phi_1; check ysharp <= y and the gauge inequality
    ys = [G(r) for r in F1.rays]
    out['n_rays_with_ysharp_lt_y'] = sum(1 for a, b in zip(ys, y) if a < b)
    Psi, _, _ = adapted_fan(F1, y)
    ok, msg = Psi.check_complete()
    print('adapted fan on rays of Phi_1:', len(Psi.rays), 'rays', len(Psi.cones), 'cones', msg)
    yPsi = [G(r) for r in Psi.rays]
    ok, w = verify(Psi, yPsi, Fr(6, 5), B)
    out['adapted_phi1'] = {'rays': len(Psi.rays), 'cones': len(Psi.cones), 'complete': msg, 'ok': ok, 'max_ratio': str(w),
                           'rho_float': float(max(abs(np.linalg.eigvals(Psi.lift(B)))))}
    print('  rate 6/5 on adapted fan:', ok, w, 'rho', out['adapted_phi1']['rho_float'])
    # convexity check of the interpolant: on every cone of Psi the interpolant equals one facet form
    conv_ok = True
    for c in Psi.cones:
        if not any(all(dot(k, [Fr(v) for v in Psi.rays[i]]) == G(Psi.rays[i]) for i in c) for k in planes):
            conv_ok = False
    out['adapted_phi1']['interpolant_is_G'] = conv_ok
    for K in (2, 4):
        FK = freud(K)
        Pn = Psi
        for r in FK.rays:
            Pn = stellar(Pn, r)
        ok_c, msg = Pn.check_complete()
        same_rays = {prim(r) for r in Pn.rays} == {prim(r) for r in FK.rays}
        ref_ok, bad = refines(Pn, Psi)
        yn = [G(r) for r in Pn.rays]
        ok, w = verify(Pn, yn, Fr(6, 5), B)
        rho = float(max(abs(np.linalg.eigvals(Pn.lift(B)))))
        out[f'stellar_to_phi{K}_rays'] = {'rays': len(Pn.rays), 'cones': len(Pn.cones), 'complete': msg,
                                          'same_ray_set_as_PhiK': same_rays, 'refines_adapted': ref_ok,
                                          'ok_rate_6_5': ok, 'max_ratio': str(w), 'rho_float': rho}
        print(f'stellar refinement to rays of Phi_{K}:', out[f'stellar_to_phi{K}_rays'])
    json.dump(out, open(sys.argv[1], 'w'), indent=1)
