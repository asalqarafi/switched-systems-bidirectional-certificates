"""exp12 (tema-03): all fans with rays exactly R_{2K} that refine a facet-respecting fan on R_K (n = 3).

A facet-respecting fan Sigma on R_K triangulates every grid cell of side 1/K of the cube facets by
one of its diagonals.  Each such half-cell triangle T contains exactly six points of R_{2K}: its three
vertices and the midpoints of its three edges.  A fan with rays exactly R_{2K} that refines Sigma
therefore triangulates every T independently by one of the four triangulations of this six-point
configuration (central split; fan from one of the three midpoints), and the edges of T are always
split at their midpoints.  There are 4^(#triangles) such fans.

For a single matrix A, lambda*(Sigma'; A) = rho(M) (Theorem spectral).  Branch and bound over the
choices of the triangles that contain an image A r in their interior:
  * rows of rays whose image lies in an unassigned triangle are set to 0 (entrywise lower bound),
  * a node is pruned when rho(partial lift) > target; the pruning is certified in exact arithmetic
    by a rational Collatz-Wielandt vector mu >= 0, mu != 0, with M_partial^T mu >= b mu, b > target.
Output: the minimum of rho over all refinements (float), and, if it exceeds the target, an exact
certificate tree.
"""
import sys, json, itertools, time
from fractions import Fraction as Fr
import numpy as np
from exp11_fans import GFan, freud, solve3, det3

def mid(u, v):
    return tuple((a + b) // 2 for a, b in zip(u, v))

def choices(T):
    """T = (A,B,C) integer rays at scale 2K. Four triangulations (lists of triples of points)."""
    A, B, C = T
    mAB, mBC, mCA = mid(A, B), mid(B, C), mid(C, A)
    out = [[(A, mAB, mCA), (B, mBC, mAB), (C, mCA, mBC), (mAB, mBC, mCA)]]
    for (X, Y, Z) in ((A, B, C), (B, C, A), (C, A, B)):
        m, mYZ, mZX = mid(X, Y), mid(Y, Z), mid(Z, X)
        out.append([(m, Y, mYZ), (m, mYZ, Z), (m, Z, mZX), (m, mZX, X)])
    return out

def locate(tris, p):
    """Exact conic coordinates of p in one of the triangles (list of point triples)."""
    for t in tris:
        c = solve3(*t, p)
        if min(c) >= 0:
            return {t[l]: c[l] for l in range(3) if c[l] != 0}
    raise ValueError("not located")

def setup(coarse, A):
    """coarse: GFan on R_K with integer rays at scale K. Returns rays2, fixed rows, variable rows."""
    rays2 = sorted({tuple(2 * x for x in coarse.rays[i]) for i in range(len(coarse.rays))} |
                   {mid(tuple(2 * x for x in coarse.rays[c[a]]), tuple(2 * x for x in coarse.rays[c[b]]))
                    for c in coarse.cones for a, b in ((0, 1), (1, 2), (2, 0))})
    idx = {r: j for j, r in enumerate(rays2)}
    T2 = [tuple(tuple(2 * x for x in coarse.rays[i]) for i in c) for c in coarse.cones]
    CH = [choices(T) for T in T2]
    fixed, var = {}, {}            # fixed[row] = dict col->coef ; var[tri][choice][row] = dict
    Ae = [[Fr(v) for v in row] for row in A]
    for r in rays2:
        p = tuple(sum(Ae[a][b] * r[b] for b in range(3)) for a in range(3))
        if all(v == 0 for v in p):
            fixed[idx[r]] = {}
            continue
        hit = None
        for t, T in enumerate(T2):
            c = solve3(*T, p)
            if min(c) >= 0:
                hit = (t, c)
                if min(c) > 0:
                    break
        t, c = hit
        if min(c) == 0:            # on the boundary of a coarse triangle: same for all choices
            fixed[idx[r]] = {idx[q]: v for q, v in locate(CH[t][0], p).items()}
        else:
            var.setdefault(t, [dict() for _ in range(4)])
            for ch in range(4):
                var[t][ch][idx[r]] = {idx[q]: v for q, v in locate(CH[t][ch], p).items()}
    return rays2, fixed, var

def mat(N, rows):
    M = np.zeros((N, N))
    for k, d in rows.items():
        for s, v in d.items():
            M[k, s] += float(v)
    return M

def rho(M):
    return max(abs(np.linalg.eigvals(M))) if M.size else 0.0

def cw_cert(N, rows, target, slack):
    """Rational mu >= 0 with M^T mu >= b mu (exact), b = target + slack; None if rounding fails."""
    M = mat(N, rows)
    w, V = np.linalg.eig(M.T)
    k = int(np.argmax(w.real))
    if w[k].real <= float(target + slack):
        return None
    v = np.abs(V[:, k].real)
    v[v < 1e-12 * v.max()] = 0
    for den in (10**6, 10**9, 10**12):
        mu = [Fr(int(round(x / v.max() * den)), den) for x in v]
        b = Fr(target) + Fr(slack)
        # exact check of (M^T mu)_i >= b mu_i
        Mt = [Fr(0)] * N
        for k2, d in rows.items():
            if mu[k2] == 0:
                continue
            for s, c in d.items():
                Mt[s] += c * mu[k2]
        if all(Mt[i] >= b * mu[i] for i in range(N)) and any(mu):
            return {"b": str(b), "mu": {str(i): str(mu[i]) for i in range(N) if mu[i] != 0}}
    return None

def bb(coarse, A, target, slack=Fr(1, 10**6), certify=True, limit=10**7):
    rays2, fixed, var = setup(coarse, A)
    N = len(rays2)
    tris = sorted(var, key=lambda t: -sum(len(var[t][0]) for _ in [0]))
    stats = {"nodes": 0, "pruned": 0, "leaves": 0, "min_rho": None, "min_choice": None,
             "n_var_tri": len(tris), "N": N}
    certs = []
    best = [float("inf"), None]
    def rows_of(assign):
        rows = dict(fixed)
        for t, ch in assign.items():
            rows.update(var[t][ch])
        return rows
    def rec(depth, assign):
        stats["nodes"] += 1
        if stats["nodes"] > limit:
            raise RuntimeError("node limit")
        rows = rows_of(assign)
        lb = rho(mat(N, rows))
        if depth == len(tris):
            stats["leaves"] += 1
            if lb < best[0]:
                best[0], best[1] = lb, dict(assign)
            if lb <= float(target) + 1e-9:
                return False                    # a refinement that does not exceed the target
            if certify:
                c = cw_cert(N, rows, target, slack)
                if c is None:
                    return False
                certs.append({"assign": {str(k): v for k, v in assign.items()}, **c})
            return True
        if lb > float(target + slack) * (1 + 1e-9) and certify:
            c = cw_cert(N, rows, target, slack)
            if c is not None:
                stats["pruned"] += 1
                certs.append({"assign": {str(k): v for k, v in assign.items()}, **c})
                best[0] = min(best[0], lb)
                return True
        ok = True
        t = tris[depth]
        for ch in range(4):
            assign[t] = ch
            ok = rec(depth + 1, assign) and ok
            del assign[t]
        return ok
    ok = rec(0, {})
    stats["min_rho_lower"] = best[0]
    return ok, stats, certs, rays2

def min_rho(coarse, A, limit=10**6):
    """Float minimum of rho over all refinements (exhaustive over relevant triangles with pruning
    against the incumbent)."""
    rays2, fixed, var = setup(coarse, A)
    N = len(rays2)
    tris = list(var)
    best = [float("inf"), None]
    cnt = [0]
    def rec(depth, assign, rows):
        cnt[0] += 1
        lb = rho(mat(N, rows))
        if lb >= best[0] - 1e-12:
            return
        if depth == len(tris):
            best[0], best[1] = lb, dict(assign)
            return
        t = tris[depth]
        for ch in range(4):
            assign[t] = ch
            r2 = dict(rows); r2.update(var[t][ch])
            rec(depth + 1, assign, r2)
            del assign[t]
    rec(0, {}, dict(fixed))
    return best, len(tris), cnt[0]

if __name__ == "__main__":
    B = [[-1, 0, -1], [-1, 0, 2], [2, 0, 2]]
    F1 = freud(1)
    print("rho(Phi_1; B) =", rho(F1.lift(B)))
    print("rho(Phi_2; B) =", rho(freud(2).lift(B)))
    t0 = time.time()
    best, nv, cnt = min_rho(F1, B)
    print(f"refinements of Phi_1 on R_2: {nv} triangles with variable rows; nodes {cnt}; "
          f"min rho = {best[0]:.9f}; argmin {best[1]}; {time.time()-t0:.1f}s")
