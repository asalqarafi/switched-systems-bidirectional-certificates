"""Additional checks requested during internal review.
C-S03: computable refinement threshold K_cert from c_b = max_{|w|=b} ||A_w||_inf < lam^b (exact).
C-S04: a contractive polytope with vertices on the rays of Phi_1 for a family whose barycentric
       template on Phi_1 is infeasible at rate 1 (example (b)); exact verification in 2D."""
import sys, itertools, json
from fractions import Fraction as Fr
import numpy as np
from scipy.optimize import linprog, minimize
from fanlp import Fan, lam_star
from certs import exact_lift, verify_primal
from trichotomy import lyap_level

a = Fr(2, 3)
A = [[[a * v for v in r] for r in M] for M in ([[1, -1], [0, 1]], [[1, 1], [-1, -1]])]

def mm(X, Y):
    return [[sum(X[i][k] * Y[k][j] for k in range(2)) for j in range(2)] for i in range(2)]

def ninf(X):
    return max(sum(abs(v) for v in row) for row in X)

out = {}
# ---------------- C-S03
lam = Fr(19, 20)
prods = {(): [[Fr(1), Fr(0)], [Fr(0), Fr(1)]]}
level = [prods[()]]
c = [Fr(1)]
b = None
for j in range(1, 31):
    level = [mm(Ai, P) for P in level for Ai in A]
    # dedupe to keep growth in check
    seen = {}
    for P in level:
        seen[tuple(map(tuple, P))] = P
    level = list(seen.values())
    c.append(max(ninf(P) for P in level))
    if c[j] < lam ** j:
        b = j
        break
C = max(c[r] / lam ** r for r in range(b))
Kc = int(C * lam / (1 - lam)) + 1
out["CS03"] = {"lam": str(lam), "b": b, "c_b": str(c[b]), "lam^b": str(lam ** b), "C": str(C), "C_float": float(C), "K_cert": Kc,
               "c": [float(x) for x in c]}
print("C-S03", out["CS03"], flush=True)
F = Fan(2, Kc)
o, cert = lyap_level(A, Kc)
out["CS03"]["level_out"] = o
out["CS03"]["level_lam"] = str(cert.get("lam")) if isinstance(cert, dict) else None
out["CS03"]["bound"] = float(lam * (1 + C / Kc))
print("C-S03 level", o, out["CS03"]["level_lam"], "bound", out["CS03"]["bound"], flush=True)

# ---------------- C-S04 (2D, Phi_1): contractive polygon with vertices r_s / y_s ?
F1 = Fan(2, 1)
R = [tuple(Fr(v, 1) for v in r) for r in F1.rays]

def hull(points):
    pts = sorted(set(points))
    def cross(o, p, q):
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0: lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0: up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]

def gauge_rate_exact(y):
    V = [(r[0] / ys, r[1] / ys) for r, ys in zip(R, y)]
    H = hull(V)
    facets = []
    for k in range(len(H)):
        p, q = H[k], H[(k + 1) % len(H)]
        # line a.x = 1 through p,q
        det = p[0] * q[1] - p[1] * q[0]
        facets.append(((q[1] - p[1]) / det, (p[0] - q[0]) / det))
    G = lambda z: max(f[0] * z[0] + f[1] * z[1] for f in facets)
    rate = max(G((sum(Ai[0][t] * v[t] for t in range(2)), sum(Ai[1][t] * v[t] for t in range(2)))) for Ai in A for v in H)
    return rate, H

def gauge_rate_float(logy):
    y = np.exp(np.concatenate([[0.0], logy]))
    yy = np.concatenate([y, y])  # antipodal symmetry handled below
    return yy

# symmetric radii: pair each ray with its antipode
pairs = []
for k, r in enumerate(F1.rays):
    j = F1.index[tuple(-v for v in r)]
    if k < j: pairs.append((k, j))
def y_from(params):
    y = [0.0] * len(R)
    vals = np.exp(np.concatenate([[0.0], params]))
    for (k, j), v in zip(pairs, vals):
        y[k] = y[j] = v
    return y
def frate(params):
    y = y_from(params)
    V = np.array([[float(r[0]) / ys, float(r[1]) / ys] for r, ys in zip(R, y)])
    Af = [np.array([[float(v) for v in row] for row in Ai]) for Ai in A]
    worst = 0.0
    for Ai in Af:
        for v in V:
            z = Ai @ v
            # G(z) = min sum c s.t. V^T c = z, c >= 0
            res = linprog(np.ones(len(V)), A_eq=V.T, b_eq=z, bounds=[(0, None)] * len(V), method="highs")
            worst = max(worst, res.fun)
    return worst
best = (9.0, None)
rng = np.random.default_rng(1)
for s in range(40):
    x0 = rng.normal(0, 0.7, len(pairs) - 1)
    r = minimize(frate, x0, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 4000})
    if r.fun < best[0]: best = (r.fun, r.x)
print("C-S04 float best gauge rate on Phi_1 rays:", best[0], flush=True)
yb = y_from(best[1])
for den in (10, 100, 1000, 10**4, 10**6):
    yr = [Fr(v).limit_denominator(den) for v in yb]
    rate, H = gauge_rate_exact(yr)
    if rate < 1:
        break
print("C-S04 exact rational radii", [str(v) for v in yr], "rate", rate, float(rate), "vertices", len(H), flush=True)
Mex1 = exact_lift(F1, A)
ok, worst = verify_primal(Mex1, yr, Fr(1))
print("C-S04 same radii in barycentric template at rate 1?", ok, worst, flush=True)
out["CS04"] = {"y": [str(v) for v in yr], "rays": [list(r) for r in F1.rays], "gauge_rate": str(rate), "gauge_rate_float": float(rate),
               "float_best": best[0], "template_ok_at_1": bool(ok), "template_max_ratio": str(worst),
               "lam_star_Phi1_scaled": float(lam_star([F1.lift(Ai) for Ai in [np.array([[float(v) for v in row] for row in Ai]) for Ai in A]], tol=1e-12))}
json.dump(out, open(sys.argv[1], "w"), indent=1)
