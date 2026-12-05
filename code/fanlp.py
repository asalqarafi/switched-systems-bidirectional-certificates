"""Fan template LP for discrete-time switched linear systems x+ = A_i x.

Fan Phi_K: rays = grid points (step 1/K) on the boundary of the cube [-1,1]^n,
cones = Freudenthal (Kuhn) triangulation of each facet grid cell.
Barycentric lift: M_i[r, s] = conic coordinates of A_i r in the fan.
Template LP at rate lam:  exists y >= 1 with M_i y <= lam y for all i.
Dual (Farkas): mu_i >= 0 with sum_i (M_i^T - lam I) mu_i >= 0, != 0.
"""
from fractions import Fraction as Fr
import itertools
import numpy as np
from scipy.optimize import linprog


def fan_rays(n, K):
    """All grid points with denominator K on the boundary of [-1,1]^n, as integer
    vectors scaled by K (so entries in [-K, K], max |entry| == K)."""
    rays = []
    for p in itertools.product(range(-K, K + 1), repeat=n):
        if max(abs(c) for c in p) == K:
            rays.append(p)
    return rays


class Fan:
    def __init__(self, n, K):
        self.n, self.K = n, K
        self.rays = fan_rays(n, K)
        self.index = {r: j for j, r in enumerate(self.rays)}

    def conic_coords(self, x, exact=False):
        """Return dict ray_index -> coefficient beta >= 0 with x = sum beta_r * r/K.
        Rays are stored as integer vectors r (= K * point on cube surface)."""
        n, K = self.n, self.K
        if exact:
            x = [Fr(v) for v in x]
            one = Fr(1)
        else:
            x = [float(v) for v in x]
            one = 1.0
        m = max(abs(v) for v in x)
        if m == 0:
            return {}
        # facet: coordinate with max |x_j| (first one on ties)
        j = max(range(n), key=lambda k: abs(x[k]))
        sgn = 1 if x[j] > 0 else -1
        # point on the facet, in units where facet coordinates range [-K, K]
        z = [v * K / m for v in x] if not exact else [v * K / m for v in x]
        free = [k for k in range(n) if k != j]
        # local cell coordinates
        base, frac = {}, {}
        for k in free:
            t = z[k]
            if exact:
                b = t.numerator // t.denominator
            else:
                b = int(np.floor(t))
            if b >= K:
                b = K - 1
            if b < -K:
                b = -K
            base[k], frac[k] = b, t - b
        order = sorted(free, key=lambda k: -frac[k])
        # Freudenthal: vertices v0 = base, v_l = base + e_{order[0]} + ... + e_{order[l-1]}
        fr = [one] + [frac[k] for k in order] + [0 * one]
        coeffs = {}
        cur = dict(base)
        for l in range(len(order) + 1):
            w = fr[l] - fr[l + 1]
            if w != 0:
                v = [0] * n
                v[j] = sgn * K
                for k in free:
                    v[k] = cur[k]
                coeffs[self.index[tuple(v)]] = coeffs.get(self.index[tuple(v)], 0) + w * m
            if l < len(order):
                cur[order[l]] += 1
        # x = sum w_l * m * (v_l / K)  (v_l/K on unit cube surface)
        return coeffs

    def lift(self, A, exact=False):
        N = len(self.rays)
        K = self.K
        if exact:
            M = [dict() for _ in range(N)]
            for r_i, r in enumerate(self.rays):
                Ar = [sum(Fr(A[a][b]) * Fr(r[b], K) for b in range(self.n)) for a in range(self.n)]
                M[r_i] = self.conic_coords(Ar, exact=True)
            return M
        M = np.zeros((N, N))
        Af = np.asarray(A, dtype=float)
        for r_i, r in enumerate(self.rays):
            Ar = Af @ (np.array(r, dtype=float) / K)
            for s, c in self.conic_coords(Ar).items():
                M[r_i, s] += c
        return M


def template_feasible(Ms, lam):
    """Float LP: maximize t s.t. y>=1, M_i y <= lam*y - t, t<=1. Returns (t*, y)."""
    N = Ms[0].shape[0]
    m = len(Ms)
    # variables: y (N), t (1); minimize -t
    c = np.zeros(N + 1); c[-1] = -1.0
    A_ub = []
    b_ub = []
    for M in Ms:
        blk = np.hstack([M - lam * np.eye(N), np.ones((N, 1))])
        A_ub.append(blk); b_ub.append(np.zeros(N))
    A_ub = np.vstack(A_ub); b_ub = np.concatenate(b_ub)
    bounds = [(1, None)] * N + [(None, 1)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs", options={"time_limit": 20.0})
    if res.status != 0:
        return -np.inf, None
    return -res.fun, res.x[:N]


def lam_star(Ms, lo=0.0, hi=None, tol=1e-10):
    """Template value: inf lam with exists y>=1, M_i y <= lam y. Monotone in lam."""
    if hi is None:
        hi = max(np.abs(M).sum(axis=1).max() for M in Ms) + 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        t, _ = template_feasible(Ms, mid)
        if t >= 0:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break
    return hi


def jsr_lower(As, L):
    """max over words of length <= L of rho(A_w)^(1/|w|)."""
    As = [np.asarray(A, dtype=float) for A in As]
    best = 0.0
    prods = [np.eye(As[0].shape[0])]
    for l in range(1, L + 1):
        new = []
        for P in prods:
            for A in As:
                Q = A @ P
                new.append(Q)
                rho = max(abs(np.linalg.eigvals(Q)))
                best = max(best, rho ** (1.0 / l))
        prods = new
    return best
