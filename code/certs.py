"""Exact rational certificates for the fan template.

primal certificate: rational y >= 1 and rational lam with (M_i y)_r <= lam*y_r for all i, r
dual certificate:   rational mu_i >= 0, not all zero, with
                    sum_i M_i^T mu_i - lam * sum_i mu_i >= 0 entrywise
instability witness: word w with rho(A_w) > 1, certified by sympy exact root isolation.
All checks use fractions.Fraction only (no floating point in the verifier).
"""
from fractions import Fraction as Fr
import numpy as np
from scipy.optimize import linprog
from fanlp import Fan


def exact_lift(F, As):
    return [F.lift(A, exact=True) for A in As]


def rat(v, den=10**9):
    return Fr(v).limit_denominator(den)


# ---------------------------------------------------------------- verifiers
def verify_primal(Mex, y, lam):
    """Mex: list of exact lifts (list of dict rows). y: list of Fractions. lam: Fraction."""
    if any(v <= 0 for v in y):
        return False, "y not positive"
    worst = Fr(0)
    for i, M in enumerate(Mex):
        for r, row in enumerate(M):
            lhs = sum(c * y[s] for s, c in row.items())
            if lhs > lam * y[r]:
                return False, f"violated mode {i} ray {r}"
            if y[r] > 0:
                worst = max(worst, lhs / y[r])
    return True, worst


def verify_dual(Mex, mus, lam):
    N = len(Mex[0])
    if any(v < 0 for mu in mus for v in mu):
        return False, "negative mass"
    if all(v == 0 for mu in mus for v in mu):
        return False, "zero"
    out = [Fr(0)] * N
    for M, mu in zip(Mex, mus):
        for r, row in enumerate(M):
            if mu[r] == 0:
                continue
            for s, c in row.items():
                out[s] += c * mu[r]
            out[r] -= lam * mu[r]
    if any(v < 0 for v in out):
        return False, "dominance violated"
    if all(v == 0 for v in out) and lam > 0:
        # sum_i (M_i^T - lam I) mu_i = 0 with mu != 0 still certifies (Farkas with
        # the normalisation y >= 1 requires nu != 0); report it as the boundary case.
        return True, "boundary"
    return True, "strict"


# ---------------------------------------------------------------- float search + rounding
def primal_lp(Ms, lam):
    N = Ms[0].shape[0]
    c = np.zeros(N + 1); c[-1] = -1.0
    A_ub = np.vstack([np.hstack([M - lam * np.eye(N), np.ones((N, 1))]) for M in Ms])
    b_ub = np.zeros(A_ub.shape[0])
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(1, None)] * N + [(None, 1)], method="highs", options={"time_limit": 20.0})
    return (-res.fun, res.x[:N]) if res.status == 0 else (-np.inf, None)


def dual_lp(Ms, lam):
    """max s s.t. mu >= 0, sum mu = 1, sum_i (M_i^T - lam I) mu_i >= s*1 restricted to support...
    We use: sum_i (M_i^T - lam I) mu_i >= 0 and maximise its total mass."""
    m = len(Ms); N = Ms[0].shape[0]
    blocks = [M.T - lam * np.eye(N) for M in Ms]
    G = np.hstack(blocks)                      # N x (mN)
    # variables mu (mN); maximise 1^T G mu  s.t. G mu >= 0, 1^T mu = 1, mu >= 0
    c = -G.sum(axis=0)
    res = linprog(c, A_ub=-G, b_ub=np.zeros(N), A_eq=np.ones((1, m * N)), b_eq=[1.0],
                  bounds=[(0, None)] * (m * N), method="highs", options={"time_limit": 20.0})
    if res.status != 0:
        return None
    mu = res.x
    return [mu[i * N:(i + 1) * N] for i in range(m)], -res.fun


def primal_certificate(F, As, Ms, Mex, lam_target, lam_solve, den=10**9):
    t, y = primal_lp(Ms, lam_solve)
    if y is None or t < 0:
        return None
    yr = [max(rat(v, den), Fr(1)) for v in y]
    ok, worst = verify_primal(Mex, yr, lam_target)
    return (yr, worst) if ok else None


def dual_certificate(F, As, Ms, Mex, lam_target, lam_solve, den=10**9, cut=1e-12):
    out = dual_lp(Ms, lam_solve)
    if out is None:
        return None
    mus, val = out
    mr = [[(rat(v, den) if v > cut else Fr(0)) for v in mu] for mu in mus]
    ok, kind = verify_dual(Mex, mr, lam_target)
    return (mr, kind) if ok else None


# ---------------------------------------------------------------- instability witness
def word_product(As, w):
    n = len(As[0])
    P = [[Fr(int(i == j)) for j in range(n)] for i in range(n)]
    for k in w:
        A = [[Fr(v) for v in row] for row in As[k]]
        P = [[sum(A[i][l] * P[l][j] for l in range(n)) for j in range(n)] for i in range(n)]
    return P


def spectral_radius_exceeds(P, thr=Fr(1)):
    """Exact test rho(P) > thr for a rational matrix, via sympy root isolation:
    returns True / False (never a float decision)."""
    import sympy as sp
    x = sp.Symbol('x')
    Msp = sp.Matrix([[sp.Rational(v.numerator, v.denominator) for v in row] for row in P])
    p = sp.Poly(Msp.charpoly(x).as_expr(), x).sqf_part()  # same root set; isolation needs square-free
    t = sp.Rational(thr.numerator, thr.denominator)
    # roots with |z| > t: isolate all complex roots and refine until each box decides
    for eps_exp in range(4, 60, 4):
        eps = sp.Rational(1, 2 ** eps_exp)
        undecided = False
        found = False
        ivs = p.intervals(all=True, eps=eps)
        for (a, b), mult in ivs[0]:
            # real root in [a, b]
            lo = min(abs(a), abs(b)) if a * b > 0 else 0
            hi = max(abs(a), abs(b))
            if lo > t:
                found = True
            elif hi > t:
                undecided = True
        for (z0, z1), mult in ivs[1]:
            # complex box with lower-left corner z0 and upper-right corner z1
            re_lo, im_lo = sp.re(z0), sp.im(z0)
            re_hi, im_hi = sp.re(z1), sp.im(z1)
            mx = max(re_lo ** 2, re_hi ** 2) + max(im_lo ** 2, im_hi ** 2)
            mnre = 0 if re_lo <= 0 <= re_hi else min(re_lo ** 2, re_hi ** 2)
            mnim = 0 if im_lo <= 0 <= im_hi else min(im_lo ** 2, im_hi ** 2)
            mn = mnre + mnim
            if mn > t ** 2:
                found = True
            elif mx > t ** 2:
                undecided = True
        if found:
            return True
        if not undecided:
            return False
    return None  # root exactly on the circle (|z| == thr) cannot be separated
