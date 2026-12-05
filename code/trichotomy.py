"""Three-outcome procedure for x+ = A_sigma x with rational A_i.

For k = 1..kmax (fan Phi_{K_k}, words of length k):
  (a) template LP at rate 1 with strict margin -> STABLE with exact rational y and lam<1
      otherwise exact rational dual certificate at lam = 1 -> NONEXIST(Phi_K) (template only)
  (b) words of length k: exact test rho(A_w) > 1 -> UNSTABLE
Returns the first decisive outcome and the list of per-level template duals.
"""
from fractions import Fraction as Fr
import itertools
import numpy as np
from fanlp import Fan
from certs import (exact_lift, primal_lp, dual_lp, rat, verify_primal, verify_dual,
                   word_product, spectral_radius_exceeds)


def lyap_level(As, K, den=10**9):
    n = len(As[0])
    F = Fan(n, K)
    Ms = [F.lift(A) for A in As]
    Mex = exact_lift(F, As)
    t, y = primal_lp(Ms, 1.0)
    if y is not None and t > 1e-9:
        yr = [max(rat(v, den), Fr(1)) for v in y]
        ok, worst = verify_primal(Mex, yr, Fr(1))
        if ok and worst < 1:
            return "STABLE", {"K": K, "y": yr, "lam": worst}
    # dual at lam = 1 (certifies lambda*(Phi_K) >= 1). Solving at lam' > 1 (still below
    # lambda*) leaves a margin (lam'-1)*sum(mu) that survives rounding.
    last = None
    for lam_solve in (1.0 + 1e-3, 1.0 + 1e-5, 1.0 + 1e-7, 1.0):
        out = dual_lp(Ms, lam_solve)
        if out is None:
            continue
        mus, _ = out
        last = mus
        for den_d in (10**6, 10**9, 10**12):
            mr = [[(rat(v, den_d) if v > 1e-13 else Fr(0)) for v in mu] for mu in mus]
            ok, kind = verify_dual(Mex, mr, Fr(1))
            if ok:
                return "NONEXIST", {"K": K, "mu": mr, "kind": kind}
    if last is not None:
        mr = exact_policy_dual(Ms, Mex, last)
        if mr is not None:
            ok, kind = verify_dual(Mex, mr, Fr(1))
            if ok:
                return "NONEXIST", {"K": K, "mu": mr, "kind": kind + "-exact"}
    return "UNDECIDED_LEVEL", {"K": K, "t": t}


def exact_policy_dual(Ms, Mex, mus, tol=1e-9):
    """Boundary case lambda*(Phi) = 1: take the policy pi(r) = mode with the largest float mass,
    restrict to the support S, and solve (M_pi^T - I) mu = 0 on S exactly (rational nullspace)."""
    import sympy as sp
    N = len(Mex[0]); m = len(Mex)
    tot = [sum(mus[i][r] for i in range(m)) for r in range(N)]
    S = [r for r in range(N) if tot[r] > tol]
    if not S:
        return None
    pi = {r: max(range(m), key=lambda i: mus[i][r]) for r in S}
    idx = {r: k for k, r in enumerate(S)}
    # rows of (M_pi^T - I) restricted to S: for s in S, sum_{r in S} M_pi[r,s] mu_r - mu_s = 0
    Mat = sp.zeros(len(S), len(S))
    for r in S:
        for s, c in Mex[pi[r]][r].items():
            if s in idx:
                Mat[idx[s], idx[r]] += sp.Rational(c.numerator, c.denominator)
    for k in range(len(S)):
        Mat[k, k] -= 1
    for v in Mat.nullspace():
        v = list(v)
        if all(x >= 0 for x in v) or all(x <= 0 for x in v):
            sgn = 1 if any(x > 0 for x in v) else -1
            mr = [[Fr(0)] * N for _ in range(m)]
            for r in S:
                x = sgn * v[idx[r]]
                mr[pi[r]][r] = Fr(int(x.p), int(x.q))
            return mr
    return None


def unstable_words(As, length, cache):
    m = len(As)
    for w in itertools.product(range(m), repeat=length):
        # canonical up to rotation: only test lexicographically minimal rotation
        rots = [w[i:] + w[:i] for i in range(length)]
        if w != min(rots):
            continue
        P = word_product(As, w)
        # quick float filter
        rho = max(abs(np.linalg.eigvals(np.array([[float(v) for v in r] for r in P]))))
        if rho <= 1 + 1e-9:
            continue   # borderline products are not used as witnesses (documented)
        if spectral_radius_exceeds(P):
            return w
    return None


def trichotomy(As, Ks=(1, 2, 4, 8, 16), max_len=10):
    log = []
    for k, K in enumerate(Ks, start=1):
        out, cert = lyap_level(As, K)
        log.append((K, out))
        if out == "STABLE":
            return "STABLE", cert, log
        # words of length up to the current budget slice
        lo = 1 if k == 1 else int(round((k - 1) * max_len / len(Ks))) + 1
        hi = int(round(k * max_len / len(Ks)))
        for L in range(lo, hi + 1):
            w = unstable_words(As, L, None)
            if w is not None:
                return "UNSTABLE", {"word": w}, log
    return "INCONCLUSIVE", None, log
