"""(1) Hadamard family A_k = e_k s_k^T (n = 2, 4): exact template certificate at lam = 1 on Phi_1,
exact CQLF-nonexistence dual for alpha with alpha^2 n >= 1 (R_k = s_k s_k^T), SDP rho_quad.
(2) Convergence-rate test of Theorem 4: lam*(Phi_K) versus the bound lam_big*(1 + kappa_big/K)
with kappa_big an upper bound of the eccentricity of the gauge from the finest fan."""
import sys, itertools, numpy as np
from fractions import Fraction as Fr
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from fanlp import Fan, lam_star, jsr_lower, template_feasible
from certs import exact_lift, verify_primal
from quad import rho_quad
from scipy.optimize import linprog

def hadamard(n):
    H = np.array([[1]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H

print("== Hadamard families")
for n in (2, 4):
    H = hadamard(n)
    As = [np.outer(np.eye(n)[k], H[k]).astype(int) for k in range(n)]
    F = Fan(n, 1)
    Mex = exact_lift(F, [A.tolist() for A in As])
    y = [Fr(sum(abs(v) for v in r)) for r in F.rays]           # y_r = ||r||_1 (rays have entries in {-1,0,1})
    ok, worst = verify_primal(Mex, y, Fr(1))
    print(f"n={n} rays={len(F.rays)} exact l1 template certificate at lam=1: {ok}, max ratio {worst}")
    # CQLF dual: sum_k A_k R_k A_k^T = n^2 I, sum_k R_k = n I  (exact integer check)
    S1 = sum(A @ np.outer(H[k], H[k]) @ A.T for k, A in enumerate(As))
    S2 = sum(np.outer(H[k], H[k]) for k in range(n))
    print("   sum A R A^T == n^2 I:", np.array_equal(S1, n * n * np.eye(n, dtype=int)),
          " sum R == n I:", np.array_equal(S2, n * np.eye(n, dtype=int)))
    print("   rho_quad (SDP) = %.6f  sqrt(n) = %.6f" % (rho_quad(As), n ** .5))
    print("   jsr lower (words<=6) = %.6f" % jsr_lower(As, 6 if n == 2 else 4))

print("== convergence rate (n=2)")
rng = np.random.default_rng(11)
cnt = 0
while cnt < 12:
    As = [rng.integers(-3, 4, size=(2, 2)).astype(float) for _ in range(2)]
    lb = jsr_lower(As, 12)
    if lb < 1e-6:
        continue
    Fb = Fan(2, 128); Msb = [Fb.lift(A) for A in As]
    lam_big = lam_star(Msb, tol=1e-11)
    t, y = template_feasible(Msb, lam_big * (1 + 1e-9))
    if y is None:
        continue
    # kappa upper bound: max over cube vertices of gauge / min y
    def gauge(x):
        R = np.array(Fb.rays, float).T / Fb.K
        res = linprog(y, A_eq=R, b_eq=x, bounds=[(0, None)] * len(y), method="highs")
        return res.fun
    gmax = max(gauge(np.array(v, float)) for v in itertools.product((-1, 1), repeat=2))
    kappa = gmax / y.min()
    row = []
    viol = 0
    for K in (1, 2, 4, 8, 16, 32, 64):
        F = Fan(2, K); ls = lam_star([F.lift(A) for A in As], tol=1e-11)
        bound = lam_big * (1 + kappa / K)
        viol += ls > bound * (1 + 1e-9)
        row.append((K, ls / lb - 1))
    cnt += 1
    print("lb=%.6f lam_big/lb-1=%.2e kappa<=%.3f viol=%d  " % (lb, lam_big / lb - 1, kappa, viol) +
          " ".join("K%d:%.2e" % (K, e) for K, e in row), flush=True)
