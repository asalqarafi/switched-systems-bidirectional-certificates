"""Quadratic (CQLF) bound rho_quad = inf{g: exists P>0, A_i^T P A_i <= g^2 P} via SDP bisection."""
import numpy as np, cvxpy as cp
def cqlf_feasible(As, g):
    n=As[0].shape[0]; P=cp.Variable((n,n),symmetric=True)
    cons=[P>>np.eye(n)]+[A.T@P@A << g*g*P for A in As]
    pr=cp.Problem(cp.Minimize(0),cons)
    try: pr.solve(solver=cp.CLARABEL)
    except Exception: return None
    return P.value if pr.status=="optimal" else None
def rho_quad(As, lo=0.0, hi=None, tol=1e-7):
    As=[np.asarray(A,float) for A in As]
    if hi is None: hi=max(np.linalg.norm(A,2) for A in As)*1.0001+1e-9
    while hi-lo>tol*max(1,hi):
        mid=(lo+hi)/2
        if cqlf_feasible(As,mid) is not None: hi=mid
        else: lo=mid
    return hi
