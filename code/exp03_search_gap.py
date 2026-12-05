import sys, numpy as np
sys.path.insert(0, __file__.rsplit('/',1)[0])
from fanlp import Fan, lam_star, jsr_lower
from scipy.linalg import eigh
from scipy.optimize import minimize
def rq(As):
    def gam(p):
        a,b,c=p; P=np.array([[np.exp(a),b],[b,np.exp(c)]])
        if np.linalg.eigvalsh(P).min()<=1e-12: return 1e9
        return max(eigh(A.T@P@A,P,eigvals_only=True).max() for A in As)**.5
    return min(minimize(gam,x0,method='Nelder-Mead',options={'xatol':1e-11,'fatol':1e-13,'maxiter':8000}).fun for x0 in np.random.default_rng(0).normal(size=(12,3)))
rng=np.random.default_rng(7); res=[]
seen=set()
for t in range(3000):
    As=[rng.integers(-2,3,size=(2,2)).astype(float) for _ in range(2)]
    key=tuple(As[0].ravel())+tuple(As[1].ravel())
    if key in seen: continue
    seen.add(key)
    lb=jsr_lower(As,10)
    if lb<1e-9: continue
    F=Fan(2,4); ub=lam_star([F.lift(A) for A in As])
    if ub>lb*(1+1e-7): continue   # keep only cases where JSR is pinned exactly
    q=rq(As)
    res.append((q/lb,lb,q,As[0].astype(int).tolist(),As[1].astype(int).tolist()))
res.sort(key=lambda r:-r[0])
for r in res[:15]: print("ratio=%.6f jsr=%.6f rq=%.6f"%r[:3], r[3], r[4])
print("n pinned",len(res))
