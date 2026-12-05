import sys, numpy as np, itertools
sys.path.insert(0, __file__.rsplit('/',1)[0])
from fanlp import Fan, lam_star, jsr_lower
from quad import rho_quad
F=Fan(2,16); res=[]
vals=(-2,-1,0,1,2)
rng=np.random.default_rng(3); seen=set()
for t in range(1500):
    As=[rng.choice(vals,size=(2,2)).astype(float) for _ in range(2)]
    key=tuple(np.concatenate([a.ravel() for a in As]))
    if key in seen: continue
    seen.add(key)
    lb=jsr_lower(As,10)
    if lb<1e-9: continue
    ub=lam_star([F.lift(A) for A in As])
    if ub>lb*(1+1e-7): continue
    q=rho_quad(As)
    res.append((q/lb,lb,q,As[0].astype(int).tolist(),As[1].astype(int).tolist()))
res.sort(key=lambda r:-r[0])
for r in res[:20]: print("ratio=%.6f jsr=%.6f rq=%.6f"%r[:3], r[3], r[4], flush=True)
print("n pinned",len(res))
