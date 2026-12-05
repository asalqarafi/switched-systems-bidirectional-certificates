import sys, numpy as np, time
sys.path.insert(0, __file__.rsplit('/',1)[0])
from fanlp import Fan, lam_star, jsr_lower
A1=[[1,1],[0,1]]; A2=[[1,0],[1,1]]
phi=(1+5**.5)/2
print("golden pair, JSR=phi=%.10f"%phi)
for K in [1,2,3,4,6,8,12,16,24]:
    F=Fan(2,K); Ms=[F.lift(A1),F.lift(A2)]
    t=time.time(); ls=lam_star(Ms)
    print(f"K={K:3d} N={len(F.rays):4d} lam*={ls:.10f} ratio={ls/phi:.6f} t={time.time()-t:.2f}s",flush=True)
rng=np.random.default_rng(1)
viol=0; tot=0
for n in [2,3]:
  for trial in range(40 if n==2 else 15):
    As=[rng.integers(-3,4,size=(n,n)) for _ in range(2)]
    lb=jsr_lower(As,8 if n==2 else 6)
    if lb==0: continue
    out=[]
    for K in ([1,2,4,8] if n==2 else [1,2,3]):
        F=Fan(n,K); Ms=[F.lift(A) for A in As]; ls=lam_star(Ms,hi=None)
        out.append(ls/lb); tot+=1
        if ls < lb*(1-1e-7): viol+=1
    print(n,trial,"lb=%.4f"%lb," ".join("%.4f"%v for v in out),flush=True)
print("soundness violations",viol,"of",tot)
