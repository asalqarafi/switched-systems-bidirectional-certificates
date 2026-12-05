import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
A1=np.array([[1.,1],[0,1]]); A2=np.array([[1.,0],[1,1]])
def gam(p):
    a,b,c=p; P=np.array([[np.exp(a),b],[b,np.exp(c)]])
    if np.linalg.eigvalsh(P).min()<=1e-12: return 1e9
    return max(eigh(A.T@P@A,P,eigvals_only=True).max() for A in (A1,A2))**.5
best=min((minimize(gam,x0,method='Nelder-Mead',options={'xatol':1e-12,'fatol':1e-14,'maxiter':20000}) for x0 in np.random.default_rng(0).normal(size=(30,3))),key=lambda r:r.fun)
print("rho_quad(golden)=%.10f at"%best.fun,best.x, "phi=%.10f"%((1+5**.5)/2))
# symmetric grid check P=[[1,b],[b,1]]
bs=np.linspace(-0.99,0.99,199001)
g=[]
for b in bs[::100]:
    P=np.array([[1,b],[b,1]]); g.append(max(eigh(A.T@P@A,P,eigvals_only=True).max() for A in (A1,A2))**.5)
i=int(np.argmin(g)); print("sym grid min %.8f at b=%.4f"%(g[i],bs[::100][i]))
