import numpy as np, pounce
def pnorm_case(a, p, tol=None):
    n=len(a); q=p/(p-1); xs=np.sign(a)*np.abs(a)**(q-1)/np.linalg.norm(a,q)**q
    nv=2*n+1; c=np.zeros(nv); c[-1]=1
    A=np.zeros((2,nv));A[0,:n]=a;A[1,n:2*n]=1;A[1,-1]=-1;b=np.array([1.0,0])
    G=np.zeros((3*n,nv));h=np.zeros(3*n)
    for i in range(n): G[3*i,i]=-1;G[3*i+1,n+i]=-1;G[3*i+2,-1]=-1
    r=pounce.solve_socp(c=c,A=A,b=b,G=G,h=h,cones=[("pow",1/p)]*n,tol=tol)
    x=np.asarray(r.x); return r.status, np.abs(x[:n]-xs).max(), x[n:2*n].min()
rng=np.random.default_rng(7); rng.normal(size=3); a6=rng.normal(size=6)
print("a6 =", np.round(a6,4))
for p in (1.5, 3.0):
    a=a6.copy(); print(f"p={p} all-nonzero a        :", pnorm_case(a,p))
    a[0]=0.0;    print(f"p={p} a0 = 0 (one face)    :", pnorm_case(a,p))
    a[0]=1e-3;   print(f"p={p} a0 = 1e-3 (near face):", pnorm_case(a,p))
# exp: entropy, mu sweep
N=8; idx=np.arange(N,dtype=float)
from scipy.optimize import brentq
def gibbs(mu):
    f=lambda l:(idx*np.exp(l*idx-np.max(l*idx))).sum()/np.exp(l*idx-np.max(l*idx)).sum()-mu
    l=brentq(f,-200,200,xtol=1e-15); w=np.exp(l*idx-np.max(l*idx)); return w/w.sum()
for mu in (2.3, 1.0, 0.5, 0.3, 0.1, 0.05, 0.01):
    ps=gibbs(mu); nv=2*N; c=np.r_[np.zeros(N),-np.ones(N)]
    A=np.zeros((2,nv));A[0,:N]=1;A[1,:N]=idx;b=np.array([1.0,mu])
    G=np.zeros((3*N,nv));h=np.zeros(3*N)
    for i in range(N): G[3*i,N+i]=-1;G[3*i+1,i]=-1;h[3*i+2]=1
    r=pounce.solve_socp(c=c,A=A,b=b,G=G,h=h,cones=[("exp",3)]*N)
    p=np.asarray(r.x[:N]); print(f"exp mu={mu:<5} {r.status:<10} |p-p*|={np.abs(p-ps).max():.1e} min p*={ps.min():.1e} min p={p.min():.1e} kkt={r.residuals['kkt_error']:.1e}")
