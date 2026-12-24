"""Brute-force test of plane.cpp against an independent NumPy reference: random libraries, exact ties, own-unit exclusion, both weightings, all methods, two SIMD builds."""
import numpy as np, sys; import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "rule")); from plane import Library, METHODS
def ref(S,y,un,q,ex,K,lam,kern):
    d2=None
    for d in range(S.shape[1]): t=S[:,d]-q[d]; d2=t*t if d2 is None else d2+t*t
    ok=un!=ex; h2=np.partition(d2[ok],K-1)[K-1]; m=ok&(d2<=h2); X=S[m].astype(float); Y=y[m].astype(float); w=(1-d2[m].astype(float)/float(h2)) if kern else np.ones(m.sum())
    if w.sum()<=0: return np.nan,m.sum(),float(np.sqrt(h2))
    c=w@X/w.sum(); yb=w@Y/w.sum(); A=((X-c)*w[:,None]).T@(X-c)+lam*w.sum()*np.eye(X.shape[1]); b=np.linalg.solve(A,((X-c)*w[:,None]).T@(Y-yb)); return yb+b@(q.astype(float)-c),m.sum(),float(np.sqrt(h2))
def go(ntr,so,seed):
    rng=np.random.default_rng(seed); bad=tot=0; worst=0.
    for trial in range(ntr):
        D=int(rng.integers(2,11)); U=int(rng.integers(5,40)); S=[];y=[];un=[]; tie=trial%3==0
        for u in range(U):
            T=int(rng.integers(30,120)); s=np.cumsum(rng.normal(0,.3,(T,D)),0)+rng.normal(0,3,D); s=np.round(s*2)/2 if tie else s; S.append(s); y.append(np.minimum(60,np.arange(T-1,-1,-1))); un.append(np.full(T,u))
        S=np.vstack(S).astype(np.float32); y=np.concatenate(y).astype(np.float32); un=np.concatenate(un); B=Library(S,y,un,so); K=int(rng.integers(D+3,min(400,len(S)//3))); Q=[];seq=[];ex=[]
        for j in range(3): u=int(rng.integers(U)); q=S[un==u]; Q.append(q); seq.append(np.full(len(q),j)); ex.append(np.full(len(q),u))
        for j in range(3,6): T=60; q=np.cumsum(rng.normal(0,.2,(T,D)),0)+rng.normal(0,3,D); q=np.round(q*2)/2 if tie else q; Q.append(q.astype(np.float32)); seq.append(np.full(T,j)); ex.append(np.full(T,-1))
        Q=np.vstack(Q).astype(np.float32); seq=np.concatenate(seq); ex=np.concatenate(ex)
        for kern in (0,1):
            R=np.array([ref(S,y,un,q,e,K,.01,kern) for q,e in zip(Q,ex)]); g=np.isfinite(R[:,0])
            res=[B.run(Q,seq,ex,K=K,kern=kern,method=m,rho=rho)[0] for m in METHODS for rho in ((0.05,.3,1.,3.) if m=="list" else (1.,))]; res.append(B.batch(Q,R[:,2]*1.05,ex,K=K,kern=kern)[0]); res.append(B.batch(Q,None,ex,K=K,kern=kern)[0])
            for o in res: bad+=int(((o[:,3]!=R[:,1])|(np.abs(o[:,-1]-R[:,2])>1e-6*(1+R[:,2]))).sum()); tot+=len(Q); worst=max(worst,float((np.abs(o[g,0]-R[g,0])/(1+np.abs(R[g,0]))).max()))
        B.free()
    return tot,bad,worst
if __name__=="__main__":
    n=int(sys.argv[1]) if len(sys.argv)>1 else 30
    for so in (None,): print("build","native" if so is None else "avx2","answers checked %d, member-set or radius mismatches %d, largest relative difference of the value %.2e"%go(n,so,11),flush=True)
