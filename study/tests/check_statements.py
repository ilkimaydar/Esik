"""Numerical checks of MATH.md. Prints one line per statement."""
import numpy as np, math, sys; import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "rule")); from plane import Library
rng=np.random.default_rng(20261223)
def basis(w,g): x=np.linspace(-1,1,w); V=np.polynomial.legendre.legvander(x,g); Q,R=np.linalg.qr(V); return Q*np.sign(np.diag(R))[None]
# Lemma 1
worst=0
for w in (10,20,35,60,80,120):
    for g in range(0,5): Q=basis(w,g); Z=np.vstack([np.zeros((1,g+1)),Q,np.zeros((1,g+1))]); worst=max(worst,abs(((Z[1:]-Z[:-1])**2).sum()-2*(g+1)**2/w))
print("Lemma 1: largest error of the step energy 2(g+1)^2/w over 30 bases: %.1e"%worst)
w,g,r=60,1,2; Q=basis(w,g); E=rng.normal(size=(200000,r)); W=np.lib.stride_tricks.sliding_window_view(E,w,axis=0); C=(W@Q).reshape(len(W),-1); print("Lemma 1: noise variance per coordinate %.4f (theory 1), mean squared step %.4f (theory %.4f)"%(C.var(0).mean(),((C[1:]-C[:-1])**2).sum(1).mean(),2*r*(g+1)**2/w))
# Proposition 1
w1=w2=0
for _ in range(2000):
    n,D=int(rng.integers(15,80)),int(rng.integers(1,8)); q=rng.normal(size=D); s=rng.normal(size=(n,D))*rng.uniform(.1,3); wt=rng.random(n); lam=float(rng.choice([0,.01,1.])); y=rng.normal(size=n)*5; X=np.c_[np.ones(n),s-q]; P=np.diag(np.r_[0,np.full(D,lam*wt.sum())]); b=np.linalg.solve(X.T@(wt[:,None]*X)+P,X.T@(wt*y)); w1=max(w1,abs((wt@y/wt.sum()-b[0])-b[1:]@(wt@s/wt.sum()-q))); d=rng.normal(size=D); y=3+(s-q)@d; b=np.linalg.solve(X.T@(wt[:,None]*X),X.T@(wt*y)); w2=max(w2,abs(b[0]-3))
print("Proposition 1: largest error of the tilt identity in 2,000 cases %.1e; largest error of the plane on affine labels %.1e"%(w1,w2))
# Proposition 2
for D in (2,5,7,10):
    z=rng.normal(size=(400000,D)); z*= (rng.random(len(z))**(1/D)/np.linalg.norm(z,axis=1))[:,None]; m=z[:,0]>=0; th=math.gamma(D/2+1)/(math.sqrt(math.pi)*math.gamma((D+3)/2)); print("Proposition 2: D=%d mean of the normal coordinate over the half ball %.4f, formula %.4f; cut at e=0.5h: %.4f > 0"%(D,z[m,0].mean(),th,z[z[:,0]>=-.5,0].mean()))
# Theorem 2 (a) and (b)
bad=0; jump_e=jump_u=0
for _ in range(60):
    D=int(rng.integers(2,7)); S=rng.normal(size=(1500,D)).astype(np.float32); y=(S[:,0]*3+np.sin(2*S[:,1])+rng.normal(size=1500)*.2).astype(np.float32); B=Library(S,y,np.arange(1500)%50); q0=rng.normal(size=D); v=rng.normal(size=D); v/=np.linalg.norm(v); st=1e-3; Q=(q0+np.arange(400)[:,None]*st*v).astype(np.float32); K=int(rng.integers(20,200)); e,_=B.run(Q,np.zeros(400),K=K,kern=1,method="tree_warm"); u,_=B.run(Q,np.zeros(400),K=K,kern=0,method="tree_warm"); step=np.linalg.norm(Q[1:].astype(float)-Q[:-1].astype(float),axis=1); bad+=int((np.abs(np.diff(e[:,-1]))>step*(1+1e-4)+1e-6).sum()); jump_e=max(jump_e,np.abs(np.diff(e[:,0])).max()); jump_u=max(jump_u,np.abs(np.diff(u[:,0])).max()); B.free()
print("Theorem 2: violations of |h(q)-h(q')| <= |q-q'| in 23,940 steps: %d; largest change of the answer per step of 0.001: tapered weights %.4f, uniform weights %.4f"%(bad,jump_e,jump_u))
# Theorem 3: exchangeable units with strongly dependent paths and random lengths
def unit():
    T=int(rng.integers(40,300)); t=np.arange(1,T+1); bias=rng.normal()*15; e=np.cumsum(rng.normal(size=T))*1.5; return T,np.clip(np.minimum(125,T-t)+bias+e+rng.standard_t(2,size=T)*3,0,125)
L=10
for n,al in ((20,.1),(50,.1),(50,.05),(99,.2)):
    f=0; R=4000
    for _ in range(R):
        us=[unit() for _ in range(n+1)]; th=np.array([p[:max(1,T-L)].min() for T,p in us]); k=math.ceil((n+1)*(1-al)); f+=th[-1]>np.sort(th[:-1])[k-1]
    print("Theorem 3: n=%d alpha=%.2f: failure rate %.4f (bounds %.4f to %.2f; standard error %.4f)"%(n,al,f/R,al-1/(n+1),al,math.sqrt(al*(1-al)/R)))
# Corollary 1 and Proposition 4
viol=0; pred=[]; meas=[]
for _ in range(400):
    n=60; T=rng.integers(80,300,n); e=rng.normal(5,8,n); b=rng.choice([0,20.]); P=[np.maximum(0,T[i]-np.arange(1,T[i]+1)+e[i]+b) for i in range(n)]; th=np.array([p[:T[i]-L].min() for i,p in enumerate(P)]); sn=np.array([p[int(rng.integers(max(0,T[i]-L-30),T[i]-L))] for i,p in enumerate(P)]); c=np.arange(n//2); k=math.ceil((len(c)+1)*.9); a,s=np.sort(th[c])[k-1],np.sort(sn[c])[k-1]; viol+=a>s
    r=[T[i]-1-int(np.flatnonzero(P[i]<=a)[0]) for i in range(n//2,n) if th[i]<=a]; ee=[e[i] for i in range(n//2,n) if th[i]<=a]; pred.append(L+np.sort(e[c])[k-1]-np.mean(ee)); meas.append(np.mean(r))
print("Corollary 1: threshold of the path rule above that of the snapshot rule in %d of 400 trials"%viol); print("Proposition 4: unused life predicted %.2f, measured %.2f (mean of 400 trials, with and without a constant bias of 20), largest difference %.2f"%(np.mean(pred),np.mean(meas),np.max(np.abs(np.array(pred)-meas))))
