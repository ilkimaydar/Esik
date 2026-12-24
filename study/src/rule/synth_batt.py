# synthetic cells, only to test the code path of the battery part (never a result)
def _syn(n,seed,names):
    rng=np.random.default_rng(seed); hs=[]
    for i in range(n):
        T=int(rng.integers(120,260)); t=np.arange(1,T+30); p=rng.uniform(1.5,4); d=(t/T)**p; c=rng.normal(0,.01); X=np.c_[1.1*(1-.2*d)*(1+c)+rng.normal(0,.002,len(t)),1.1*(1-.2*d)*(1+c)+rng.normal(0,.003,len(t)),.017*(1+.3*d)+rng.normal(0,.0002,len(t)),32+3*d+rng.normal(0,.5,len(t)),28+rng.normal(0,.5,len(t)),36+5*d+rng.normal(0,.5,len(t)),10+3*d+rng.normal(0,.2,len(t))]; X[rng.integers(0,len(t),3),3]=np.nan; X[rng.integers(0,len(t),2),6]=60
        b=np.flatnonzero(X[:,0]<=.88); e,rl=L.life_label(X[:,0]/1.1) if i%2 else L.life_label(X[:max(70,(b[0]-3 if len(b) else len(X))),0]/1.1); X=X if i%2 else X[:max(70,(b[0]-3 if len(b) else len(X)))]; hs.append(L.History(f"S_b{1+i%3}c{i}",t[:len(X)],X,rl!="none",e,f"b{1+i%3}",True,dict(last_soh=float(X[-1,0]/1.1),label_rule=rl,policy=f"{3+i//2*.2:.1f}C(40%)-{4+i%5}C")))
    return hs,names,dict(note="synthetic test data")
load_matr=lambda: _syn(int(os.environ.get("RUL_SYN","40")),1,list(L.MATR_FEATS)); load_hust=lambda: _syn(int(os.environ.get("RUL_SYN","40")),2,["qd","qc","ir","temp_mean","tmin","temp_max","t_chg"])
