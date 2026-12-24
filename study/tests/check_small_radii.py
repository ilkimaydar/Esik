"""small radii (h^2 far below D * 0.003): all methods must return finite values equal to the reference (finding 8 of the proof check)"""
import numpy as np, sys; import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "rule")); from plane import Library, METHODS; from check_plane import ref
rng=np.random.default_rng(4); bad=tot=0; worst=0.
for so in (None,):
    for trial in range(40):
        D=int(rng.integers(2,11)); U=12; S=(rng.normal(size=(U*60,D))*10.0**rng.uniform(-4,0)+rng.normal(size=D)*5).astype(np.float32); y=rng.random(len(S)).astype(np.float32)*50; un=np.repeat(np.arange(U),60); K=int(rng.integers(D+3,200)); B=Library(S,y,un,so); Q=S[un==3]; R=np.array([ref(S,y,un,q,3,K,.01,1) for q in Q]); g=np.isfinite(R[:,0])
        for m in METHODS:
            o,_=B.run(Q,np.zeros(len(Q)),np.full(len(Q),3),K=K,method=m); tot+=len(Q); bad+=int((~np.isfinite(o[:,0])).sum()+((o[:,3]!=R[:,1])).sum()); worst=max(worst,float(np.abs(o[g,0]-R[g,0]).max()))
        B.free()
print("answers",tot,"not finite or wrong member count",bad,"largest absolute difference of the value %.1e"%worst)
