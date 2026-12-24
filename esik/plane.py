"""Python wrapper of plane.cpp"""
import ctypes, hashlib, numpy as np, os, subprocess
f32=lambda a:np.ascontiguousarray(a,np.float32); i32=lambda a:np.ascontiguousarray(a,np.int32); p=lambda a,t:a.ctypes.data_as(ctypes.POINTER(t)); F,I,Dd,L64=ctypes.c_float,ctypes.c_int32,ctypes.c_double,ctypes.c_int64
METHODS={"scan_cold":0,"scan_warm":1,"tree_cold":2,"tree_warm":3,"list":4}
def build():
    """path of the compiled search; built once per source text and processor into the cache folder of the user"""
    src=os.path.join(os.path.dirname(os.path.abspath(__file__)),"engine","plane.cpp"); cpu=next((x for x in open("/proc/cpuinfo",encoding="utf-8",errors="ignore") if x.startswith("flags")),"") if os.path.isfile("/proc/cpuinfo") else ""
    flags=["-O3","-ffp-contract=off","-fopenmp-simd","-std=c++17","-shared","-fPIC","-march=native",*(["-mprefer-vector-width=512"] if "avx512f" in cpu else [])]
    d=os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"),".cache"),"esik"); so=os.path.join(d,"libplane_%s.so"%hashlib.sha256((open(src,encoding="utf-8").read()+" ".join(flags)+cpu).encode()).hexdigest()[:16])
    if not os.path.isfile(so): os.makedirs(d,exist_ok=True); part="%s.%d"%(so,os.getpid()); subprocess.run([os.environ.get("CXX","g++"),*flags,"-o",part,src],check=True); os.replace(part,so)
    return so
def _load(path=None):
    l=ctypes.CDLL(path or build()); l.lib_build.restype=ctypes.c_void_p; l.lib_bytes.restype=L64; return l
class Library:
    """S: N x D states; y labels; unit ids 0..U-1. Output columns: value, weighted mean label, residual sd, members, slopes (D), radius h"""
    def __init__(s,S,y,unit,so=None):
        s.l=_load(so); S,y,unit=f32(S),f32(y),i32(unit); s.N,s.D=S.shape; s.h=ctypes.c_void_p(s.l.lib_build(p(S,F),p(y,F),p(unit,I),L64(s.N),s.D))
    def run(s,Q,seq=None,ex=None,K=1000,kern=1,lam=0.01,method="list",rho=1.0):
        Q=f32(Q); m=len(Q); seq=i32(np.arange(m) if seq is None else seq); ex=i32(np.full(m,-1) if ex is None else ex); out=np.empty((m,s.D+5)); st=np.zeros(5)
        s.l.run(s.h,p(Q,F),p(seq,I),p(ex,I),L64(m),int(K),int(kern),Dd(lam),METHODS[method],F(rho),p(out,Dd),p(st,Dd)); return out,st
    def batch(s,Q,hub=None,ex=None,K=1000,kern=1,lam=0.01):
        Q=f32(Q); m=len(Q); ex=i32(np.full(m,-1) if ex is None else ex); hub=f32(np.full(m,-1.) if hub is None else hub); out=np.empty((m,s.D+5)); st=np.zeros(5)
        s.l.run_batch(s.h,p(Q,F),p(ex,I),p(hub,F),L64(m),int(K),int(kern),Dd(lam),p(out,Dd),p(st,Dd)); return out,st
    def bytes(s): return s.l.lib_bytes(s.h)
    def free(s): s.l.lib_free(s.h); s.h=None
