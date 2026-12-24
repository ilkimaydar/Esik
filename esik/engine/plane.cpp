// plane.cpp: exact plane queries over stored machine states (optimised engine; AVX-512, AVX2 or plain C++ chosen at compile time).
// Answer of a query q (state of a machine), K, excluded unit ex:
//   h = K-th smallest distance from q to a state of a unit other than ex;  members = states with distance <= h (ties included);
//   weights 1 (kern 0) or 1 - d^2/h^2 (kern 1);  weighted least-squares plane  y ~ b0 + b.(s - q)  with ridge lam on b;  answer b0.
// Methods: scan (one query, or many queries in cache blocks); search over leaf boxes in up to three levels of 64 (cold, or warm: radius of the
// previous cycle plus the step of the machine); list: leaves that can matter while the machine stays within rho of an anchor are kept.
// Exactness: a computed box distance never exceeds the computed distance of a state in the box (rounding is monotone, same order of operations),
// and a search with radius R is accepted only if at least K usable states lie within R; otherwise R is doubled.
// All methods share gather(), select() and fit(). No fused multiply-add in distances: values equal those of NumPy float32.
// Build: g++ -O3 -march=native -ffp-contract=off -fopenmp-simd -std=c++17 -shared -fPIC -o libplane.so plane.cpp
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <ctime>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#ifndef LEAF
#define LEAF 32
#endif
#define MAXD 24
#define BIGR 1e30f   // radius of an unlimited search (squared); below the distance of the padded lanes (1e18 per coordinate), which are therefore never collected
typedef std::vector<float> VF; typedef std::vector<int32_t> VI;
static inline double cpu(){ timespec t; clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t); return t.tv_sec+1e-9*t.tv_nsec; }
template<class T> struct Arr{ T*p=nullptr; size_t n=0; void need(size_t m){ if(m>n){ size_t k=std::max(m,2*n); T*q=(T*)aligned_alloc(64,((k*sizeof(T)+63)/64)*64); if(p){ std::memcpy(q,p,n*sizeof(T)); free(p);} p=q; n=k; } } ~Arr(){ free(p);} T&operator[](size_t i){return p[i];} };
struct Lev{ int n=0,pad=0; Arr<float> lo,hi; };
struct Lib{ int64_t N; int D,nleaf,nnode,U; float*X=nullptr; VF lo,hi; VI ncnt; std::vector<int64_t> nu; std::vector<Lev*> lev; ~Lib(){ free(X); for(auto*l:lev) delete l; } // X: per leaf (D+2) rows of LEAF: coordinates, label, unit id (as int bits)
  inline const float* leaf(int f)const{ return X+(size_t)f*(D+2)*LEAF; } };
struct Cand{ Arr<float> d2,y,t; Arr<float> z[MAXD]; int n=0; int64_t nd=0,nn=0,na=0,nr=0; VI ring; VF rmin; void need(int D,int m){ if((size_t)m>d2.n){ d2.need(m); y.need(m); for(int d=0;d<D;d++) z[d].need(m);} } };
#if defined(__AVX2__) && !defined(__AVX512F__)
static int32_t PT[256][8]; static bool pt_init(){ for(int m=0;m<256;m++){ int k=0; for(int i=0;i<8;i++) if(m>>i&1) PT[m][k++]=i; for(;k<8;k++) PT[m][k]=0; } return true; } static bool pt_ok=pt_init();
#endif
// append the states of one leaf with d2 <= ub2 and unit != ex
template<int DD> static inline void gatherT(const float*x,const float*q,int Dr,float ub2,int ex,Cand&C){ const int D=DD>0?DD:Dr; C.need(D,C.n+LEAF+16); int n=C.n; C.nd+=LEAF;
#if defined(__AVX512F__)
  const __m512 ub=_mm512_set1_ps(ub2); const __m512i e=_mm512_set1_epi32(ex);
  for(int i=0;i<LEAF;i+=16){ __m512 t[MAXD]; t[0]=_mm512_sub_ps(_mm512_load_ps(x+i),_mm512_set1_ps(q[0])); __m512 s=_mm512_mul_ps(t[0],t[0]); for(int d=1;d<D;d++){ t[d]=_mm512_sub_ps(_mm512_load_ps(x+d*LEAF+i),_mm512_set1_ps(q[d])); s=_mm512_add_ps(s,_mm512_mul_ps(t[d],t[d])); }
    __mmask16 m=_mm512_cmp_ps_mask(s,ub,_CMP_LE_OQ)&_mm512_cmpneq_epi32_mask(_mm512_load_si512(x+(D+1)*LEAF+i),e); if(!m) continue; _mm512_storeu_ps(C.d2.p+n,_mm512_maskz_compress_ps(m,s)); _mm512_storeu_ps(C.y.p+n,_mm512_maskz_compress_ps(m,_mm512_load_ps(x+D*LEAF+i))); for(int d=0;d<D;d++) _mm512_storeu_ps(C.z[d].p+n,_mm512_maskz_compress_ps(m,t[d])); n+=__builtin_popcount(m); }
#elif defined(__AVX2__)
  const __m256 ub=_mm256_set1_ps(ub2); const __m256i e=_mm256_set1_epi32(ex);
  for(int i=0;i<LEAF;i+=8){ __m256 t[MAXD]; t[0]=_mm256_sub_ps(_mm256_load_ps(x+i),_mm256_set1_ps(q[0])); __m256 s=_mm256_mul_ps(t[0],t[0]); for(int d=1;d<D;d++){ t[d]=_mm256_sub_ps(_mm256_load_ps(x+d*LEAF+i),_mm256_set1_ps(q[d])); s=_mm256_add_ps(s,_mm256_mul_ps(t[d],t[d])); }
    int m=_mm256_movemask_ps(_mm256_andnot_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_load_si256((const __m256i*)(x+(D+1)*LEAF+i)),e)),_mm256_cmp_ps(s,ub,_CMP_LE_OQ))); if(!m) continue; const __m256i p=_mm256_loadu_si256((const __m256i*)PT[m]); _mm256_storeu_ps(C.d2.p+n,_mm256_permutevar8x32_ps(s,p)); _mm256_storeu_ps(C.y.p+n,_mm256_permutevar8x32_ps(_mm256_load_ps(x+D*LEAF+i),p)); for(int d=0;d<D;d++) _mm256_storeu_ps(C.z[d].p+n,_mm256_permutevar8x32_ps(t[d],p)); n+=__builtin_popcount(m); }
#else
  const int32_t*un=(const int32_t*)(x+(D+1)*LEAF); for(int i=0;i<LEAF;i++){ float s=0; float t[MAXD]; for(int d=0;d<D;d++){ t[d]=x[d*LEAF+i]-q[d]; s=d?s+t[d]*t[d]:t[d]*t[d]; } if(s<=ub2&&un[i]!=ex){ C.d2.p[n]=s; C.y.p[n]=x[D*LEAF+i]; for(int d=0;d<D;d++) C.z[d].p[n]=t[d]; n++; } }
#endif
  C.n=n; }
typedef void(*GF)(const float*,const float*,int,float,int,Cand&);
static GF pick(int D){ switch(D){ case 2:return gatherT<2>;case 3:return gatherT<3>;case 4:return gatherT<4>;case 5:return gatherT<5>;case 6:return gatherT<6>;case 7:return gatherT<7>;case 8:return gatherT<8>;case 9:return gatherT<9>;case 10:return gatherT<10>;case 11:return gatherT<11>;case 12:return gatherT<12>;case 13:return gatherT<13>; default:return gatherT<0>; } }
static inline void boxd(const float*lo,const float*hi,const float*q,int D,float&mn,float&mx){ float a=0,b=0; for(int d=0;d<D;d++){ float l=lo[d]-q[d],h=q[d]-hi[d]; float u=std::max(0.f,std::max(l,h)); a+=u*u; float f=std::max(-l,-h); b+=f*f; } mn=std::sqrt(a); mx=std::sqrt(b); }
static const float SL=2e-6f*8; static inline float up(float v){ return v*(1+SL)+1e-6f; } static inline float dn(float v){ return v*(1-SL)-1e-6f; }
static inline float dist(const float*a,const float*b,int D){ double s=0; for(int d=0;d<D;d++){ double t=(double)a[d]-b[d]; s+=t*t; } return (float)std::sqrt(s); }
// K-th smallest of the gathered squared distances; lb2: value known to be <= the answer (or 0)
static float select(Cand&C,int K,float lb2){ const float*d=C.d2.p; const int n=C.n; C.t.need(n+16); float*t=C.t.p; int c=0,k=0;
#if defined(__AVX512F__)
  const __m512 l=_mm512_set1_ps(lb2); int i=0; for(;i+16<=n;i+=16){ __m512 v=_mm512_loadu_ps(d+i); __mmask16 m=_mm512_cmp_ps_mask(v,l,_CMP_GE_OQ); _mm512_storeu_ps(t+k,_mm512_maskz_compress_ps(m,v)); int p=__builtin_popcount(m); k+=p; c+=16-p; } for(;i<n;i++){ if(d[i]>=lb2) t[k++]=d[i]; else c++; }
#else
  for(int i=0;i<n;i++){ t[k]=d[i]; int g=d[i]>=lb2; k+=g; c+=1-g; }
#endif
  if(K-c<1||K-c>k){ std::memcpy(t,d,4*(size_t)n); std::nth_element(t,t+K-1,t+n); return t[K-1]; } std::nth_element(t,t+(K-c-1),t+k); return t[K-c-1]; }
typedef double v8 __attribute__((vector_size(64)));
static inline double hsum(v8 a){ double r=0; for(int i=0;i<8;i++) r+=a[i]; return r; }
static inline double dot(const double*a,const double*b,int m){
#if defined(__AVX512F__)
  __m512d s0=_mm512_setzero_pd(),s1=s0,s2=s0,s3=s0; int i=0; for(;i+32<=m;i+=32){ s0=_mm512_fmadd_pd(_mm512_load_pd(a+i),_mm512_load_pd(b+i),s0); s1=_mm512_fmadd_pd(_mm512_load_pd(a+i+8),_mm512_load_pd(b+i+8),s1); s2=_mm512_fmadd_pd(_mm512_load_pd(a+i+16),_mm512_load_pd(b+i+16),s2); s3=_mm512_fmadd_pd(_mm512_load_pd(a+i+24),_mm512_load_pd(b+i+24),s3); } for(;i<m;i+=8) s0=_mm512_fmadd_pd(_mm512_load_pd(a+i),_mm512_load_pd(b+i),s0); return _mm512_reduce_add_pd(_mm512_add_pd(_mm512_add_pd(s0,s1),_mm512_add_pd(s2,s3)));
#else
  v8 s0={},s1={},s2={},s3={}; const v8*x=(const v8*)a,*y=(const v8*)b; int k=m/8,i=0; for(;i+4<=k;i+=4){ s0+=x[i]*y[i]; s1+=x[i+1]*y[i+1]; s2+=x[i+2]*y[i+2]; s3+=x[i+3]*y[i+3]; } for(;i<k;i++) s0+=x[i]*y[i]; return hsum((s0+s1)+(s2+s3));
#endif
}
// weighted plane from the gathered states (blocks of 256 states, sums in double precision)
static void fit(Cand&C,int D,float h2,int kern,double lam,double*out){ const int n=C.n,B=256; const float*d2=C.d2.p,*y=C.y.p; const float ih=h2>0?1.f/h2:0.f; int64_t cnt=0; static thread_local double Z[MAXD][256] __attribute__((aligned(64))),W[MAXD][256] __attribute__((aligned(64))),w[256] __attribute__((aligned(64))),u[256] __attribute__((aligned(64))),wu[256] __attribute__((aligned(64))),one[256] __attribute__((aligned(64)));
  for(int i=0;i<B;i++) one[i]=1; double sw=0,sy=0,syy=0,s[MAXD],S[MAXD][MAXD],b[MAXD]; for(int d=0;d<D;d++){ s[d]=0;b[d]=0; for(int e=0;e<D;e++) S[d][e]=0; }
  for(int i0=0;i0<n;i0+=B){ const int m=std::min(B,n-i0),mp=(m+7)/8*8; int c=0; const float*dd=d2+i0,*yy=y+i0;
    float fw[256] __attribute__((aligned(64))),fc=0; const float k0= kern? ih:0.f;
#pragma omp simd reduction(+:fc)
    for(int i=0;i<m;i++){ float in= dd[i]<=h2? 1.f:0.f; fc+=in; fw[i]= dd[i]<=h2? 1.f-dd[i]*k0:0.f; }
    c=(int)fc;
#pragma omp simd
    for(int i=0;i<m;i++){ w[i]=fw[i]; u[i]=yy[i]; wu[i]=w[i]*u[i]; }
    for(int i=m;i<mp;i++) w[i]=u[i]=wu[i]=0; cnt+=c; sw+=dot(w,one,mp); sy+=dot(wu,one,mp); syy+=dot(wu,u,mp);
    for(int d=0;d<D;d++){ const float*zd=C.z[d].p+i0; double*a=Z[d],*g=W[d];
#pragma omp simd
      for(int i=0;i<m;i++){ a[i]=zd[i]; g[i]=w[i]*a[i]; }
      for(int i=m;i<mp;i++) a[i]=g[i]=0; s[d]+=dot(g,one,mp); b[d]+=dot(wu,a,mp); for(int e=0;e<=d;e++) S[e][d]+=dot(W[e],a,mp); } }
  if(!(sw>0)){ double a=0,q=0; int64_t c=0; for(int i=0;i<n;i++) if(d2[i]<=h2){ a+=y[i]; q+=(double)y[i]*y[i]; c++; } a/=std::max<int64_t>(1,c); out[0]=out[1]=a; out[2]=std::sqrt(std::max(0.0,q/std::max<int64_t>(1,c)-a*a)); out[3]=(double)c; for(int d=0;d<D;d++) out[4+d]=0; out[4+D]=std::sqrt((double)h2); return; }   // all members at the same distance: every tapered weight is zero, the answer is their plain mean
  double my=sy/sw,A[MAXD][MAXD],mz[MAXD],c0[MAXD]; for(int d=0;d<D;d++) mz[d]=s[d]/sw; for(int d=0;d<D;d++){ for(int e=d;e<D;e++){ double v=S[d][e]-sw*mz[d]*mz[e]; A[d][e]=A[e][d]=v; } b[d]-=sw*mz[d]*my; c0[d]=b[d]; } for(int d=0;d<D;d++) A[d][d]+=lam*sw;
  bool ok=sw>0; for(int a=0;a<D&&ok;a++) for(int c=0;c<=a;c++){ double v=A[a][c]; for(int j=0;j<c;j++) v-=A[a][j]*A[c][j]; if(a==c){ if(!(v>0)){ok=false;break;} A[a][a]=std::sqrt(v);} else A[a][c]=v/A[c][c]; }
  double val=my,rs=syy-sw*my*my; if(ok){ for(int a=0;a<D;a++){ double v=b[a]; for(int j=0;j<a;j++) v-=A[a][j]*b[j]; b[a]=v/A[a][a]; } for(int a=D-1;a>=0;a--){ double v=b[a]; for(int j=a+1;j<D;j++) v-=A[j][a]*b[j]; b[a]=v/A[a][a]; } for(int a=0;a<D;a++){ val-=b[a]*mz[a]; rs-=b[a]*c0[a]; } } else for(int a=0;a<D;a++) b[a]=0;
  out[0]=val; out[1]=my; out[2]=std::sqrt(std::max(0.0,rs/sw)); out[3]=(double)cnt; for(int a=0;a<D;a++) out[4+a]=b[a]; out[4+D]=std::sqrt((double)h2); }
static int g_block=262144;
extern "C" {
void set_block(int bytes){ g_block=bytes; } // cache block of the batched scan
void lib_free(Lib*B){ delete B; }
int64_t lib_bytes(Lib*B){ return (int64_t)B->nleaf*(B->D+2)*LEAF*4+B->lo.size()*8+B->ncnt.size()*4; }
Lib* lib_build(const float*S,const float*y,const int32_t*unit,int64_t N,int D){ Lib*B=new Lib; B->N=N; B->D=D; int L=0; while(((N+(1LL<<L)-1)>>L)>LEAF) L++; const int F=1<<L; B->nleaf=F; B->nnode=2*F; std::vector<int32_t> id(N); for(int64_t i=0;i<N;i++) id[i]=(int32_t)i; B->lo.assign((size_t)2*F*D,0); B->hi.assign((size_t)2*F*D,0); B->ncnt.assign(2*F,0); std::vector<int64_t> b(2*F),e(2*F); b[1]=0;e[1]=N;
  for(int v=1;v<2*F;v++){ float*l=&B->lo[(size_t)v*D],*h=&B->hi[(size_t)v*D]; for(int d=0;d<D;d++){l[d]=INFINITY;h[d]=-INFINITY;} for(int64_t i=b[v];i<e[v];i++) for(int d=0;d<D;d++){ float x=S[(size_t)id[i]*D+d]; l[d]=std::min(l[d],x); h[d]=std::max(h[d],x);} B->ncnt[v]=(int32_t)(e[v]-b[v]); if(v<F){ int sd=0; float w=-1; for(int d=0;d<D;d++) if(h[d]-l[d]>w){w=h[d]-l[d];sd=d;} int64_t m=(b[v]+e[v])/2; std::nth_element(id.begin()+b[v],id.begin()+m,id.begin()+e[v],[&](int32_t p,int32_t q){return S[(size_t)p*D+sd]<S[(size_t)q*D+sd];}); b[2*v]=b[v];e[2*v]=m;b[2*v+1]=m;e[2*v+1]=e[v]; } }
  size_t sz=(size_t)F*(D+2)*LEAF; B->X=(float*)aligned_alloc(64,sz*4); for(int f=0;f<F;f++){ float*x=B->X+(size_t)f*(D+2)*LEAF; int c=0; for(int64_t i=b[F+f];i<e[F+f];i++,c++){ size_t s=id[i]; for(int d=0;d<D;d++) x[d*LEAF+c]=S[s*D+d]; x[D*LEAF+c]=y[s]; std::memcpy(&x[(D+1)*LEAF+c],&unit[s],4); } for(;c<LEAF;c++){ for(int d=0;d<D;d++) x[d*LEAF+c]=1e18f; x[D*LEAF+c]=0; int32_t mm=-2; std::memcpy(&x[(D+1)*LEAF+c],&mm,4);} }
  { int n=F; const float*lo=&B->lo[(size_t)F*D],*hi=&B->hi[(size_t)F*D]; std::vector<float> pl,ph; for(;;){ Lev*V=new Lev; V->n=n; V->pad=(n+15)/16*16; V->lo.need((size_t)V->pad*D); V->hi.need((size_t)V->pad*D); for(size_t i=0;i<(size_t)V->pad*D;i++){ V->lo.p[i]=1e18f; V->hi.p[i]=-1e18f; } for(int i=0;i<n;i++) for(int d=0;d<D;d++){ V->lo.p[(size_t)d*V->pad+i]=lo[(size_t)i*D+d]; V->hi.p[(size_t)d*V->pad+i]=hi[(size_t)i*D+d]; } B->lev.push_back(V); if(n<=1024) break; int g=(n+63)/64; std::vector<float> nl((size_t)g*D,INFINITY),nh((size_t)g*D,-INFINITY); for(int i=0;i<n;i++) for(int d=0;d<D;d++){ float&a=nl[(size_t)(i/64)*D+d],&c=nh[(size_t)(i/64)*D+d]; a=std::min(a,lo[(size_t)i*D+d]); c=std::max(c,hi[(size_t)i*D+d]); } pl.swap(nl); ph.swap(nh); lo=pl.data(); hi=ph.data(); n=g; } }
  int mu=0; for(int64_t i=0;i<N;i++) mu=std::max(mu,unit[i]+1); B->U=mu; B->nu.assign(mu,0); for(int64_t i=0;i<N;i++) B->nu[unit[i]]++; return B; }
}
struct Mon{ float qa[MAXD],qp[MAXD]; float ha=0,hp=0; bool on=false; VI leaf; VF amin; };
// indices i in [a,b) of one level whose box distance (squared) is <= R2
static inline void boxes(const Lev&L,int D,const float*q,int a,int b,float R2,VI&out,VF*dst){ const int P=L.pad;
#if defined(__AVX512F__)
  const __m512 r=_mm512_set1_ps(R2),zero=_mm512_setzero_ps(); for(int i=a;i<b;i+=16){ __m512 s=zero; for(int d=0;d<D;d++){ __m512 v=_mm512_set1_ps(q[d]); __m512 u=_mm512_max_ps(zero,_mm512_max_ps(_mm512_sub_ps(_mm512_load_ps(L.lo.p+(size_t)d*P+i),v),_mm512_sub_ps(v,_mm512_load_ps(L.hi.p+(size_t)d*P+i)))); s= d? _mm512_add_ps(s,_mm512_mul_ps(u,u)):_mm512_mul_ps(u,u); } unsigned m=_mm512_cmp_ps_mask(s,r,_CMP_LE_OQ); if(!m) continue; float t[16] __attribute__((aligned(64))); if(dst) _mm512_store_ps(t,s); while(m){ int k=__builtin_ctz(m); m&=m-1; out.push_back(i+k); if(dst) dst->push_back(std::sqrt(t[k])); } }
#else
  for(int i=a;i<b;i+=16){ float s[16]; for(int k=0;k<16;k++) s[k]=0; for(int d=0;d<D;d++){ const float v=q[d]; const float*l=L.lo.p+(size_t)d*P+i,*h=L.hi.p+(size_t)d*P+i;
#pragma omp simd
      for(int k=0;k<16;k++){ float u=std::max(0.f,std::max(l[k]-v,v-h[k])); s[k]+=u*u; } } for(int k=0;k<16;k++) if(s[k]<=R2){ out.push_back(i+k); if(dst) dst->push_back(std::sqrt(s[k])); } }
#endif
}
static void leaves(const Lib&B,Cand&C,const float*q,float R,bool wantd){ static thread_local VI cur,nxt; const float R2=R*R*(1+4e-7f); const int nl=B.lev.size(); C.ring.clear(); C.rmin.clear(); const Lev&T=*B.lev[nl-1]; C.nn+=T.n; if(nl==1){ boxes(T,B.D,q,0,T.n,R2,C.ring,wantd?&C.rmin:nullptr); return; } cur.clear(); boxes(T,B.D,q,0,T.n,R2,cur,nullptr); for(int l=nl-2;l>=0;l--){ const Lev&V=*B.lev[l]; VI&o= l? nxt:C.ring; if(l) nxt.clear(); for(int g:cur){ int a=g*64,b=std::min(V.n,a+64); C.nn+=b-a; boxes(V,B.D,q,a,b,R2,o,(l==0&&wantd)?&C.rmin:nullptr); } if(l) cur.swap(nxt); } }
static void leaves_old(const Lib&B,Cand&C,const float*q,float R){ int st[128],sp=0; st[sp++]=1; C.ring.clear(); C.rmin.clear(); const int D=B.D; while(sp){ int v=st[--sp]; float a,b; boxd(&B.lo[(size_t)v*D],&B.hi[(size_t)v*D],q,D,a,b); C.nn++; if(dn(a)>R) continue; if(v>=B.nleaf){ C.ring.push_back(v-B.nleaf); C.rmin.push_back(a);} else { st[sp++]=2*v+1; st[sp++]=2*v; } } }
// upper bound of the K-th distance without history: smallest node around q that holds K usable states, then the K-th distance inside its nearest leaves
static float coldub(const Lib&B,GF G,Cand&C,const float*q,int K,int ex){ const int D=B.D; int64_t own= ex>=0? B.nu[ex]:0; int v=1; while(v<B.nleaf){ float a,b,c,d; int l=2*v,r=l+1; boxd(&B.lo[(size_t)l*D],&B.hi[(size_t)l*D],q,D,a,b); boxd(&B.lo[(size_t)r*D],&B.hi[(size_t)r*D],q,D,c,d); int w=(a<c||(a==c&&b<=d))?l:r; if(B.ncnt[w]-own<K) break; v=w; } int a0=v,b0=v; while(a0<B.nleaf){a0*=2;b0=2*b0+1;} C.n=0; for(int f=a0;f<=b0;f++) G(B.leaf(f-B.nleaf),q,D,BIGR,ex,C); float h2=select(C,K,0); return up(std::sqrt(h2)); }
static inline float answer(Cand&C,int D,int K,float lb2,int kern,double lam,double*out){ float h2=select(C,K,lb2); fit(C,D,h2,kern,lam,out); return std::sqrt(h2); }
extern "C" {
// method 0 scan cold, 1 scan warm, 2 tree cold, 3 tree warm, 4 list. seq: machine id of each query (consecutive cycles of a machine are adjacent)
void run(Lib*Bp,const float*Q,const int32_t*seq,const int32_t*ex,int64_t m,int K,int kern,double lam,int method,float rho,double*out,double*stats){ const Lib&B=*Bp; const int D=B.D,w=D+5; GF G=pick(D); Cand C; Mon S; double t0=cpu(); float hp=-1;
  for(int64_t i=0;i<m;i++){ const float*q=Q+i*D; if(i==0||seq[i]!=seq[i-1]){ S.on=false; hp=-1; } const float st= hp>=0? dist(q,q-D,D):0; float full= hp>=0? up(hp+st):-1, ub= hp>=0? std::min(full,up(hp*1.01f+0.15f*st)):-1, lb= hp>=0? std::max(0.f,hp*0.985f-0.15f*st):0; double*o=out+i*w; C.n=0; float h;
    if(method<=1){ float u2= (method==1&&full>0)? up(full*full):BIGR; for(int f=0;f<B.nleaf;f++) G(B.leaf(f),q,D,u2,ex[i],C); h=answer(C,D,K,method==1?dn(lb*lb):0,kern,lam,o); }
    else if(method<=3||!S.on||dist(q,S.qa,D)>rho){ if(ub<0||method==2){ ub=coldub(B,G,C,q,K,ex[i]); lb=0; } float u2; int nl; for(;;){ C.n=0; const float Rl= method==4? ub+2*rho:ub; leaves(B,C,q,Rl,method==4); u2=ub*ub; nl=C.ring.size(); if(method==4){ for(int j=0;j<nl;j++) if(C.rmin[j]<=up(ub)) G(B.leaf(C.ring[j]),q,D,u2,ex[i],C); } else for(int j=0;j<nl;j++) G(B.leaf(C.ring[j]),q,D,u2,ex[i],C); if(C.n>=K) break; C.nr++; ub= (full>ub&&method!=2)? full:2*ub; lb=0; } h=answer(C,D,K,dn(lb*lb),kern,lam,o);
      if(method==4){ C.na++; std::memcpy(S.qa,q,4*D); S.ha=h; S.on=true; S.leaf.clear(); S.amin.clear(); const float R=up(h+2*rho); for(int j=0;j<nl;j++) if(dn(C.rmin[j])<=R){ S.leaf.push_back(C.ring[j]); S.amin.push_back(dn(C.rmin[j])); } } }
    else { const float de=up(dist(q,S.qa,D)); full=std::min(full,up(S.ha+de)); ub=std::min(ub,full); const int nl=S.leaf.size(); for(;;){ C.n=0; const float u2=ub*ub,lim=up(ub+de); for(int j=0;j<nl;j++) if(S.amin[j]<=lim) G(B.leaf(S.leaf[j]),q,D,u2,ex[i],C); if(C.n>=K) break; C.nr++; ub=full; full*=1.0001f; lb=0; } h=answer(C,D,K,lb>0?dn(lb*lb):0,kern,lam,o); }
    hp=h; } stats[0]=cpu()-t0; stats[1]=(double)C.nd; stats[2]=(double)C.nn; stats[3]=(double)C.na; stats[4]=(double)C.nr; }
// warm scan of many machines at once: leaves in cache blocks (set_block), all machines per block. hub: upper bounds of the K-th distances (<0 unknown)
void run_batch(Lib*Bp,const float*Q,const int32_t*ex,const float*hub,int64_t nb,int K,int kern,double lam,double*out,double*stats){ const Lib&B=*Bp; const int D=B.D,w=D+5; GF G=pick(D); std::vector<Cand> C(nb); double t0=cpu(); const int blk=std::max(1,(int)(g_block/((D+2)*LEAF*4))); VF u2(nb); for(int64_t j=0;j<nb;j++){ float r= hub[j]>0? hub[j]:coldub(B,G,C[j],Q+j*D,K,ex[j]); u2[j]=up(r*r); C[j].n=0; } for(int f0=0;f0<B.nleaf;f0+=blk){ const int f1=std::min(B.nleaf,f0+blk); for(int64_t j=0;j<nb;j++) for(int f=f0;f<f1;f++) G(B.leaf(f),Q+j*D,D,u2[j],ex[j],C[j]); } for(int64_t j=0;j<nb;j++) answer(C[j],D,K,0,kern,lam,out+j*w); stats[0]=cpu()-t0; stats[1]=0; for(auto&c:C) stats[1]+=(double)c.nd; }
}
