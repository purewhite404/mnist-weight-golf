
import os,sys
os.environ["OPENBLAS_NUM_THREADS"]="1";os.environ["OMP_NUM_THREADS"]="1"
import numpy as np,ctypes,time,json
from scipy.optimize import minimize
Z=np.load(os.environ.get("F57","f57.npz"));Atr,Ate,Aq,ytr,yte,yq=[Z[k] for k in("a","b","c","ya","yb","yc")]
lib=ctypes.CDLL("./sa.so");lib.sa.restype=ctypes.c_double
fp=np.ctypeslib.ndpointer(np.float32,flags="C");ip=np.ctypeslib.ndpointer(np.int32,flags="C")
lib.sa.argtypes=[ctypes.c_int,ctypes.c_int,fp,fp,fp,ip,ctypes.c_long,ctypes.c_double,ctypes.c_double];lib.init.argtypes=[ctypes.c_uint64]
CH=np.array([q for q in range(32,127) if q not in(34,92)])
def table(kind,v):
    if kind=="power":
        s=[11,10,12,13,9,14][v];U=CH[:,None].astype(np.int64)**np.arange(s,s+10)
        return -(U/2.**63)
    if kind=="random":return np.random.default_rng(1000+v).uniform(-1,1,(93,10))
    x=CH.astype(np.uint64);u=np.uint64
    st={"mult":lambda x:x*u(0x9E3779B97F4A7C15),"lcg":lambda x:x*u(6364136223846793005)+u(1442695040888963407)}.get(kind)
    if kind=="xorshift":
        def st(x):x=x^(x<<u(13));x=x^(x>>u(7));return x^(x<<u(17))
    o=[]
    for _ in range(4+3*v):x=st(x)
    for _ in range(10):x=st(x);o.append(x.astype(np.int64)/2.**63)
    return np.stack(o,1)
def main(kind,v,seed,T):
    t0=time.time();pm=np.random.default_rng(0).permutation(60000);tr,va=pm[:15000],pm[50000:]
    A=Atr[tr];y=ytr[tr];n=len(A);O=np.eye(10,dtype=np.float32)[y];N=np.arange(n)
    C0=table(kind,v).astype(np.float32);C=C0-C0.mean(1,keepdims=True)
    def pr(z):
        z=z-z.max(1,keepdims=True);e=np.exp(z);s=e.sum(1);return e/s[:,None],float((np.log(s)-z[N,y]).mean())
    def L(w):
        W=w.reshape(57,10).astype(np.float32);p,l=pr(A@W);return l+5e-4*float((W**2).sum()),(A.T@(p-O)/n+1e-3*W).ravel().astype(float)
    W0=minimize(L,np.zeros(570),jac=True,method="L-BFGS-B",options=dict(maxiter=150)).x.reshape(57,10).astype(np.float32)
    def quad(W):
        p,l=pr(A@W);g=(A.T@(p-O)/n).ravel();H=np.empty((57,10,57,10),np.float32)
        for a in range(10):
            for b in range(a,10):
                h=(A*(p[:,a]*((a==b)-p[:,b]))[:,None]).T@A/n;H[:,a,:,b]=h;H[:,b,:,a]=h.T
        return H.reshape(570,570),g,l
    lib.init(seed*7919+v*31+1);r=np.random.default_rng(seed)
    def tune(k,c):
        S=A@C[k];m=np.array([.6,.75,.88,1,1.13,1.33,1.6]);l=[pr(S*c*q)[1] for q in m];i=int(np.argmin(l));return c*m[i],l[i]
    H,g,_=quad(W0);best=None
    for q in(.5,.8,1.2,1.8):
        c=q*np.quantile(np.abs(W0),.9)/np.quantile(np.abs(C),.9)
        for _ in range(2):
            k=r.integers(0,93,57).astype(np.int32);cc=(c*C).astype(np.float32);G=(g+H@(cc[k]-W0).ravel()).astype(np.float32)
            lib.sa(57,93,H.copy(),G,cc,k,150000,3e-3,1e-5);c2,l=tune(k,c)
            if best is None or l<best[0]:best=(l,k.copy(),c2)
    l,k,c=best;cur=(l,k.copy(),c);lam=1.;hist=[round(l,4)];it=0
    while time.time()-t0<T:
        it+=1;H,g,l0=quad(c*C[k]);cand=None
        for q in range(6):
            lm=lam*[.4,1,2.5][q%3];k2=k.copy();cc=(c*C).astype(np.float32);HH=((1+lm)*H).astype(np.float32)
            lib.sa(57,93,HH,g.astype(np.float32).copy(),cc,k2,60000,10**r.uniform(-4.3,-2.8),1e-6)
            c2,l2=tune(k2,c)
            if (k2!=k).any() and (cand is None or l2<cand[0]):cand=(l2,k2,c2,lm)
        if cand is None:lam*=.6;continue
        frac=1-(time.time()-t0)/T
        if cand[0]<l0+.004*frac*r.exponential():l,k,c=cand[:3];lam=min(20,max(.02,cand[3]))
        else:lam=min(20,lam*1.5)
        if cand[0]<cur[0]:cur=(cand[0],cand[1].copy(),cand[2])
    l,k,c=cur;W=C0[k];ac=lambda F,y:round(100*float(((F@W).argmax(1)==y).mean()),2)
    d=dict(kind=kind,v=v,seed=seed,loss=round(l,4),start=hist[0],it=it,val=ac(Atr[va],ytr[va]),test=ac(Ate,yte),new=ac(Aq,yq),key=bytes(CH[k].tolist()).decode())
    print(json.dumps(d),flush=True);open("gen57d.jsonl","a").write(json.dumps(d)+"\n")
if __name__=="__main__":
    for job in sys.argv[2:]:
        a,b,s=job.split(":");main(a,int(b),int(s),float(sys.argv[1]))
