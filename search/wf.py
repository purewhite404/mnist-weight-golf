
import os,sys
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np,ctypes,time,json
from math import comb,log2
from scipy.optimize import minimize
from feat2 import fit
lib=ctypes.CDLL("./sb.so");fp=np.ctypeslib.ndpointer(np.float32,flags="C");ip=np.ctypeslib.ndpointer(np.int32,flags="C")
lib.sa.restype=None;lib.sa.argtypes=[ctypes.c_int,ctypes.c_int,fp,fp,fp,ip,ctypes.c_long,ctypes.c_double,ctypes.c_double];lib.init.argtypes=[ctypes.c_uint64]
CH=np.array([q for q in range(32,127) if q not in(34,92)])
def table(b,ne,th):
    if b>1000:
        lv={1001:[-1,1],1002:[-1,0,1],1003:[-3,-1,1,3]}[b];q=len(lv);x=np.arange(q**10);return np.stack([np.array(lv,np.float32)[x//q**i%q] for i in range(10)],1)
    if b==0:return -(CH[:,None].astype(np.int64)**np.arange(11,21)/2.**63)
    u=np.uint64;x=np.arange(2**b,dtype=u)+u(1);o=[];st=lambda x:x*u(6364136223846793005)+u(1442695040888963407)
    for _ in range(5):x=st(x)
    for _ in range(10):x=st(x);o.append(x.astype(np.int64)/2.**63)
    U=np.stack(o,1);U=np.where(np.abs(U)<th,0,U)
    if ne:x=st(x);U=U*2.**-((x>>u(60)).astype(float)*ne/16)[:,None]
    return U
def main(n,b,ne,th,seed,T):
    t0=time.time()
    if b==0:
        Z=np.load("f57d.npz");F=[Z[k][:,:n] for k in "abc"];sel=0
    else:
        Z=np.load(os.environ["FS"]+".npz");ix=json.load(open(os.environ["FS"]+".json"))[str(n)];F=[Z[k][:,ix] for k in "abc"];sd=F[0].std(0) if ne==9 else np.ones(n,np.float32);sd[sd<1e-6]=1;F=[f/sd for f in F];sel=log2(comb(Z['a'].shape[1],n))
    y3=[Z[k] for k in("ya","yb","yc")]
    pm=np.random.default_rng(0).permutation(60000);tr,va=pm[:15000],pm[50000:];A=np.ascontiguousarray(F[0][tr]);y=y3[0][tr];N=len(A);O=np.eye(10,dtype=np.float32)[y];I=np.arange(N)
    C0=table(b,ne,th).astype(np.float32);C=C0-C0.mean(1,keepdims=True);K=len(C);CTb=np.ascontiguousarray(C.T)
    def pr(z):
        z=z-z.max(1,keepdims=True);e=np.exp(z);s=e.sum(1);return e/s[:,None],float((np.log(s)-z[I,y]).mean())
    def L(w):
        W=w.reshape(n,10).astype(np.float32);p,l=pr(A@W);return l+5e-4*float((W**2).sum()),(A.T@(p-O)/N+1e-3*W).ravel().astype(float)
    W0=minimize(L,np.zeros(n*10),jac=True,method="L-BFGS-B",options=dict(maxiter=200)).x.reshape(n,10).astype(np.float32)
    def quad(W):
        p,l=pr(A@W);g=(A.T@(p-O)/N).ravel().astype(np.float32);H=np.empty((n,10,n,10),np.float32)
        for a in range(10):
            for q in range(a,10):
                h=(A*(p[:,a]*((a==q)-p[:,q]))[:,None]).T@A/N;H[:,a,:,q]=h;H[:,q,:,a]=h.T
        return H.reshape(n*10,n*10),g,l
    lib.init(seed*7919+n*131+b+1);r=np.random.default_rng(seed)
    def tune(k,c):
        S=A@C[k];m=np.array([.7,.85,1,1.18,1.4]);l=[pr(S*c*q)[1] for q in m];i=int(np.argmin(l));return c*m[i],l[i]
    mv=int(np.clip(1.2e8/K,40*n,50000));hiT=-2.8 if K<500 else -3.3
    H,g,_=quad(W0);best=None
    for q in(.6,1.,1.6,2.5):
        c=q*np.quantile(np.abs(W0),.9)/np.quantile(np.abs(C),.9);k=r.integers(0,K,n).astype(np.int32);G=(g+H@(c*C[k]-W0).ravel()).astype(np.float32)
        lib.sa(n,K,H,G,(c*CTb).astype(np.float32),k,2*mv,2e-3,1e-6);c2,l=tune(k,c)
        if best is None or l<best[0]:best=(l,k.copy(),c2)
    l,k,c=best;cur=best;lam=1.;it=0
    while time.time()-t0<T:
        it+=1;H,g,l0=quad(c*C[k]);cand=None;ct=(c*CTb).astype(np.float32)
        for q in range(4):
            lm=lam*[.4,1,2.5,1][q];k2=k.copy();lib.sa(n,K,((1+lm)*H).astype(np.float32),g.copy(),ct,k2,mv,10**r.uniform(-5 if K>500 else -4.3,hiT),1e-7)
            c2,l2=tune(k2,c)
            if (k2!=k).any() and (cand is None or l2<cand[0]):cand=(l2,k2,c2,lm)
        if cand is None:lam=max(.02,lam*.6);continue
        if cand[0]<l0+.003*(1-(time.time()-t0)/T)*r.exponential():l,k,c=cand[:3];lam=min(20,max(.02,cand[3]))
        else:lam=min(20,lam*1.5)
        if cand[0]<cur[0]:cur=(cand[0],cand[1].copy(),cand[2])
    l,k,c=cur;W=C0[k];ac=lambda F,y:round(100*float(((F@W).argmax(1)==y).mean()),2);bk={1001:10,1002:10*log2(3),1003:20}.get(b,b or log2(93))
    d=dict(n=n,b=b,ne=ne,th=th,seed=seed,bits=round(n*bk,1),sel=round(sel,1),total=round(n*bk+sel,1),loss=round(l,4),it=it,val=ac(F[0][va],y3[0][va]),test=ac(F[1],y3[1]),new=ac(F[2],y3[2]),k=k.tolist())
    open(os.environ["OUT"],"a").write(json.dumps(d)+"\n")
if __name__=="__main__":
    for j in sys.argv[2:]:
        n,b,ne,th,sd=j.split(":");main(int(n),int(b),float(ne),float(th),int(sd),float(sys.argv[1]))
