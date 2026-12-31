
import os,sys
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np,json,time
from feat2 import fit
Z=np.load("desk.npz");R=np.load("raw.npz");X=[Z[k] for k in "abc"];Y=[R["d"],R["e"],R["f"]]
def blur(x,k):
    for _ in range(k):
        for ax in(1,2):
            P=np.pad(x,[(1,1) if a==ax else (0,0) for a in range(3)]);s=[slice(None)]*3
            def t(a,b):
                q=list(s);q[ax]=slice(a,b);return P[tuple(q)]
            x=(t(0,-2)+2*t(1,-1)+t(2,None))/4
    return x
def feats(kind,bl,sq):
    ys=[0,1,2,3,-1,-2,-3] if kind=="base" else [0,1,2,3,4,-1,-2,-3,-4];xm=4 if kind=="base" else 5;o=[]
    for A in X:
        q=[]
        for i in range(0,len(A),1000):
            x=blur(np.maximum(A[i:i+1000].astype(float),0),bl)
            if sq:x=np.sqrt(x)
            gy,gx=np.gradient(x,axis=(1,2))
            if kind=="base":
                yy,xy=np.gradient(gy,axis=(1,2));xx=np.gradient(gx,axis=2);M=np.stack([x*yy,x*xx,x*xy,x*(gx-gy)],1)
            else:M=np.stack([gx*gx-gy*gy,2*gx*gy],1)
            F=np.fft.irfftn(M,axes=(2,3));q.append(F[:,:,ys,:xm].reshape(len(x),-1))
        o.append(np.concatenate(q))
    g=o[0].std();return [(a/g).astype(np.float32) for a in o]
pm=np.random.default_rng(0).permutation(60000);tr,va=pm[:20000],pm[50000:];yt=Y[0][tr];O=np.eye(10,dtype=np.float32)[yt];n=len(tr);want=[36,30,26,23,22,19,18,14,10,8]
def select(P,top=60):
    S=[];W=np.zeros((0,10));b=np.zeros(10);used=np.zeros(P.shape[1],bool);Q=np.zeros((n,0),np.float32);res=np.ones(P.shape[1])*n
    while len(S)<top:
        z=(P[:,S]@W+b) if S else np.zeros((n,10));z=z-z.max(1,keepdims=True);p=np.exp(z);p/=p.sum(1,keepdims=True)
        sc=((P.T@(p-O).astype(np.float32))**2).sum(1)/np.maximum(res,.02*n);sc[used]=-1;j=int(np.argmax(sc))
        q=P[:,j]-Q@(Q.T@P[:,j]);q/=np.linalg.norm(q);res-=(P.T@q)**2;Q=np.c_[Q,q.astype(np.float32)];used[j]=True;S.append(j);W,b=fit(P[:,S],yt,np.vstack([W,np.zeros((1,10))]),b,np.ones((len(S),10)),25)
    W,b=fit(P[:,S],yt,np.zeros((top,10)),np.zeros(10),np.ones((top,10)),150);out={}
    while len(S)>8:
        A=P[:,S];s=(W**2).sum(1)/np.diag(np.linalg.inv(A.T@A/n+1e-5*np.eye(len(S))));d=int(np.argmin(s));S.pop(d);W,b=fit(P[:,S],yt,np.delete(W,d,0),b,np.ones((len(S),10)),50)
        if len(S) in want:out[len(S)]=S[:]
    return out
for c in sys.argv[1:]:
    kind,bl,sq=c.split(":");t=time.time();F=feats(kind,int(bl),int(sq));m,s=F[0].mean(0),F[0].std(0)+1e-9;G=[(f-m)/s for f in F];sel=select(G[0][tr].astype(np.float32));r={}
    for k in(36,26,18,14,10,8):
        S=sel[k];nt=pm[:50000];W,b=fit(G[0][nt][:,S],Y[0][nt],np.zeros((k,10)),np.zeros(10),np.ones((k,10)),200)
        r[k]=[round(100*float(((g[:,S]@W+b).argmax(1)==y).mean()),2) for g,y in((G[0][va],Y[0][va]),(G[1],Y[1]),(G[2],Y[2]))]
    nm=c.replace(":","_");np.savez("fs_"+nm+".npz",a=F[0],b=F[1],c=F[2],ya=Y[0],yb=Y[1],yc=Y[2]);json.dump(sel,open("fs_"+nm+".json","w"))
    open("sqres.jsonl","a").write(json.dumps(dict(c=c,pool=F[0].shape[1],r=r,t=round(time.time()-t)))+"\n")
