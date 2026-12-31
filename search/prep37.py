
import numpy as np,json
from feat2 import fit
Z=np.load("desk.npz");R=np.load("raw.npz")
def p36(X):
    o=[]
    for i in range(0,len(X),1000):
        x=X[i:i+1000].astype(float);gy,gx=np.gradient(x,axis=(1,2));yy,xy=np.gradient(gy,axis=(1,2));xx=np.gradient(gx,axis=2)
        F=np.fft.irfftn(np.stack([yy,xx,xy,gx-gy],1)*x[:,None],axes=(2,3));o.append(F[:,:,:3,:3].reshape(len(x),-1))
    return np.concatenate(o)
F=[p36(Z[k]) for k in "abc"];g=F[0].std();F=[np.c_[f/g,np.ones(len(f))].astype(np.float32) for f in F]
np.savez("p37d.npz",a=F[0],b=F[1],c=F[2],ya=R["d"],yb=R["e"],yc=R["f"])
tr=np.random.default_rng(0).permutation(60000)[:20000];y=R["d"][tr];A=F[0][tr];sd=A.std(0);sd[-1]=1;B=A/sd
def lf(S,W,it):
    W,b=fit(B[:,S],y,W,np.zeros(10),np.ones((len(S),10)),it);return W
S=list(range(37));W=lf(S,np.zeros((37,10)),150);sel={37:S[:]}
while len(S)>12:
    X=B[:,S];M=X.T@X/len(X)+1e-6*np.eye(len(S));s=(W**2).sum(1)/np.diag(np.linalg.inv(M));j=int(np.argmin(s));S.pop(j);W=lf(S,np.delete(W,j,0),60);sel[len(S)]=S[:]
    if len(S) in(36,30,26,22,18,14):
        q,b=fit(F[0][:,S]/sd[S],R["d"],W,np.zeros(10),np.ones((len(S),10)),200);print(len(S),[round(100*float(((f[:,S]/sd[S]@q+b).argmax(1)==t).mean()),2) for f,t in zip(F[1:],(R["e"],R["f"]))],flush=True)
json.dump(sel,open("sel37.json","w"))
