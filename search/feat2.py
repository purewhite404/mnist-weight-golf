
import os,sys
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np,gzip,urllib.request,time,json
from scipy.optimize import minimize
from scipy.ndimage import map_coordinates
t0=time.time()
def data():
    if os.path.exists("raw.npz"):
        Z=np.load("raw.npz");return [Z[k] for k in "abcdef"]
    get=lambda u:gzip.decompress(urllib.request.urlopen(u,timeout=80).read())
    M="https://raw.githubusercontent.com/fgnt/mnist/master/";Q="https://raw.githubusercontent.com/facebookresearch/qmnist/master/"
    im=lambda b:np.frombuffer(b,np.uint8)[16:].reshape(-1,28,28);lb=lambda b:np.frombuffer(b,np.uint8)[8:].astype(int)
    r=[im(get(M+"train-images-idx3-ubyte.gz")),im(get(M+"t10k-images-idx3-ubyte.gz")),im(get(Q+"qmnist-test-images-idx3-ubyte.gz"))[10000:],lb(get(M+"train-labels-idx1-ubyte.gz")),lb(get(M+"t10k-labels-idx1-ubyte.gz")),np.frombuffer(get(Q+"qmnist-test-labels-idx2-int.gz"),'>i4')[3:].reshape(60000,8)[10000:,0].astype(int)]
    np.savez("raw.npz",**dict(zip("abcdef",r)));return r
def deskew(X):
    yy,xx=np.mgrid[:28,:28].astype(float);o=np.empty(X.shape,np.float32)
    for i,x in enumerate(X):
        x=x.astype(float);s=x.sum()+1e-9;cy=(x*yy).sum()/s;cx=(x*xx).sum()/s
        a=(x*(yy-cy)*(xx-cx)).sum()/((x*(yy-cy)**2).sum()+1e-9)
        o[i]=map_coordinates(x,[yy-13.5+cy,xx-13.5+cx+a*(yy-13.5)],order=1)
    return o
def f57(X):
    o=[]
    for i in range(0,len(X),1000):
        x=X[i:i+1000].astype(float);gy,gx=np.gradient(x,axis=(1,2));a=gx-gy;yy,yx=np.gradient(gy,axis=(1,2));xy,xx=np.gradient(gx,axis=(1,2))
        D=np.stack([np.stack([a,a],1),np.stack([yy,xy],1),np.stack([yx,xx],1)],1)*x[:,None,None]
        o.append(np.fft.irfftn(D,axes=(1,2,3,4)).transpose(0,4,3,2,1)[:,:,:3].reshape(len(x),-1)[:,:57])
    return np.concatenate(o)
ys=[0,1,2,3,-1,-2,-3]
def pool(X,diag,sq):
    o=[]
    for i in range(0,len(X),1000):
        x=X[i:i+1000].astype(float);gy,gx=np.gradient(x,axis=(1,2));yy,xy=np.gradient(gy,axis=(1,2));xx=np.gradient(gx,axis=2)
        m=[x*yy,x*xx,x*xy,x*(gx-gy)]
        if diag:
            P=np.pad(x,((0,0),(1,1),(1,1)));m+=[x*(P[:,2:,2:]+P[:,:-2,:-2]-2*x),x*(P[:,2:,:-2]+P[:,:-2,2:]-2*x)]
        if sq:m+=[gx*gx,gy*gy,gx*gy]
        F=np.fft.irfftn(np.stack(m,1),axes=(2,3));o.append(F[:,:,[y%28 for y in ys],:4].reshape(len(x),-1))
    return np.concatenate(o)
def fit(A,y,W0,b0,mask,it):
    O=np.eye(10,dtype=np.float32)[y];n=len(A);p=A.shape[1];mk=np.vstack([mask,np.ones(10)]).astype(bool)
    def L(w):
        V=np.zeros((p+1,10),np.float32);V[mk]=w;z=A@V[:-1]+V[-1];z-=z.max(1,keepdims=True);e=np.exp(z);s=e.sum(1,keepdims=True);e/=s
        r=e-O;G=np.vstack([A.T@r,r.sum(0)])/n+1e-5*V
        return float(np.log(s).mean()-(z*O).sum()/n+5e-6*(V**2).sum()),G[mk].astype(float)
    r=minimize(L,np.vstack([W0,b0])[mk],jac=True,method="L-BFGS-B",options=dict(maxiter=it,maxcor=20))
    V=np.zeros((p+1,10));V[mk]=r.x;return V[:-1],V[-1]
def std(F):
    m,s=F[0].mean(0),F[0].std(0)+1e-9;return [((f-m)/s).astype(np.float32) for f in F]
if __name__=="__main__":
  Xa,Xb,Xc,ya,yb,yc=data()
  if sys.argv[1]=="prep":
    D=[deskew(x) for x in(Xa,Xb,Xc)];np.savez("desk.npz",a=D[0],b=D[1],c=D[2])
    F=[f57(x) for x in D];g=F[0].std();np.savez("f57d.npz",a=(F[0]/g).astype(np.float32),b=(F[1]/g).astype(np.float32),c=(F[2]/g).astype(np.float32),ya=ya,yb=yb,yc=yc);print("prep",round(time.time()-t0));sys.exit()
  for v in sys.argv[1:]:
    t0=time.time();X=[Xa,Xb,Xc]
    if "D" in v:
        Z=np.load("desk.npz");X=[Z[k] for k in "abc"]
    Y=(ya,yb,yc);ac=lambda F,W,b:[round(100*float(((f@W+b).argmax(1)==y).mean()),2) for f,y in zip(F,Y)]
    if "0" in v:
        F=std([f57(x) for x in X]);W,b=fit(F[0],ya,np.zeros((57,10)),np.zeros(10),np.ones((57,10)),300);print(v,"元57特徴 自由",ac(F,W,b),flush=True)
    F=std([pool(x,"x" in v,"q" in v) for x in X]);p=F[0].shape[1]
    rs=np.random.default_rng(0).permutation(60000)[:20000];B,yB=F[0][rs],ya[rs]
    cv=lambda A:1/np.diag(np.linalg.inv(np.cov(A.T)+1e-6*np.eye(A.shape[1])))
    S=list(range(p));W,b=fit(B,yB,np.zeros((p,10)),np.zeros(10),np.ones((p,10)),150);want=[50,36,25,16,10,6];keep={};A=[]
    while len(S)>6:
        s=(W**2).sum(1)*cv(B[:,S]);k=max(1,len(S)//12) if len(S)>40 else 1;k=min(k,len(S)-max(w for w in want if w<len(S)))
        d=set(np.argsort(s)[:k].tolist());g=[i for i in range(len(S)) if i not in d];S=[S[i] for i in g];W,b=fit(B[:,S],yB,W[g],b,np.ones((len(S),10)),50)
        if len(S) in want:
            Wf,bf=fit(F[0][:,S],ya,W,b,np.ones((len(S),10)),200);keep[len(S)]=(list(S),Wf,bf);A.append((len(S)*10,*ac([f[:,S] for f in F],Wf,bf)))
    print(v,"特徴ごと",A,round(time.time()-t0),flush=True)
    S,W,b=keep[50];Bs=B[:,S];c=cv(Bs)[:,None];mask=np.ones(W.shape);R=[]
    for T in(100,80,60,50,40):
        while mask.sum()>T:
            n=int(mask.sum());k=min(n-T,max(1,int(n*.05)));q=np.where(mask>0,W**2*c,np.inf);mask.ravel()[np.argsort(q.ravel())[:k]]=0;W=W*mask;W,b=fit(Bs,yB,W,b,mask,50)
        Wf,bf=fit(F[0][:,S],ya,W,b,mask,200);R.append((T,*ac([f[:,S] for f in F],Wf,bf)))
    print(v,"線ごと",R,round(time.time()-t0),flush=True)
