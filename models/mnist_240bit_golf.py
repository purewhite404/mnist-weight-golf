from numpy import*
s=array([*map(ord,"Þąǿ˂Ɠϳ΂èǓĸ̂ʯ\25ŮˤΤǂȗϲƕ\3'4Ϯ")])
L=[s:=s*6364136223846793005+1442695040888963407 for i in r_[:16]]
R=r_[-13.5:14];r=c_[R];m=lambda v:(X*v).sum()/X.sum();k=lambda v:clip(m(v*v)**.5,.8,1.25)
y=m(r);x=m(R);u=r-y;v=R-x;a=m(u*v)/m(u*u);t=R*k(u/5.54);B=clip(2-abs(R-r),0,2)
g,h=gradient((B@[interp(R*k((v-a*u)/3.5)+a*i+x,R,z,0,0)for i,z in zip(t,zip(*[interp(t+y,R,z,0,0)for z in X.T]))]@B)**.7)
p=argmax(L[5:15]@(fft.irfft2([h*h-g*g,2*g*h])[:,:3,:4].ravel()*.5**((s>>60)%16/8)))