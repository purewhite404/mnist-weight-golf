from numpy import*
from scipy.ndimage import*
s=array([*map(ord,"Þąǿ˂Ɠϳ΂èǓĸ̂ʯ\25ŮˤΤǂȗϲƕ\3'4Ϯ")])
L=[s:=s*6364136223846793005+1442695040888963407 for i in r_[:16]]
def f(X):
 m=lambda v:average(v,None,X);k=lambda v:clip(m(v*v)**.5,.8,1.25)
 r,c=mgrid[-13.5:14,-13.5:14];y=m(r);x=m(c);p=r-y;q=c-x;a=m(p*q)/m(p*p);r=r*k(p/5.54)
 g,h=gradient(convolve(map_coordinates(X/1,[r+y+13.5,c*k((q-a*p)/3.5)+a*r+x+13.5],order=1),[[1,2,1],[2,4,2],[1,2,1]],mode="constant")**.7)
 return argmax(L[5:15]@(fft.irfft2([h*h-g*g,2*g*h])[:,:3,:4].ravel()*.5**((s>>60)%16/8)))