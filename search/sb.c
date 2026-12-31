
#include <math.h>
#include <stdlib.h>
#include <stdint.h>
#include <float.h>
static uint64_t s;static inline uint64_t rn(){s^=s<<13;s^=s>>7;s^=s<<17;return s;}
#define GN (1<<21)
static float *gum;
void init(uint64_t seed){s=seed*0x9E3779B97F4A7C15ULL+1;for(int i=0;i<20;i++)rn();gum=malloc(GN*sizeof(float));for(int i=0;i<GN;i++){double u=((rn()>>11)+0.5)/9007199254740992.0;gum[i]=-log(-log(u));}}
void sa(int P,int K,const float*H,float*G,const float*CT,int*k,long n,double T0,double T1){
  int D=P*10;float*QQ=calloc((size_t)P*K,4),*E=malloc(4*K);
  for(int j=0;j<P;j++){float*q=QQ+(size_t)j*K;for(int a=0;a<10;a++)for(int b=0;b<10;b++){float h=.5f*H[(10*j+a)*D+10*j+b];const float*x=CT+(size_t)a*K,*y=CT+(size_t)b*K;for(int m=0;m<K;m++)q[m]+=h*x[m]*y[m];}}
  double r=log(T1/T0);
  for(long t=0;t<n;t++){
    float T=T0*exp(r*t/n);int j=rn()%P;float b[10];const float*q=QQ+(size_t)j*K;
    for(int a=0;a<10;a++){b[a]=G[10*j+a];for(int c=0;c<10;c++)b[a]-=H[(10*j+a)*D+10*j+c]*CT[(size_t)c*K+k[j]];}
    const float*c0=CT,*c1=CT+K,*c2=CT+2L*K,*c3=CT+3L*K,*c4=CT+4L*K,*c5=CT+5L*K,*c6=CT+6L*K,*c7=CT+7L*K,*c8=CT+8L*K,*c9=CT+9L*K;const float*gg=gum+rn()%(GN-K);
    float mn=FLT_MAX;
    for(int m=0;m<K;m++){float v=q[m]+b[0]*c0[m]+b[1]*c1[m]+b[2]*c2[m]+b[3]*c3[m]+b[4]*c4[m]+b[5]*c5[m]+b[6]*c6[m]+b[7]*c7[m]+b[8]*c8[m]+b[9]*c9[m]-T*gg[m];E[m]=v;mn=v<mn?v:mn;}
    int best=k[j];for(int m=0;m<K;m++)if(E[m]==mn){best=m;break;}
    if(best!=k[j]){for(int a=0;a<10;a++){float d=CT[(size_t)a*K+best]-CT[(size_t)a*K+k[j]];const float*h=H+(10*j+a)*D;for(int i=0;i<D;i++)G[i]+=d*h[i];}k[j]=best;}
  }
  free(QQ);free(E);}
