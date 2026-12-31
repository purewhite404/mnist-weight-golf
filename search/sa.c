
#include <math.h>
#include <string.h>
#include <stdint.h>
#include <float.h>
static uint64_t s;static inline uint64_t rn(){s^=s<<13;s^=s>>7;s^=s<<17;return s;}
static float gum[65536];
void init(uint64_t seed){s=seed*0x9E3779B97F4A7C15ULL+1;for(int i=0;i<20;i++)rn();for(int i=0;i<65536;i++){double u=((rn()>>11)+0.5)/9007199254740992.0;gum[i]=-log(-log(u));}}
/* H:[P*10][P*10], G:[P*10] 現在の勾配, C:[K][10] 候補, k:[P] */
double sa(int P,int K,const float*H,float*G,const float*C,int*k,long n,double T0,double T1){
  int D=P*10;static float QQ[128][256];static float CT[10][256];
  for(int m=0;m<K;m++)for(int a=0;a<10;a++)CT[a][m]=C[m*10+a];
  for(int j=0;j<P;j++)for(int m=0;m<K;m++){double q=0;for(int a=0;a<10;a++)for(int b=0;b<10;b++)q+=C[m*10+a]*H[(10*j+a)*D+10*j+b]*C[m*10+b];QQ[j][m]=.5*q;}
  double e=0,r=log(T1/T0);
  for(long t=0;t<n;t++){
    float T=T0*exp(r*t/n);int j=rn()%P;float b[10],E[256];
    for(int a=0;a<10;a++){b[a]=G[10*j+a];for(int q=0;q<10;q++)b[a]-=H[(10*j+a)*D+10*j+q]*C[k[j]*10+q];}
    for(int m=0;m<K;m++)E[m]=QQ[j][m];
    for(int a=0;a<10;a++)for(int m=0;m<K;m++)E[m]+=b[a]*CT[a][m];
    int o=rn()&65279;int best=0;float bv=FLT_MAX;
    for(int m=0;m<K;m++){float v=E[m]-T*gum[(o+m)&65535];if(v<bv){bv=v;best=m;}}
    if(best!=k[j]){e+=E[best]-E[k[j]];for(int a=0;a<10;a++){float d=C[best*10+a]-C[k[j]*10+a];const float*h=H+(10*j+a)*D;for(int i=0;i<D;i++)G[i]+=d*h[i];}k[j]=best;}
  }
  return e;}
