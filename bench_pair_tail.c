/* MIT. Independent implementation of the public AutoPrize timing protocol. */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <cblas.h>
void challenge_gemm(const float*,const float*,float*,int,int,int);
static void *al(size_t bytes){void*p=0;if(posix_memalign(&p,64,bytes))exit(2);return p;}
static double now(void){struct timespec t;clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static int cmp(const void*a,const void*b){double x=*(const double*)a,y=*(const double*)b;return(x>y)-(x<y);}
static void fill(float *a,size_t q,uint64_t *s){for(size_t i=0;i<q;i++){*s=*s*6364136223846793005ULL+1442695040888963407ULL;a[i]=(float)(*s>>33)/1073741824.0f-1.0f;}}
static double measure(int m,int n,int k,const float*a,const float*b,float*c,int r,double*j){
 double t=now();while(now()-t<.05)challenge_gemm(a,b,c,m,n,k);
 double ts[15];
 for(int b0=0;b0<15;b0++){t=now();for(int i=0;i<r;i++)challenge_gemm(a,b,c,m,n,k);ts[b0]=now()-t;}
 qsort(ts,15,sizeof(double),cmp);*j=100*(ts[11]-ts[3])/(2*ts[7]);
 return 2.0*m*n*k*r/(ts[7]*1e9);
}
int main(void){
 const int shapes[][3]={{8,9,8},{16,10,32},{32,11,64},{31,12,129},{64,17,64},{37,20,91},{32,28,128},{17,36,193}};
 for(int x=0;x<8;x++){
  int m=shapes[x][0],n=shapes[x][1],k=shapes[x][2];size_t q=(size_t)m*n;
  float *a=al((size_t)m*k*4),*b=al((size_t)k*n*4),*c=al(q*4);
  uint64_t seed=0x123456789ABCDEF0ULL^(uint64_t)(m*n);fill(a,m*k,&seed);fill(b,k*n,&seed);
  for(size_t i=0;i<q;i++)c[i]=NAN;
  challenge_gemm(a,b,c,m,n,k);
  double err=0;for(int i=0;i<m;i++)for(int j=0;j<n;j++){
    double ref=0;for(int z=0;z<k;z++)ref+=(double)a[i*k+z]*b[z*n+j];
    double e=fabs(c[i*n+j]-ref);if(!isfinite(c[i*n+j])||e>5e-3)return 1;if(e>err)err=e;
  }
  int reps=2000000/(m*n*k);if(reps<10)reps=10;double jitter,g=measure(m,n,k,a,b,c,reps,&jitter);
  printf("%dx%dx%d candidate %.6f jitter %.4f maxerr %.8g\n",m,n,k,g,jitter,err);
  free(a);free(b);free(c);
 }
 return 0;
}
