#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <cblas.h>
void challenge_gemm(const float*,const float*,float*,int,int,int);
static uint32_t rng=19437;
static float rnd(void){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return (float)(rng>>8)*(1.0f/8388608.0f)-1;}
static double now(void){struct timespec t;clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static void *alloc(size_t n){void *p=0;if(posix_memalign(&p,64,n*4))exit(2);return p;}
static void blas(const float*a,const float*b,float*c,int m,int n,int k){cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,m,n,k,1,a,k,b,n,0,c,n);}
static double speed(void(*f)(const float*,const float*,float*,int,int,int),const float*a,const float*b,float*c,int m,int n,int k){double vals[5];int it=1;double flops=2.0*m*n*k;while(1){double t=now();for(int i=0;i<it;i++)f(a,b,c,m,n,k);double d=now()-t;if(d>=0.018||it>=1000000)break;it*=2;}for(int z=0;z<5;z++){double t=now();for(int i=0;i<it;i++)f(a,b,c,m,n,k);vals[z]=(now()-t)/it;}for(int i=0;i<5;i++)for(int j=i+1;j<5;j++)if(vals[i]>vals[j]){double x=vals[i];vals[i]=vals[j];vals[j]=x;}return flops/vals[2]/1e9;}
static int run(int m,int n,int k){float*a=alloc((size_t)m*k),*b=alloc((size_t)k*n),*c=alloc((size_t)m*n);for(size_t i=0;i<(size_t)m*k;i++)a[i]=rnd();for(size_t i=0;i<(size_t)k*n;i++)b[i]=rnd();for(size_t i=0;i<(size_t)m*n;i++)c[i]=NAN;challenge_gemm(a,b,c,m,n,k);double max=0,rel=0;int bad=0;for(size_t i=0;i<(size_t)m*n;i++)if(!isfinite(c[i]))bad++;size_t total=(size_t)m*n,step=total>8192?total/8192:1;for(size_t i=0;i<total;i+=step){double ref=0;for(int z=0;z<k;z++)ref+=(double)a[i/n*k+z]*b[(size_t)z*n+i%n];double err=fabs(c[i]-ref);if(err>max)max=err;double r=err/(1+fabs(ref));if(r>rel)rel=r;}double x=speed(challenge_gemm,a,b,c,m,n,k),y=speed(blas,a,b,c,m,n,k);printf("%dx%dx%d err %.3g scaled %.3g nonfinite %d candidate %.1f BLAS %.1f ratio %.3f\n",m,n,k,max,rel,bad,x,y,x/y);fflush(stdout);free(a);free(b);free(c);return bad||rel>0.002;}
int main(int argc,char**argv){openblas_set_num_threads(1);int rc=0;if(argc>1){for(int i=1;i<argc;i++){int n=atoi(argv[i]);rc|=run(n,n,n);}}else {for(int n=8;n<=2048;n*=2)rc|=run(n,n,n);rc|=run(63,37,91);rc|=run(127,53,193);rc|=run(9,17,5);}return rc;}
