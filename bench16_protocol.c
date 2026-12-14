#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <cblas.h>
void challenge_gemm(const float*,const float*,float*,int,int,int);
static uint64_t rng=0x847f91bac2358f01ULL;
static float rnd(void){rng=rng*6364136223846793005ULL+1442695040888963407ULL;return (float)(rng>>33)/1073741824.0f-1.0f;}
static double now(void){struct timespec t;clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static int cmp(const void *a,const void *b){double x=*(const double*)a,y=*(const double*)b;return(x>y)-(x<y);}
static void blas(const float*a,const float*b,float*c,int m,int n,int k){cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,m,n,k,1,a,k,b,n,0,c,n);}
static double speed(void(*f)(const float*,const float*,float*,int,int,int),float*a,float*b,float*c){double t=now();while(now()-t<.05)f(a,b,c,16,16,16);double d[15];for(int j=0;j<15;j++){t=now();for(int i=0;i<200000;i++)f(a,b,c,16,16,16);d[j]=now()-t;}qsort(d,15,sizeof(double),cmp);return 8192.0*200000/d[7]/1e9;}
int main(void){openblas_set_num_threads(1);float *aa,*bb,*cc;if(posix_memalign((void**)&aa,64,320*sizeof(float))||posix_memalign((void**)&bb,64,320*sizeof(float))||posix_memalign((void**)&cc,64,320*sizeof(float)))return 2;
for(int mode=0;mode<3;mode++){float*a=aa+(mode?mode:0),*b=bb+(mode?3*mode:0),*c=cc+(mode?5*mode:0);
for(int trial=0;trial<16;trial++){for(int i=0;i<256;i++){a[i]=rnd();b[i]=rnd();c[i]=NAN;}challenge_gemm(a,b,c,16,16,16);for(int i=0;i<256;i++){double ref=0;for(int k=0;k<16;k++)ref+=(double)a[16*(i/16)+k]*b[16*k+i%16];if(!isfinite(c[i])||fabs(c[i]-ref)>5e-3)return 1;}}
double x=speed(challenge_gemm,a,b,c),y=speed(blas,a,b,c);printf("ALIGN=%d candidate %.3f BLAS %.3f ratio %.4f\n",mode,x,y,x/y);fflush(stdout);}
free(aa);free(bb);free(cc);return 0;}
