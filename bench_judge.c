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
static void blas(const float*a,const float*b,float*c,int n){cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,n,n,n,1,a,n,b,n,0,c,n);}
static int reps(int n){switch(n){case 8:return 1000000;case 16:return 200000;case 32:return 40000;case 64:return 6000;case 128:return 800;case 256:return 100;case 512:return 15;case 1024:return 2;case 2048:return 1;default:return 0;}}
static void candidate(const float*a,const float*b,float*c,int n){challenge_gemm(a,b,c,n,n,n);}
static double measure(void(*f)(const float*,const float*,float*,int),const float*a,const float*b,float*c,int n,int r,double*j){
 double t=now();while(now()-t<.05)f(a,b,c,n);
 double ts[15];
 for(int b0=0;b0<15;b0++){t=now();for(int k=0;k<r;k++)f(a,b,c,n);ts[b0]=now()-t;}
 qsort(ts,15,sizeof(double),cmp);
 *j=100*(ts[11]-ts[3])/(2*ts[7]);
 return 2.0*n*n*n*r/(ts[7]*1e9);
}
int main(int argc,char**argv){
 openblas_set_num_threads(1);
 for(int x=1;x<argc;x++){
  int n=atoi(argv[x]),r=reps(n);if(!r)return 2;size_t q=(size_t)n*n;
  float *a=al(q*4),*b=al(q*4),*c=al(q*4);
  double *ad=al(q*8),*bd=al(q*8),*ref=al(q*8);
  uint64_t seed=0x123456789ABCDEF0ULL^(uint64_t)n;fill(a,q,&seed);fill(b,q,&seed);
  for(size_t i=0;i<q;i++){ad[i]=a[i];bd[i]=b[i];c[i]=NAN;}
  candidate(a,b,c,n);
  cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,n,n,n,1,ad,n,bd,n,0,ref,n);
  double err=0,scaled=0;
  for(size_t i=0;i<q;i++){if(!isfinite(c[i]))return 1;double e=fabs(c[i]-ref[i]);if(e>err)err=e;double rel=e/(1+fabs(ref[i]));if(rel>scaled)scaled=rel;}
  free(ad);free(bd);free(ref);
  if(err>5e-3||scaled>.002){fprintf(stderr,"FAIL N=%d err=%g scaled=%g\n",n,err,scaled);return 1;}
  double j,bj;double g=measure(candidate,a,b,c,n,r,&j),bg=measure(blas,a,b,c,n,r,&bj);
  printf("N=%d REPS=%d candidate %.6f BLAS %.6f ratio %.6f jitter %.4f blas_jitter %.4f maxerr %.8g scaled %.8g\n",n,r,g,bg,g/bg,j,bj,err,scaled);fflush(stdout);
  free(a);free(b);free(c);
 }
 return 0;
}
