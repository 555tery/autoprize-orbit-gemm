/* SPDX-License-Identifier: MIT
 * Independent orbit-oriented Winograd GEMM, generated AVX2 microkernels.
 */
#include <immintrin.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#ifndef DEPTH
#define DEPTH 3
#endif
#ifndef LEAF
#define LEAF 128
#endif
#ifndef ORBIT
#define ORBIT 7
#endif
#ifndef KC
#define KC 192
#endif
static inline int mn(int a,int b){return a<b?a:b;}
static inline __attribute__((always_inline)) void uk8_8(const float *a,const float *b,float *c,int as,int bs,int cs,int k,int add){
__m256 c0_0=add?_mm256_loadu_ps(c+0*cs+0):_mm256_setzero_ps();
__m256 c1_0=add?_mm256_loadu_ps(c+1*cs+0):_mm256_setzero_ps();
__m256 c2_0=add?_mm256_loadu_ps(c+2*cs+0):_mm256_setzero_ps();
__m256 c3_0=add?_mm256_loadu_ps(c+3*cs+0):_mm256_setzero_ps();
__m256 c4_0=add?_mm256_loadu_ps(c+4*cs+0):_mm256_setzero_ps();
__m256 c5_0=add?_mm256_loadu_ps(c+5*cs+0):_mm256_setzero_ps();
__m256 c6_0=add?_mm256_loadu_ps(c+6*cs+0):_mm256_setzero_ps();
__m256 c7_0=add?_mm256_loadu_ps(c+7*cs+0):_mm256_setzero_ps();
#pragma GCC unroll 4
for(int z=0;z<k;++z){
__m256 b0=_mm256_loadu_ps(b+z*bs+0);
__m256 a0=_mm256_broadcast_ss(a+0*as+z);
c0_0=_mm256_fmadd_ps(a0,b0,c0_0);
__m256 a1=_mm256_broadcast_ss(a+1*as+z);
c1_0=_mm256_fmadd_ps(a1,b0,c1_0);
__m256 a2=_mm256_broadcast_ss(a+2*as+z);
c2_0=_mm256_fmadd_ps(a2,b0,c2_0);
__m256 a3=_mm256_broadcast_ss(a+3*as+z);
c3_0=_mm256_fmadd_ps(a3,b0,c3_0);
__m256 a4=_mm256_broadcast_ss(a+4*as+z);
c4_0=_mm256_fmadd_ps(a4,b0,c4_0);
__m256 a5=_mm256_broadcast_ss(a+5*as+z);
c5_0=_mm256_fmadd_ps(a5,b0,c5_0);
__m256 a6=_mm256_broadcast_ss(a+6*as+z);
c6_0=_mm256_fmadd_ps(a6,b0,c6_0);
__m256 a7=_mm256_broadcast_ss(a+7*as+z);
c7_0=_mm256_fmadd_ps(a7,b0,c7_0);
}
_mm256_storeu_ps(c+0*cs+0,c0_0);
_mm256_storeu_ps(c+1*cs+0,c1_0);
_mm256_storeu_ps(c+2*cs+0,c2_0);
_mm256_storeu_ps(c+3*cs+0,c3_0);
_mm256_storeu_ps(c+4*cs+0,c4_0);
_mm256_storeu_ps(c+5*cs+0,c5_0);
_mm256_storeu_ps(c+6*cs+0,c6_0);
_mm256_storeu_ps(c+7*cs+0,c7_0);
}
static inline __attribute__((always_inline)) void uk4_16(const float *a,const float *b,float *c,int as,int bs,int cs,int k,int add){
__m256 c0_0=add?_mm256_loadu_ps(c+0*cs+0):_mm256_setzero_ps();
__m256 c0_1=add?_mm256_loadu_ps(c+0*cs+8):_mm256_setzero_ps();
__m256 c1_0=add?_mm256_loadu_ps(c+1*cs+0):_mm256_setzero_ps();
__m256 c1_1=add?_mm256_loadu_ps(c+1*cs+8):_mm256_setzero_ps();
__m256 c2_0=add?_mm256_loadu_ps(c+2*cs+0):_mm256_setzero_ps();
__m256 c2_1=add?_mm256_loadu_ps(c+2*cs+8):_mm256_setzero_ps();
__m256 c3_0=add?_mm256_loadu_ps(c+3*cs+0):_mm256_setzero_ps();
__m256 c3_1=add?_mm256_loadu_ps(c+3*cs+8):_mm256_setzero_ps();
#pragma GCC unroll 4
for(int z=0;z<k;++z){
__m256 b0=_mm256_loadu_ps(b+z*bs+0);
__m256 b1=_mm256_loadu_ps(b+z*bs+8);
__m256 a0=_mm256_broadcast_ss(a+0*as+z);
c0_0=_mm256_fmadd_ps(a0,b0,c0_0);
c0_1=_mm256_fmadd_ps(a0,b1,c0_1);
__m256 a1=_mm256_broadcast_ss(a+1*as+z);
c1_0=_mm256_fmadd_ps(a1,b0,c1_0);
c1_1=_mm256_fmadd_ps(a1,b1,c1_1);
__m256 a2=_mm256_broadcast_ss(a+2*as+z);
c2_0=_mm256_fmadd_ps(a2,b0,c2_0);
c2_1=_mm256_fmadd_ps(a2,b1,c2_1);
__m256 a3=_mm256_broadcast_ss(a+3*as+z);
c3_0=_mm256_fmadd_ps(a3,b0,c3_0);
c3_1=_mm256_fmadd_ps(a3,b1,c3_1);
}
_mm256_storeu_ps(c+0*cs+0,c0_0);
_mm256_storeu_ps(c+0*cs+8,c0_1);
_mm256_storeu_ps(c+1*cs+0,c1_0);
_mm256_storeu_ps(c+1*cs+8,c1_1);
_mm256_storeu_ps(c+2*cs+0,c2_0);
_mm256_storeu_ps(c+2*cs+8,c2_1);
_mm256_storeu_ps(c+3*cs+0,c3_0);
_mm256_storeu_ps(c+3*cs+8,c3_1);
}
static inline __attribute__((always_inline)) void uk6_16(const float *a,const float *b,float *c,int as,int bs,int cs,int k,int add){
__m256 c0_0=add?_mm256_loadu_ps(c+0*cs+0):_mm256_setzero_ps();
__m256 c0_1=add?_mm256_loadu_ps(c+0*cs+8):_mm256_setzero_ps();
__m256 c1_0=add?_mm256_loadu_ps(c+1*cs+0):_mm256_setzero_ps();
__m256 c1_1=add?_mm256_loadu_ps(c+1*cs+8):_mm256_setzero_ps();
__m256 c2_0=add?_mm256_loadu_ps(c+2*cs+0):_mm256_setzero_ps();
__m256 c2_1=add?_mm256_loadu_ps(c+2*cs+8):_mm256_setzero_ps();
__m256 c3_0=add?_mm256_loadu_ps(c+3*cs+0):_mm256_setzero_ps();
__m256 c3_1=add?_mm256_loadu_ps(c+3*cs+8):_mm256_setzero_ps();
__m256 c4_0=add?_mm256_loadu_ps(c+4*cs+0):_mm256_setzero_ps();
__m256 c4_1=add?_mm256_loadu_ps(c+4*cs+8):_mm256_setzero_ps();
__m256 c5_0=add?_mm256_loadu_ps(c+5*cs+0):_mm256_setzero_ps();
__m256 c5_1=add?_mm256_loadu_ps(c+5*cs+8):_mm256_setzero_ps();
#pragma GCC unroll 4
for(int z=0;z<k;++z){
__m256 b0=_mm256_loadu_ps(b+z*bs+0);
__m256 b1=_mm256_loadu_ps(b+z*bs+8);
__m256 a0=_mm256_broadcast_ss(a+0*as+z);
c0_0=_mm256_fmadd_ps(a0,b0,c0_0);
c0_1=_mm256_fmadd_ps(a0,b1,c0_1);
__m256 a1=_mm256_broadcast_ss(a+1*as+z);
c1_0=_mm256_fmadd_ps(a1,b0,c1_0);
c1_1=_mm256_fmadd_ps(a1,b1,c1_1);
__m256 a2=_mm256_broadcast_ss(a+2*as+z);
c2_0=_mm256_fmadd_ps(a2,b0,c2_0);
c2_1=_mm256_fmadd_ps(a2,b1,c2_1);
__m256 a3=_mm256_broadcast_ss(a+3*as+z);
c3_0=_mm256_fmadd_ps(a3,b0,c3_0);
c3_1=_mm256_fmadd_ps(a3,b1,c3_1);
__m256 a4=_mm256_broadcast_ss(a+4*as+z);
c4_0=_mm256_fmadd_ps(a4,b0,c4_0);
c4_1=_mm256_fmadd_ps(a4,b1,c4_1);
__m256 a5=_mm256_broadcast_ss(a+5*as+z);
c5_0=_mm256_fmadd_ps(a5,b0,c5_0);
c5_1=_mm256_fmadd_ps(a5,b1,c5_1);
}
_mm256_storeu_ps(c+0*cs+0,c0_0);
_mm256_storeu_ps(c+0*cs+8,c0_1);
_mm256_storeu_ps(c+1*cs+0,c1_0);
_mm256_storeu_ps(c+1*cs+8,c1_1);
_mm256_storeu_ps(c+2*cs+0,c2_0);
_mm256_storeu_ps(c+2*cs+8,c2_1);
_mm256_storeu_ps(c+3*cs+0,c3_0);
_mm256_storeu_ps(c+3*cs+8,c3_1);
_mm256_storeu_ps(c+4*cs+0,c4_0);
_mm256_storeu_ps(c+4*cs+8,c4_1);
_mm256_storeu_ps(c+5*cs+0,c5_0);
_mm256_storeu_ps(c+5*cs+8,c5_1);
}
static inline __attribute__((always_inline)) void uk1_8(const float *a,const float *b,float *c,int as,int bs,int cs,int k,int add){
__m256 c0_0=add?_mm256_loadu_ps(c+0*cs+0):_mm256_setzero_ps();
#pragma GCC unroll 4
for(int z=0;z<k;++z){
__m256 b0=_mm256_loadu_ps(b+z*bs+0);
__m256 a0=_mm256_broadcast_ss(a+0*as+z);
c0_0=_mm256_fmadd_ps(a0,b0,c0_0);
}
_mm256_storeu_ps(c+0*cs+0,c0_0);
}

#ifndef PACKED_TILE
#define PACKED_TILE 0
#endif
#ifndef ORBIT_PATTERN
#define ORBIT_PATTERN 0
#endif
static inline __attribute__((always_inline)) void pk4_24(const float *a,const float *b,float *c,int cs,int k){
__m256 c0_0=_mm256_setzero_ps();
__m256 c0_1=_mm256_setzero_ps();
__m256 c0_2=_mm256_setzero_ps();
__m256 c1_0=_mm256_setzero_ps();
__m256 c1_1=_mm256_setzero_ps();
__m256 c1_2=_mm256_setzero_ps();
__m256 c2_0=_mm256_setzero_ps();
__m256 c2_1=_mm256_setzero_ps();
__m256 c2_2=_mm256_setzero_ps();
__m256 c3_0=_mm256_setzero_ps();
__m256 c3_1=_mm256_setzero_ps();
__m256 c3_2=_mm256_setzero_ps();
#pragma GCC unroll 2
for(int z=0;z<k;z++){
__m256 b0=_mm256_load_ps(b+z*24+0);
__m256 b1=_mm256_load_ps(b+z*24+8);
__m256 b2=_mm256_load_ps(b+z*24+16);
__m256 a0=_mm256_broadcast_ss(a+z*4+0);
c0_0=_mm256_fmadd_ps(a0,b0,c0_0);
c0_1=_mm256_fmadd_ps(a0,b1,c0_1);
c0_2=_mm256_fmadd_ps(a0,b2,c0_2);
__m256 a1=_mm256_broadcast_ss(a+z*4+1);
c1_0=_mm256_fmadd_ps(a1,b0,c1_0);
c1_1=_mm256_fmadd_ps(a1,b1,c1_1);
c1_2=_mm256_fmadd_ps(a1,b2,c1_2);
__m256 a2=_mm256_broadcast_ss(a+z*4+2);
c2_0=_mm256_fmadd_ps(a2,b0,c2_0);
c2_1=_mm256_fmadd_ps(a2,b1,c2_1);
c2_2=_mm256_fmadd_ps(a2,b2,c2_2);
__m256 a3=_mm256_broadcast_ss(a+z*4+3);
c3_0=_mm256_fmadd_ps(a3,b0,c3_0);
c3_1=_mm256_fmadd_ps(a3,b1,c3_1);
c3_2=_mm256_fmadd_ps(a3,b2,c3_2);
}
_mm256_storeu_ps(c+0*cs+0,c0_0);
_mm256_storeu_ps(c+0*cs+8,c0_1);
_mm256_storeu_ps(c+0*cs+16,c0_2);
_mm256_storeu_ps(c+1*cs+0,c1_0);
_mm256_storeu_ps(c+1*cs+8,c1_1);
_mm256_storeu_ps(c+1*cs+16,c1_2);
_mm256_storeu_ps(c+2*cs+0,c2_0);
_mm256_storeu_ps(c+2*cs+8,c2_1);
_mm256_storeu_ps(c+2*cs+16,c2_2);
_mm256_storeu_ps(c+3*cs+0,c3_0);
_mm256_storeu_ps(c+3*cs+8,c3_1);
_mm256_storeu_ps(c+3*cs+16,c3_2);
}
static inline __attribute__((always_inline)) void pk4_16(const float *a,const float *b,float *c,int cs,int k){
__m256 c0_0=_mm256_setzero_ps();
__m256 c0_1=_mm256_setzero_ps();
__m256 c1_0=_mm256_setzero_ps();
__m256 c1_1=_mm256_setzero_ps();
__m256 c2_0=_mm256_setzero_ps();
__m256 c2_1=_mm256_setzero_ps();
__m256 c3_0=_mm256_setzero_ps();
__m256 c3_1=_mm256_setzero_ps();
#pragma GCC unroll 2
for(int z=0;z<k;z++){
__m256 b0=_mm256_load_ps(b+z*16+0);
__m256 b1=_mm256_load_ps(b+z*16+8);
__m256 a0=_mm256_broadcast_ss(a+z*4+0);
c0_0=_mm256_fmadd_ps(a0,b0,c0_0);
c0_1=_mm256_fmadd_ps(a0,b1,c0_1);
__m256 a1=_mm256_broadcast_ss(a+z*4+1);
c1_0=_mm256_fmadd_ps(a1,b0,c1_0);
c1_1=_mm256_fmadd_ps(a1,b1,c1_1);
__m256 a2=_mm256_broadcast_ss(a+z*4+2);
c2_0=_mm256_fmadd_ps(a2,b0,c2_0);
c2_1=_mm256_fmadd_ps(a2,b1,c2_1);
__m256 a3=_mm256_broadcast_ss(a+z*4+3);
c3_0=_mm256_fmadd_ps(a3,b0,c3_0);
c3_1=_mm256_fmadd_ps(a3,b1,c3_1);
}
_mm256_storeu_ps(c+0*cs+0,c0_0);
_mm256_storeu_ps(c+0*cs+8,c0_1);
_mm256_storeu_ps(c+1*cs+0,c1_0);
_mm256_storeu_ps(c+1*cs+8,c1_1);
_mm256_storeu_ps(c+2*cs+0,c2_0);
_mm256_storeu_ps(c+2*cs+8,c2_1);
_mm256_storeu_ps(c+3*cs+0,c3_0);
_mm256_storeu_ps(c+3*cs+8,c3_1);
}
static inline __attribute__((always_inline)) void pk4_8(const float *a,const float *b,float *c,int cs,int k){
__m256 c0_0=_mm256_setzero_ps();
__m256 c1_0=_mm256_setzero_ps();
__m256 c2_0=_mm256_setzero_ps();
__m256 c3_0=_mm256_setzero_ps();
#pragma GCC unroll 2
for(int z=0;z<k;z++){
__m256 b0=_mm256_load_ps(b+z*8+0);
__m256 a0=_mm256_broadcast_ss(a+z*4+0);
c0_0=_mm256_fmadd_ps(a0,b0,c0_0);
__m256 a1=_mm256_broadcast_ss(a+z*4+1);
c1_0=_mm256_fmadd_ps(a1,b0,c1_0);
__m256 a2=_mm256_broadcast_ss(a+z*4+2);
c2_0=_mm256_fmadd_ps(a2,b0,c2_0);
__m256 a3=_mm256_broadcast_ss(a+z*4+3);
c3_0=_mm256_fmadd_ps(a3,b0,c3_0);
}
_mm256_storeu_ps(c+0*cs+0,c0_0);
_mm256_storeu_ps(c+1*cs+0,c1_0);
_mm256_storeu_ps(c+2*cs+0,c2_0);
_mm256_storeu_ps(c+3*cs+0,c3_0);
}
static inline __attribute__((always_inline)) void pk6_16(const float *a,const float *b,float *c,int cs,int k){
__m256 c0_0=_mm256_setzero_ps();
__m256 c0_1=_mm256_setzero_ps();
__m256 c1_0=_mm256_setzero_ps();
__m256 c1_1=_mm256_setzero_ps();
__m256 c2_0=_mm256_setzero_ps();
__m256 c2_1=_mm256_setzero_ps();
__m256 c3_0=_mm256_setzero_ps();
__m256 c3_1=_mm256_setzero_ps();
__m256 c4_0=_mm256_setzero_ps();
__m256 c4_1=_mm256_setzero_ps();
__m256 c5_0=_mm256_setzero_ps();
__m256 c5_1=_mm256_setzero_ps();
#pragma GCC unroll 2
for(int z=0;z<k;z++){
__m256 b0=_mm256_load_ps(b+z*16+0);
__m256 b1=_mm256_load_ps(b+z*16+8);
__m256 a0=_mm256_broadcast_ss(a+z*6+0);
c0_0=_mm256_fmadd_ps(a0,b0,c0_0);
c0_1=_mm256_fmadd_ps(a0,b1,c0_1);
__m256 a1=_mm256_broadcast_ss(a+z*6+1);
c1_0=_mm256_fmadd_ps(a1,b0,c1_0);
c1_1=_mm256_fmadd_ps(a1,b1,c1_1);
__m256 a2=_mm256_broadcast_ss(a+z*6+2);
c2_0=_mm256_fmadd_ps(a2,b0,c2_0);
c2_1=_mm256_fmadd_ps(a2,b1,c2_1);
__m256 a3=_mm256_broadcast_ss(a+z*6+3);
c3_0=_mm256_fmadd_ps(a3,b0,c3_0);
c3_1=_mm256_fmadd_ps(a3,b1,c3_1);
__m256 a4=_mm256_broadcast_ss(a+z*6+4);
c4_0=_mm256_fmadd_ps(a4,b0,c4_0);
c4_1=_mm256_fmadd_ps(a4,b1,c4_1);
__m256 a5=_mm256_broadcast_ss(a+z*6+5);
c5_0=_mm256_fmadd_ps(a5,b0,c5_0);
c5_1=_mm256_fmadd_ps(a5,b1,c5_1);
}
_mm256_storeu_ps(c+0*cs+0,c0_0);
_mm256_storeu_ps(c+0*cs+8,c0_1);
_mm256_storeu_ps(c+1*cs+0,c1_0);
_mm256_storeu_ps(c+1*cs+8,c1_1);
_mm256_storeu_ps(c+2*cs+0,c2_0);
_mm256_storeu_ps(c+2*cs+8,c2_1);
_mm256_storeu_ps(c+3*cs+0,c3_0);
_mm256_storeu_ps(c+3*cs+8,c3_1);
_mm256_storeu_ps(c+4*cs+0,c4_0);
_mm256_storeu_ps(c+4*cs+8,c4_1);
_mm256_storeu_ps(c+5*cs+0,c5_0);
_mm256_storeu_ps(c+5*cs+8,c5_1);
}
static inline __attribute__((always_inline)) void pk2_16(const float *a,const float *b,float *c,int cs,int k){
__m256 c0_0=_mm256_setzero_ps();
__m256 c0_1=_mm256_setzero_ps();
__m256 c1_0=_mm256_setzero_ps();
__m256 c1_1=_mm256_setzero_ps();
#pragma GCC unroll 2
for(int z=0;z<k;z++){
__m256 b0=_mm256_load_ps(b+z*16+0);
__m256 b1=_mm256_load_ps(b+z*16+8);
__m256 a0=_mm256_broadcast_ss(a+z*2+0);
c0_0=_mm256_fmadd_ps(a0,b0,c0_0);
c0_1=_mm256_fmadd_ps(a0,b1,c0_1);
__m256 a1=_mm256_broadcast_ss(a+z*2+1);
c1_0=_mm256_fmadd_ps(a1,b0,c1_0);
c1_1=_mm256_fmadd_ps(a1,b1,c1_1);
}
_mm256_storeu_ps(c+0*cs+0,c0_0);
_mm256_storeu_ps(c+0*cs+8,c0_1);
_mm256_storeu_ps(c+1*cs+0,c1_0);
_mm256_storeu_ps(c+1*cs+8,c1_1);
}

/* Local full-K packing: each A element is packed once per leaf, each B panel
   once, including input views with large parent strides. */
static int packed_leaf(const float *a,const float *b,float *c,int n,int as,int bs,int cs){
 if(n<32 || n>256 || (n%8))return 0;
 _Alignas(64) float ap[256*256],bp[256*24];
 if(PACKED_TILE==24){
  for(int i=0;i<n;i+=4)for(int z=0;z<n;z++)for(int t=0;t<4;t++)ap[(size_t)i*n+4*z+t]=a[(size_t)(i+t)*as+z];
  int j=0;
  for(;j+24<=n;j+=24){
   for(int z=0;z<n;z++)memcpy(bp+24*z,b+(size_t)z*bs+j,24*sizeof(float));
   for(int i=0;i<n;i+=4)pk4_24(ap+(size_t)i*n,bp,c+(size_t)i*cs+j,cs,n);
  }
  if(j+16<=n){for(int z=0;z<n;z++)memcpy(bp+16*z,b+(size_t)z*bs+j,16*sizeof(float));for(int i=0;i<n;i+=4)pk4_16(ap+(size_t)i*n,bp,c+(size_t)i*cs+j,cs,n);j+=16;}
  if(j+8<=n){for(int z=0;z<n;z++)memcpy(bp+8*z,b+(size_t)z*bs+j,8*sizeof(float));for(int i=0;i<n;i+=4)pk4_8(ap+(size_t)i*n,bp,c+(size_t)i*cs+j,cs,n);}
  return 1;
 }
 if(PACKED_TILE==16 && n%16==0){
  int i=0;
  for(;i+6<=n;i+=6)for(int z=0;z<n;z++)for(int t=0;t<6;t++)ap[(size_t)i*n+6*z+t]=a[(size_t)(i+t)*as+z];
  for(;i<n;i+=2)for(int z=0;z<n;z++)for(int t=0;t<2;t++)ap[(size_t)i*n+2*z+t]=a[(size_t)(i+t)*as+z];
  for(int j=0;j<n;j+=16){
   for(int z=0;z<n;z++)memcpy(bp+16*z,b+(size_t)z*bs+j,16*sizeof(float));
   i=0;for(;i+6<=n;i+=6)pk6_16(ap+(size_t)i*n,bp,c+(size_t)i*cs+j,cs,n);
   for(;i<n;i+=2)pk2_16(ap+(size_t)i*n,bp,c+(size_t)i*cs+j,cs,n);
  }
  return 1;
 }
 return 0;
}

static void base(const float *a,const float *b,float *c,int m,int n,int k,int as,int bs,int cs){
 if(PACKED_TILE && m==n && n==k && packed_leaf(a,b,c,n,as,bs,cs))return;
 if(k==0){for(int i=0;i<m;i++)memset(c+(size_t)i*cs,0,(size_t)n*sizeof(float));return;}
 if(m==8&&n==8&&k==8){uk8_8(a,b,c,as,bs,cs,8,0);return;}
 if(m<=64&&n<=64&&k<=64){
   int i=0;for(;i+4<=m;i+=4){int j=0;for(;j+16<=n;j+=16)uk4_16(a+i*as,b+j,c+i*cs+j,as,bs,cs,k,0);
    for(;j<n;j++)for(int t=0;t<4;t++){float x=0;for(int z=0;z<k;z++)x+=a[(i+t)*as+z]*b[z*bs+j];c[(i+t)*cs+j]=x;}}
   for(;i<m;i++)for(int j=0;j<n;j++){float x=0;for(int z=0;z<k;z++)x+=a[i*as+z]*b[z*bs+j];c[i*cs+j]=x;}return;
 }
 _Alignas(64) float bp[KC*16];
 for(int kk=0;kk<k;kk+=KC){int nk=mn(KC,k-kk);
  int j=0;for(;j+16<=n;j+=16){
   for(int z=0;z<nk;z++)memcpy(bp+z*16,b+(size_t)(kk+z)*bs+j,16*sizeof(float));
   int i=0;for(;i+6<=m;i+=6)uk6_16(a+(size_t)i*as+kk,bp,c+(size_t)i*cs+j,as,16,cs,nk,kk!=0);
   for(;i<m;i++)for(int x=0;x<16;x+=8)uk1_8(a+(size_t)i*as+kk,bp+x,c+(size_t)i*cs+j+x,as,16,cs,nk,kk!=0);
  }
  for(;j+8<=n;j+=8)for(int i=0;i<m;i++)uk1_8(a+(size_t)i*as+kk,b+(size_t)kk*bs+j,c+(size_t)i*cs+j,as,bs,cs,nk,kk!=0);
  for(;j<n;j++)for(int i=0;i<m;i++){float sum=kk?c[(size_t)i*cs+j]:0;for(int z=0;z<nk;z++)sum+=a[(size_t)i*as+kk+z]*b[(size_t)(kk+z)*bs+j];c[(size_t)i*cs+j]=sum;}
 }
}
static void lin(float *d,const float *a,const float *b,int n,int as,int bs,int sign){
 for(int i=0;i<n;i++)for(int j=0;j<n;j++)d[(size_t)i*n+j]=a[(size_t)i*as+j]+sign*b[(size_t)i*bs+j];
}
static void put(float *c,const float *p,int n,int cs,int mode){
 for(int i=0;i<n;i++)for(int j=0;j<n;j++){float v=p[(size_t)i*n+j];float *d=c+(size_t)i*cs+j;if(mode==0)*d=v;else if(mode==1)*d+=v;else if(mode==-1)*d-=v;else *d=-v;}
}
static void rec(const float *a,const float *b,float *c,int n,int as,int bs,int cs,int depth,float *w){
 if(depth==0||n<LEAF||(n&1)){base(a,b,c,n,n,n,as,bs,cs);return;}
 int h=n/2;size_t q=(size_t)h*h;
 float *x=w,*y=x+q,*z=y+q,*p=z+q,*next=p+q;
 unsigned o=ORBIT_PATTERN ? ((unsigned)ORBIT_PATTERN >> (3*((depth-1)%10)))&7u : ORBIT;
 int r=o&1,k=(o>>1)&1,t=(o>>2)&1;
 const float *a11=a+(size_t)r*h*as+k*h,*a12=a+(size_t)r*h*as+(1-k)*h;
 const float *a21=a+(size_t)(1-r)*h*as+k*h,*a22=a+(size_t)(1-r)*h*as+(1-k)*h;
 const float *b11=b+(size_t)k*h*bs+t*h,*b12=b+(size_t)k*h*bs+(1-t)*h;
 const float *b21=b+(size_t)(1-k)*h*bs+t*h,*b22=b+(size_t)(1-k)*h*bs+(1-t)*h;
 float *c11=c+(size_t)r*h*cs+t*h,*c12=c+(size_t)r*h*cs+(1-t)*h;
 float *c21=c+(size_t)(1-r)*h*cs+t*h,*c22=c+(size_t)(1-r)*h*cs+(1-t)*h;
 rec(a11,b11,c11,h,as,bs,cs,depth-1,next);
 lin(x,a21,a22,h,as,as,1);lin(y,b12,b11,h,bs,bs,-1);
 rec(x,y,c22,h,h,h,cs,depth-1,next);
 lin(x,x,a11,h,h,as,-1);lin(y,b22,y,h,bs,h,-1);
 rec(x,y,c12,h,h,h,cs,depth-1,next);
 lin(x,a12,x,h,as,h,-1);rec(x,b22,p,h,h,bs,h,depth-1,next);
 lin(x,a11,a21,h,as,as,-1);lin(z,b22,b12,h,bs,bs,-1);
 rec(x,z,c21,h,h,h,cs,depth-1,next);
 for(int i=0;i<h;i++)for(int j=0;j<h;j++){
  size_t d=(size_t)i*cs+j, e=(size_t)i*h+j;
  float u2=c11[d]+c12[d],u3=u2+c21[d],u4=u2+c22[d];
  c12[d]=u4+p[e];c21[d]=u3;c22[d]=u3+c22[d];
 }
 lin(y,y,b21,h,h,bs,-1);rec(a22,y,p,h,as,h,h,depth-1,next);put(c21,p,h,cs,-1);
 rec(a12,b21,p,h,as,bs,h,depth-1,next);put(c11,p,h,cs,1);
}
void challenge_gemm(const float *A,const float *B,float *C,int M,int N,int K){
 if(M<=0||N<=0)return;
 if(DEPTH>0&&M==N&&N==K&&N>=LEAF&&!(N&1)){
  size_t bytes=((size_t)N*N*4/3+16)*sizeof(float);float *w=malloc(bytes);
  if(w){rec(A,B,C,N,K,N,N,DEPTH,w);free(w);return;}
 }
 base(A,B,C,M,N,K,K,N,N);
}
