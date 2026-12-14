/* SPDX-License-Identifier: MIT
 * Independent orbit-oriented Winograd GEMM, generated AVX2 microkernels.
 */
#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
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

#ifndef FIRST_USE_PACK
#define FIRST_USE_PACK 0
#endif
/* First-use panel packing. Each new panel is saved while its first tile
 * is computed. The remaining tiles use the existing packed kernels. */
static inline __attribute__((always_inline)) void first2(const float *a,const float *b,float *ap,float *bp,float *c,int as,int bs,int cs,int n,int newa,int newb){
__m256 t0_0=_mm256_setzero_ps();
__m256 t0_1=_mm256_setzero_ps();
__m256 t1_0=_mm256_setzero_ps();
__m256 t1_1=_mm256_setzero_ps();
for(int k=0;k<n;k++){
__m256 b0,b1;
if(newb){b0=_mm256_loadu_ps(b+(size_t)k*bs);b1=_mm256_loadu_ps(b+(size_t)k*bs+8);_mm256_store_ps(bp+16*k,b0);_mm256_store_ps(bp+16*k+8,b1);}else{b0=_mm256_load_ps(bp+16*k);b1=_mm256_load_ps(bp+16*k+8);}
{float v;if(newa){v=a[(size_t)0*as+k];ap[2*k+0]=v;}else{v=ap[2*k+0];}__m256 av=_mm256_set1_ps(v);
t0_0=_mm256_fmadd_ps(av,b0,t0_0);
t0_1=_mm256_fmadd_ps(av,b1,t0_1);
}
{float v;if(newa){v=a[(size_t)1*as+k];ap[2*k+1]=v;}else{v=ap[2*k+1];}__m256 av=_mm256_set1_ps(v);
t1_0=_mm256_fmadd_ps(av,b0,t1_0);
t1_1=_mm256_fmadd_ps(av,b1,t1_1);
}
}
_mm256_storeu_ps(c+(size_t)0*cs+0,t0_0);
_mm256_storeu_ps(c+(size_t)0*cs+8,t0_1);
_mm256_storeu_ps(c+(size_t)1*cs+0,t1_0);
_mm256_storeu_ps(c+(size_t)1*cs+8,t1_1);
}
static inline __attribute__((always_inline)) void first6(const float *a,const float *b,float *ap,float *bp,float *c,int as,int bs,int cs,int n,int newa,int newb){
__m256 t0_0=_mm256_setzero_ps();
__m256 t0_1=_mm256_setzero_ps();
__m256 t1_0=_mm256_setzero_ps();
__m256 t1_1=_mm256_setzero_ps();
__m256 t2_0=_mm256_setzero_ps();
__m256 t2_1=_mm256_setzero_ps();
__m256 t3_0=_mm256_setzero_ps();
__m256 t3_1=_mm256_setzero_ps();
__m256 t4_0=_mm256_setzero_ps();
__m256 t4_1=_mm256_setzero_ps();
__m256 t5_0=_mm256_setzero_ps();
__m256 t5_1=_mm256_setzero_ps();
for(int k=0;k<n;k++){
__m256 b0,b1;
if(newb){b0=_mm256_loadu_ps(b+(size_t)k*bs);b1=_mm256_loadu_ps(b+(size_t)k*bs+8);_mm256_store_ps(bp+16*k,b0);_mm256_store_ps(bp+16*k+8,b1);}else{b0=_mm256_load_ps(bp+16*k);b1=_mm256_load_ps(bp+16*k+8);}
{float v;if(newa){v=a[(size_t)0*as+k];ap[6*k+0]=v;}else{v=ap[6*k+0];}__m256 av=_mm256_set1_ps(v);
t0_0=_mm256_fmadd_ps(av,b0,t0_0);
t0_1=_mm256_fmadd_ps(av,b1,t0_1);
}
{float v;if(newa){v=a[(size_t)1*as+k];ap[6*k+1]=v;}else{v=ap[6*k+1];}__m256 av=_mm256_set1_ps(v);
t1_0=_mm256_fmadd_ps(av,b0,t1_0);
t1_1=_mm256_fmadd_ps(av,b1,t1_1);
}
{float v;if(newa){v=a[(size_t)2*as+k];ap[6*k+2]=v;}else{v=ap[6*k+2];}__m256 av=_mm256_set1_ps(v);
t2_0=_mm256_fmadd_ps(av,b0,t2_0);
t2_1=_mm256_fmadd_ps(av,b1,t2_1);
}
{float v;if(newa){v=a[(size_t)3*as+k];ap[6*k+3]=v;}else{v=ap[6*k+3];}__m256 av=_mm256_set1_ps(v);
t3_0=_mm256_fmadd_ps(av,b0,t3_0);
t3_1=_mm256_fmadd_ps(av,b1,t3_1);
}
{float v;if(newa){v=a[(size_t)4*as+k];ap[6*k+4]=v;}else{v=ap[6*k+4];}__m256 av=_mm256_set1_ps(v);
t4_0=_mm256_fmadd_ps(av,b0,t4_0);
t4_1=_mm256_fmadd_ps(av,b1,t4_1);
}
{float v;if(newa){v=a[(size_t)5*as+k];ap[6*k+5]=v;}else{v=ap[6*k+5];}__m256 av=_mm256_set1_ps(v);
t5_0=_mm256_fmadd_ps(av,b0,t5_0);
t5_1=_mm256_fmadd_ps(av,b1,t5_1);
}
}
_mm256_storeu_ps(c+(size_t)0*cs+0,t0_0);
_mm256_storeu_ps(c+(size_t)0*cs+8,t0_1);
_mm256_storeu_ps(c+(size_t)1*cs+0,t1_0);
_mm256_storeu_ps(c+(size_t)1*cs+8,t1_1);
_mm256_storeu_ps(c+(size_t)2*cs+0,t2_0);
_mm256_storeu_ps(c+(size_t)2*cs+8,t2_1);
_mm256_storeu_ps(c+(size_t)3*cs+0,t3_0);
_mm256_storeu_ps(c+(size_t)3*cs+8,t3_1);
_mm256_storeu_ps(c+(size_t)4*cs+0,t4_0);
_mm256_storeu_ps(c+(size_t)4*cs+8,t4_1);
_mm256_storeu_ps(c+(size_t)5*cs+0,t5_0);
_mm256_storeu_ps(c+(size_t)5*cs+8,t5_1);
}
static int first_use_leaf(const float *a,const float *b,float *c,int n,int as,int bs,int cs){
 if(n<32||n>256||n%16)return 0;
 _Alignas(64) float ap[256*256],bp[256*16];
 int i=0;
 if(FIRST_USE_PACK==1){
  for(;i+6<=n;i+=6)for(int k=0;k<n;k++)for(int r=0;r<6;r++)ap[(size_t)i*n+6*k+r]=a[(size_t)(i+r)*as+k];
  for(;i<n;i+=2)for(int k=0;k<n;k++)for(int r=0;r<2;r++)ap[(size_t)i*n+2*k+r]=a[(size_t)(i+r)*as+k];
 }
 for(int j=0;j<n;j+=16){
  first6(a,b+j,ap,bp,c+j,as,bs,cs,n,FIRST_USE_PACK==2&&j==0,1);
  i=6;
  for(;i+6<=n;i+=6){
   if(FIRST_USE_PACK==2&&j==0)first6(a+(size_t)i*as,b+j,ap+(size_t)i*n,bp,c+(size_t)i*cs+j,as,bs,cs,n,1,0);
   else pk6_16(ap+(size_t)i*n,bp,c+(size_t)i*cs+j,cs,n);
  }
  for(;i<n;i+=2){
   if(FIRST_USE_PACK==2&&j==0)first2(a+(size_t)i*as,b+j,ap+(size_t)i*n,bp,c+(size_t)i*cs+j,as,bs,cs,n,1,0);
   else pk2_16(ap+(size_t)i*n,bp,c+(size_t)i*cs+j,cs,n);
  }
 }
 return 1;
}

#ifndef ONE_PACK
#define ONE_PACK 0
#endif
/* Matched 6x16/2x16 kernels, with independent input packing choices.
   packa and packb are constant at each specialization. */
static inline __attribute__((always_inline)) void op2(const float *a,const float *b,float *c,int as,int bs,int cs,int n,int packa){
__m256 t0_0=_mm256_setzero_ps();
__m256 t0_1=_mm256_setzero_ps();
__m256 t1_0=_mm256_setzero_ps();
__m256 t1_1=_mm256_setzero_ps();
#pragma GCC unroll 2
for(int z=0;z<n;z++){
__m256 b0=_mm256_loadu_ps(b+(size_t)z*bs),b1=_mm256_loadu_ps(b+(size_t)z*bs+8);
{__m256 av=_mm256_broadcast_ss(a+(packa?(size_t)z*2+0:(size_t)0*as+z));t0_0=_mm256_fmadd_ps(av,b0,t0_0);t0_1=_mm256_fmadd_ps(av,b1,t0_1);}
{__m256 av=_mm256_broadcast_ss(a+(packa?(size_t)z*2+1:(size_t)1*as+z));t1_0=_mm256_fmadd_ps(av,b0,t1_0);t1_1=_mm256_fmadd_ps(av,b1,t1_1);}
}
_mm256_storeu_ps(c+(size_t)0*cs+0,t0_0);
_mm256_storeu_ps(c+(size_t)0*cs+8,t0_1);
_mm256_storeu_ps(c+(size_t)1*cs+0,t1_0);
_mm256_storeu_ps(c+(size_t)1*cs+8,t1_1);
}
static inline __attribute__((always_inline)) void op6(const float *a,const float *b,float *c,int as,int bs,int cs,int n,int packa){
__m256 t0_0=_mm256_setzero_ps();
__m256 t0_1=_mm256_setzero_ps();
__m256 t1_0=_mm256_setzero_ps();
__m256 t1_1=_mm256_setzero_ps();
__m256 t2_0=_mm256_setzero_ps();
__m256 t2_1=_mm256_setzero_ps();
__m256 t3_0=_mm256_setzero_ps();
__m256 t3_1=_mm256_setzero_ps();
__m256 t4_0=_mm256_setzero_ps();
__m256 t4_1=_mm256_setzero_ps();
__m256 t5_0=_mm256_setzero_ps();
__m256 t5_1=_mm256_setzero_ps();
#pragma GCC unroll 2
for(int z=0;z<n;z++){
__m256 b0=_mm256_loadu_ps(b+(size_t)z*bs),b1=_mm256_loadu_ps(b+(size_t)z*bs+8);
{__m256 av=_mm256_broadcast_ss(a+(packa?(size_t)z*6+0:(size_t)0*as+z));t0_0=_mm256_fmadd_ps(av,b0,t0_0);t0_1=_mm256_fmadd_ps(av,b1,t0_1);}
{__m256 av=_mm256_broadcast_ss(a+(packa?(size_t)z*6+1:(size_t)1*as+z));t1_0=_mm256_fmadd_ps(av,b0,t1_0);t1_1=_mm256_fmadd_ps(av,b1,t1_1);}
{__m256 av=_mm256_broadcast_ss(a+(packa?(size_t)z*6+2:(size_t)2*as+z));t2_0=_mm256_fmadd_ps(av,b0,t2_0);t2_1=_mm256_fmadd_ps(av,b1,t2_1);}
{__m256 av=_mm256_broadcast_ss(a+(packa?(size_t)z*6+3:(size_t)3*as+z));t3_0=_mm256_fmadd_ps(av,b0,t3_0);t3_1=_mm256_fmadd_ps(av,b1,t3_1);}
{__m256 av=_mm256_broadcast_ss(a+(packa?(size_t)z*6+4:(size_t)4*as+z));t4_0=_mm256_fmadd_ps(av,b0,t4_0);t4_1=_mm256_fmadd_ps(av,b1,t4_1);}
{__m256 av=_mm256_broadcast_ss(a+(packa?(size_t)z*6+5:(size_t)5*as+z));t5_0=_mm256_fmadd_ps(av,b0,t5_0);t5_1=_mm256_fmadd_ps(av,b1,t5_1);}
}
_mm256_storeu_ps(c+(size_t)0*cs+0,t0_0);
_mm256_storeu_ps(c+(size_t)0*cs+8,t0_1);
_mm256_storeu_ps(c+(size_t)1*cs+0,t1_0);
_mm256_storeu_ps(c+(size_t)1*cs+8,t1_1);
_mm256_storeu_ps(c+(size_t)2*cs+0,t2_0);
_mm256_storeu_ps(c+(size_t)2*cs+8,t2_1);
_mm256_storeu_ps(c+(size_t)3*cs+0,t3_0);
_mm256_storeu_ps(c+(size_t)3*cs+8,t3_1);
_mm256_storeu_ps(c+(size_t)4*cs+0,t4_0);
_mm256_storeu_ps(c+(size_t)4*cs+8,t4_1);
_mm256_storeu_ps(c+(size_t)5*cs+0,t5_0);
_mm256_storeu_ps(c+(size_t)5*cs+8,t5_1);
}
static inline __attribute__((always_inline)) void op_leaf_impl(const float *a,const float *b,float *c,int n,int as,int bs,int cs,int pa,int pb){
 _Alignas(64) float ap[256*256],bp[256*16];
 int i=0;
 if(pa){
  for(;i+6<=n;i+=6)for(int z=0;z<n;z++)for(int t=0;t<6;t++)ap[(size_t)i*n+6*z+t]=a[(size_t)(i+t)*as+z];
  for(;i<n;i+=2)for(int z=0;z<n;z++)for(int t=0;t<2;t++)ap[(size_t)i*n+2*z+t]=a[(size_t)(i+t)*as+z];
 }
 for(int j=0;j<n;j+=16){
  if(pb)for(int z=0;z<n;z++)memcpy(bp+16*z,b+(size_t)z*bs+j,16*sizeof(float));
  const float *bb=pb?bp:b+j;int stride=pb?16:bs;
  i=0;
  for(;i+6<=n;i+=6)op6(pa?ap+(size_t)i*n:a+(size_t)i*as,bb,c+(size_t)i*cs+j,as,stride,cs,n,pa);
  for(;i<n;i+=2)op2(pa?ap+(size_t)i*n:a+(size_t)i*as,bb,c+(size_t)i*cs+j,as,stride,cs,n,pa);
 }
}
static int one_pack_leaf(const float *a,const float *b,float *c,int n,int as,int bs,int cs){
 if(n<32||n>256||n%16)return 0;
 if(ONE_PACK==1)op_leaf_impl(a,b,c,n,as,bs,cs,1,0);
 else if(ONE_PACK==2)op_leaf_impl(a,b,c,n,as,bs,cs,0,1);
 else if(ONE_PACK==3)op_leaf_impl(a,b,c,n,as,bs,cs,0,0);
 else if(ONE_PACK==4)op_leaf_impl(a,b,c,n,as,bs,cs,1,1);
 else {
  /* Prefer packing the operand with larger source row stride, on
     ties prefer B. This is a heuristic, not a cache cost certificate. */
  if(as>bs)op_leaf_impl(a,b,c,n,as,bs,cs,1,0);
  else op_leaf_impl(a,b,c,n,as,bs,cs,0,1);
 }
 return 1;
}

#ifndef PACK_COVER
#define PACK_COVER 0
#endif
#if PACK_COVER
#include "pack_cover_generated.h"
#endif
#ifndef PIPE_LEAF
#define PIPE_LEAF 0
#endif
#if PIPE_LEAF
#include "pipe_leaf_generated.h"
#endif
#ifndef COLOR_PACK
#define COLOR_PACK 0
#endif
/* 64-set, 64-byte-line L1 model. Each packed B row occupies one line.
   Avoid A/C sets when the corresponding source row strides repeat
   modulo 4096 bytes. Other strides use the dense control. */
typedef struct {const float *b;int start,len;} color_run;
static inline uint64_t color_mask(const float *p,int count){
 uintptr_t lo=(uintptr_t)p>>6,hi=((uintptr_t)(p+count-1))>>6;
 uint64_t mask=0;for(uintptr_t x=lo;x<=hi;x++)mask|=UINT64_C(1)<<(x&63);
 return mask;
}
static inline __attribute__((always_inline)) void color2(const float *a,float *c,int as,int cs,const color_run *runs,int nr){
__m256 t0_0=_mm256_setzero_ps();
__m256 t0_1=_mm256_setzero_ps();
__m256 t1_0=_mm256_setzero_ps();
__m256 t1_1=_mm256_setzero_ps();
for(int u=0;u<nr;u++){const float *b=runs[u].b;int k0=runs[u].start,len=runs[u].len;
#pragma GCC unroll 2
for(int z=0;z<len;z++){
__m256 b0=_mm256_load_ps(b+16*z),b1=_mm256_load_ps(b+16*z+8);
{__m256 av=_mm256_broadcast_ss(a+(size_t)0*as+k0+z);t0_0=_mm256_fmadd_ps(av,b0,t0_0);t0_1=_mm256_fmadd_ps(av,b1,t0_1);}
{__m256 av=_mm256_broadcast_ss(a+(size_t)1*as+k0+z);t1_0=_mm256_fmadd_ps(av,b0,t1_0);t1_1=_mm256_fmadd_ps(av,b1,t1_1);}
}}
_mm256_storeu_ps(c+(size_t)0*cs+0,t0_0);
_mm256_storeu_ps(c+(size_t)0*cs+8,t0_1);
_mm256_storeu_ps(c+(size_t)1*cs+0,t1_0);
_mm256_storeu_ps(c+(size_t)1*cs+8,t1_1);
}
static inline __attribute__((always_inline)) void color6(const float *a,float *c,int as,int cs,const color_run *runs,int nr){
__m256 t0_0=_mm256_setzero_ps();
__m256 t0_1=_mm256_setzero_ps();
__m256 t1_0=_mm256_setzero_ps();
__m256 t1_1=_mm256_setzero_ps();
__m256 t2_0=_mm256_setzero_ps();
__m256 t2_1=_mm256_setzero_ps();
__m256 t3_0=_mm256_setzero_ps();
__m256 t3_1=_mm256_setzero_ps();
__m256 t4_0=_mm256_setzero_ps();
__m256 t4_1=_mm256_setzero_ps();
__m256 t5_0=_mm256_setzero_ps();
__m256 t5_1=_mm256_setzero_ps();
for(int u=0;u<nr;u++){const float *b=runs[u].b;int k0=runs[u].start,len=runs[u].len;
#pragma GCC unroll 2
for(int z=0;z<len;z++){
__m256 b0=_mm256_load_ps(b+16*z),b1=_mm256_load_ps(b+16*z+8);
{__m256 av=_mm256_broadcast_ss(a+(size_t)0*as+k0+z);t0_0=_mm256_fmadd_ps(av,b0,t0_0);t0_1=_mm256_fmadd_ps(av,b1,t0_1);}
{__m256 av=_mm256_broadcast_ss(a+(size_t)1*as+k0+z);t1_0=_mm256_fmadd_ps(av,b0,t1_0);t1_1=_mm256_fmadd_ps(av,b1,t1_1);}
{__m256 av=_mm256_broadcast_ss(a+(size_t)2*as+k0+z);t2_0=_mm256_fmadd_ps(av,b0,t2_0);t2_1=_mm256_fmadd_ps(av,b1,t2_1);}
{__m256 av=_mm256_broadcast_ss(a+(size_t)3*as+k0+z);t3_0=_mm256_fmadd_ps(av,b0,t3_0);t3_1=_mm256_fmadd_ps(av,b1,t3_1);}
{__m256 av=_mm256_broadcast_ss(a+(size_t)4*as+k0+z);t4_0=_mm256_fmadd_ps(av,b0,t4_0);t4_1=_mm256_fmadd_ps(av,b1,t4_1);}
{__m256 av=_mm256_broadcast_ss(a+(size_t)5*as+k0+z);t5_0=_mm256_fmadd_ps(av,b0,t5_0);t5_1=_mm256_fmadd_ps(av,b1,t5_1);}
}}
_mm256_storeu_ps(c+(size_t)0*cs+0,t0_0);
_mm256_storeu_ps(c+(size_t)0*cs+8,t0_1);
_mm256_storeu_ps(c+(size_t)1*cs+0,t1_0);
_mm256_storeu_ps(c+(size_t)1*cs+8,t1_1);
_mm256_storeu_ps(c+(size_t)2*cs+0,t2_0);
_mm256_storeu_ps(c+(size_t)2*cs+8,t2_1);
_mm256_storeu_ps(c+(size_t)3*cs+0,t3_0);
_mm256_storeu_ps(c+(size_t)3*cs+8,t3_1);
_mm256_storeu_ps(c+(size_t)4*cs+0,t4_0);
_mm256_storeu_ps(c+(size_t)4*cs+8,t4_1);
_mm256_storeu_ps(c+(size_t)5*cs+0,t5_0);
_mm256_storeu_ps(c+(size_t)5*cs+8,t5_1);
}
static int color_leaf(const float *a,const float *b,float *c,int n,int as,int bs,int cs){
 if(n<32||n>256||n%32)return 0;
 /* 8 pages, one for every 32 K rows. */
 _Alignas(4096) float bp[8*1024];
 color_run runs[256];
 int ap=(as%1024==0),cp=(cs%1024==0);
 if(COLOR_PACK==2&&!ap&&!cp)return 0;
 for(int j=0;j<n;j+=16){
  int nr=0;
  if(COLOR_PACK==1){
   for(int k=0;k<n;k++)memcpy(bp+16*k,b+(size_t)k*bs+j,64);
   runs[nr++]=(color_run){bp,0,n};
  }else for(int k0=0;k0<n;k0+=32){
   uint64_t mask=0;
   if(COLOR_PACK==2){
    if(ap)mask|=color_mask(a+k0,32);
    if(cp)mask|=color_mask(c+j,16);
   }
   float *page=bp+(size_t)(k0/32)*1024;
   int z=0;
   /* Prefer one contiguous 32-line run if available. */
   int first=-1;
   for(int start=0;start<=32;start++)if(!(mask&(UINT64_C(0xffffffff)<<start))){first=start;break;}
   if(first>=0){
    for(;z<32;z++)memcpy(page+16*(first+z),b+(size_t)(k0+z)*bs+j,64);
    runs[nr++]=(color_run){page+16*first,k0,32};
   }else{
    for(int set=0;set<64&&z<32;){
     if((mask>>set)&1u){set++;continue;}
     int start=set,begin=z;
     while(set<64&&z<32&&!((mask>>set)&1u)){
      memcpy(page+16*set,b+(size_t)(k0+z)*bs+j,64);set++;z++;
     }
     runs[nr++]=(color_run){page+16*start,k0+begin,z-begin};
    }
    if(z!=32)return 0; /* impossible for <=5 forbidden sets */
   }
  }
  int i=0;
  for(;i+6<=n;i+=6)color6(a+(size_t)i*as,c+(size_t)i*cs+j,as,cs,runs,nr);
  for(;i<n;i+=2)color2(a+(size_t)i*as,c+(size_t)i*cs+j,as,cs,runs,nr);
 }
 return 1;
}


#ifndef WALK_LEAF
#define WALK_LEAF 0
#endif
#ifndef WALK_K
#define WALK_K 64
#endif
/* Same packed B, same 4x16 microkernel, different legal walks of
   (row tile, column tile, contraction layer). */
static inline __attribute__((always_inline)) void walk_tile(const float *a,const float *bp,float *c,int n,int as,int cs,int i,int j,int t,int kstep){
 int k=t*kstep;
 int nk=mn(kstep,n-k);
 uk4_16(a+(size_t)(4*i)*as+k,bp+(size_t)j*n*16+16*k,c+(size_t)(4*i)*cs+16*j,as,16,cs,nk,t!=0);
}
static int walk_leaf(const float *a,const float *b,float *c,int n,int as,int bs,int cs){
 if(n<32||n>256||n%16)return 0;
 _Alignas(64) float bp[256*256];
 int I=n/4,J=n/16,T=(n+WALK_K-1)/WALK_K;
 for(int j=0;j<J;j++)for(int k=0;k<n;k++)
  memcpy(bp+(size_t)j*n*16+16*k,b+(size_t)k*bs+16*j,16*sizeof(float));
 if(WALK_LEAF==1){ /* layer outer; B-biased snake, reverse whole path */
  for(int t=0;t<T;t++)for(int l=0;l<I*J;l++){
   int p=(t&1)?I*J-1-l:l,j=p/I,i=p%I;
   if(j&1)i=I-1-i;
   walk_tile(a,bp,c,n,as,cs,i,j,t,WALK_K);
  }
 }else if(WALK_LEAF==2){ /* B panel outer, alternating row direction */
  for(int j=0;j<J;j++)for(int t=0;t<T;t++)for(int l=0;l<I;l++){
   int i=((j*T+t)&1)?I-1-l:l;
   walk_tile(a,bp,c,n,as,cs,i,j,t,WALK_K);
  }
 }else if(WALK_LEAF==3){ /* A panel outer, alternating column direction */
  for(int i=0;i<I;i++)for(int t=0;t<T;t++)for(int l=0;l<J;l++){
   int j=((i*T+t)&1)?J-1-l:l;
   walk_tile(a,bp,c,n,as,cs,i,j,t,WALK_K);
  }
 }else if(WALK_LEAF==4){ /* C tile outer, all K at once */
  for(int j=0;j<J;j++)for(int l=0;l<I;l++){
   int i=(j&1)?I-1-l:l;
   walk_tile(a,bp,c,n,as,cs,i,j,0,n);
  }
 }else{ /* layer outer; A-biased snake */
  for(int t=0;t<T;t++)for(int l=0;l<I*J;l++){
   int p=(t&1)?I*J-1-l:l,i=p/J,j=p%J;
   if(i&1)j=J-1-j;
   walk_tile(a,bp,c,n,as,cs,i,j,t,WALK_K);
  }
 }
 return 1;
}

static void base(const float *a,const float *b,float *c,int m,int n,int k,int as,int bs,int cs){
#if PACK_COVER
 if(m==n&&n==k&&pack_cover_leaf(a,b,c,n,as,bs,cs))return;
#endif
#if PIPE_LEAF
 if(m==n&&n==k&&pipe_leaf(a,b,c,n,as,bs,cs))return;
#endif
 if(WALK_LEAF && m==n&&n==k&&walk_leaf(a,b,c,n,as,bs,cs))return;
 if(COLOR_PACK && m==n&&n==k&&color_leaf(a,b,c,n,as,bs,cs))return;
 if(ONE_PACK && m==n && n==k && one_pack_leaf(a,b,c,n,as,bs,cs))return;
 if(FIRST_USE_PACK && m==n && n==k && first_use_leaf(a,b,c,n,as,bs,cs))return;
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
static inline __attribute__((always_inline)) void pk2_16_out(const float *a,const float *b,float *c,int cs,int k,int mode){
__m256 c0_0=_mm256_setzero_ps();
__m256 c0_1=_mm256_setzero_ps();
__m256 c1_0=_mm256_setzero_ps();
__m256 c1_1=_mm256_setzero_ps();
#pragma GCC unroll 2
for(int z=0;z<k;z++){
__m256 b0=_mm256_load_ps(b+16*z),b1=_mm256_load_ps(b+16*z+8);
__m256 a0=_mm256_broadcast_ss(a+z*2+0);c0_0=_mm256_fmadd_ps(a0,b0,c0_0);c0_1=_mm256_fmadd_ps(a0,b1,c0_1);
__m256 a1=_mm256_broadcast_ss(a+z*2+1);c1_0=_mm256_fmadd_ps(a1,b0,c1_0);c1_1=_mm256_fmadd_ps(a1,b1,c1_1);
}
if(mode>0)c0_0=_mm256_add_ps(_mm256_loadu_ps(c+0*cs+0),c0_0);else if(mode<0)c0_0=_mm256_sub_ps(_mm256_loadu_ps(c+0*cs+0),c0_0);_mm256_storeu_ps(c+0*cs+0,c0_0);
if(mode>0)c0_1=_mm256_add_ps(_mm256_loadu_ps(c+0*cs+8),c0_1);else if(mode<0)c0_1=_mm256_sub_ps(_mm256_loadu_ps(c+0*cs+8),c0_1);_mm256_storeu_ps(c+0*cs+8,c0_1);
if(mode>0)c1_0=_mm256_add_ps(_mm256_loadu_ps(c+1*cs+0),c1_0);else if(mode<0)c1_0=_mm256_sub_ps(_mm256_loadu_ps(c+1*cs+0),c1_0);_mm256_storeu_ps(c+1*cs+0,c1_0);
if(mode>0)c1_1=_mm256_add_ps(_mm256_loadu_ps(c+1*cs+8),c1_1);else if(mode<0)c1_1=_mm256_sub_ps(_mm256_loadu_ps(c+1*cs+8),c1_1);_mm256_storeu_ps(c+1*cs+8,c1_1);
}
static inline __attribute__((always_inline)) void pk4_16_out(const float *a,const float *b,float *c,int cs,int k,int mode){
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
__m256 b0=_mm256_load_ps(b+16*z),b1=_mm256_load_ps(b+16*z+8);
__m256 a0=_mm256_broadcast_ss(a+z*4+0);c0_0=_mm256_fmadd_ps(a0,b0,c0_0);c0_1=_mm256_fmadd_ps(a0,b1,c0_1);
__m256 a1=_mm256_broadcast_ss(a+z*4+1);c1_0=_mm256_fmadd_ps(a1,b0,c1_0);c1_1=_mm256_fmadd_ps(a1,b1,c1_1);
__m256 a2=_mm256_broadcast_ss(a+z*4+2);c2_0=_mm256_fmadd_ps(a2,b0,c2_0);c2_1=_mm256_fmadd_ps(a2,b1,c2_1);
__m256 a3=_mm256_broadcast_ss(a+z*4+3);c3_0=_mm256_fmadd_ps(a3,b0,c3_0);c3_1=_mm256_fmadd_ps(a3,b1,c3_1);
}
if(mode>0)c0_0=_mm256_add_ps(_mm256_loadu_ps(c+0*cs+0),c0_0);else if(mode<0)c0_0=_mm256_sub_ps(_mm256_loadu_ps(c+0*cs+0),c0_0);_mm256_storeu_ps(c+0*cs+0,c0_0);
if(mode>0)c0_1=_mm256_add_ps(_mm256_loadu_ps(c+0*cs+8),c0_1);else if(mode<0)c0_1=_mm256_sub_ps(_mm256_loadu_ps(c+0*cs+8),c0_1);_mm256_storeu_ps(c+0*cs+8,c0_1);
if(mode>0)c1_0=_mm256_add_ps(_mm256_loadu_ps(c+1*cs+0),c1_0);else if(mode<0)c1_0=_mm256_sub_ps(_mm256_loadu_ps(c+1*cs+0),c1_0);_mm256_storeu_ps(c+1*cs+0,c1_0);
if(mode>0)c1_1=_mm256_add_ps(_mm256_loadu_ps(c+1*cs+8),c1_1);else if(mode<0)c1_1=_mm256_sub_ps(_mm256_loadu_ps(c+1*cs+8),c1_1);_mm256_storeu_ps(c+1*cs+8,c1_1);
if(mode>0)c2_0=_mm256_add_ps(_mm256_loadu_ps(c+2*cs+0),c2_0);else if(mode<0)c2_0=_mm256_sub_ps(_mm256_loadu_ps(c+2*cs+0),c2_0);_mm256_storeu_ps(c+2*cs+0,c2_0);
if(mode>0)c2_1=_mm256_add_ps(_mm256_loadu_ps(c+2*cs+8),c2_1);else if(mode<0)c2_1=_mm256_sub_ps(_mm256_loadu_ps(c+2*cs+8),c2_1);_mm256_storeu_ps(c+2*cs+8,c2_1);
if(mode>0)c3_0=_mm256_add_ps(_mm256_loadu_ps(c+3*cs+0),c3_0);else if(mode<0)c3_0=_mm256_sub_ps(_mm256_loadu_ps(c+3*cs+0),c3_0);_mm256_storeu_ps(c+3*cs+0,c3_0);
if(mode>0)c3_1=_mm256_add_ps(_mm256_loadu_ps(c+3*cs+8),c3_1);else if(mode<0)c3_1=_mm256_sub_ps(_mm256_loadu_ps(c+3*cs+8),c3_1);_mm256_storeu_ps(c+3*cs+8,c3_1);
}
static inline __attribute__((always_inline)) void pk6_16_out(const float *a,const float *b,float *c,int cs,int k,int mode){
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
__m256 b0=_mm256_load_ps(b+16*z),b1=_mm256_load_ps(b+16*z+8);
__m256 a0=_mm256_broadcast_ss(a+z*6+0);c0_0=_mm256_fmadd_ps(a0,b0,c0_0);c0_1=_mm256_fmadd_ps(a0,b1,c0_1);
__m256 a1=_mm256_broadcast_ss(a+z*6+1);c1_0=_mm256_fmadd_ps(a1,b0,c1_0);c1_1=_mm256_fmadd_ps(a1,b1,c1_1);
__m256 a2=_mm256_broadcast_ss(a+z*6+2);c2_0=_mm256_fmadd_ps(a2,b0,c2_0);c2_1=_mm256_fmadd_ps(a2,b1,c2_1);
__m256 a3=_mm256_broadcast_ss(a+z*6+3);c3_0=_mm256_fmadd_ps(a3,b0,c3_0);c3_1=_mm256_fmadd_ps(a3,b1,c3_1);
__m256 a4=_mm256_broadcast_ss(a+z*6+4);c4_0=_mm256_fmadd_ps(a4,b0,c4_0);c4_1=_mm256_fmadd_ps(a4,b1,c4_1);
__m256 a5=_mm256_broadcast_ss(a+z*6+5);c5_0=_mm256_fmadd_ps(a5,b0,c5_0);c5_1=_mm256_fmadd_ps(a5,b1,c5_1);
}
if(mode>0)c0_0=_mm256_add_ps(_mm256_loadu_ps(c+0*cs+0),c0_0);else if(mode<0)c0_0=_mm256_sub_ps(_mm256_loadu_ps(c+0*cs+0),c0_0);_mm256_storeu_ps(c+0*cs+0,c0_0);
if(mode>0)c0_1=_mm256_add_ps(_mm256_loadu_ps(c+0*cs+8),c0_1);else if(mode<0)c0_1=_mm256_sub_ps(_mm256_loadu_ps(c+0*cs+8),c0_1);_mm256_storeu_ps(c+0*cs+8,c0_1);
if(mode>0)c1_0=_mm256_add_ps(_mm256_loadu_ps(c+1*cs+0),c1_0);else if(mode<0)c1_0=_mm256_sub_ps(_mm256_loadu_ps(c+1*cs+0),c1_0);_mm256_storeu_ps(c+1*cs+0,c1_0);
if(mode>0)c1_1=_mm256_add_ps(_mm256_loadu_ps(c+1*cs+8),c1_1);else if(mode<0)c1_1=_mm256_sub_ps(_mm256_loadu_ps(c+1*cs+8),c1_1);_mm256_storeu_ps(c+1*cs+8,c1_1);
if(mode>0)c2_0=_mm256_add_ps(_mm256_loadu_ps(c+2*cs+0),c2_0);else if(mode<0)c2_0=_mm256_sub_ps(_mm256_loadu_ps(c+2*cs+0),c2_0);_mm256_storeu_ps(c+2*cs+0,c2_0);
if(mode>0)c2_1=_mm256_add_ps(_mm256_loadu_ps(c+2*cs+8),c2_1);else if(mode<0)c2_1=_mm256_sub_ps(_mm256_loadu_ps(c+2*cs+8),c2_1);_mm256_storeu_ps(c+2*cs+8,c2_1);
if(mode>0)c3_0=_mm256_add_ps(_mm256_loadu_ps(c+3*cs+0),c3_0);else if(mode<0)c3_0=_mm256_sub_ps(_mm256_loadu_ps(c+3*cs+0),c3_0);_mm256_storeu_ps(c+3*cs+0,c3_0);
if(mode>0)c3_1=_mm256_add_ps(_mm256_loadu_ps(c+3*cs+8),c3_1);else if(mode<0)c3_1=_mm256_sub_ps(_mm256_loadu_ps(c+3*cs+8),c3_1);_mm256_storeu_ps(c+3*cs+8,c3_1);
if(mode>0)c4_0=_mm256_add_ps(_mm256_loadu_ps(c+4*cs+0),c4_0);else if(mode<0)c4_0=_mm256_sub_ps(_mm256_loadu_ps(c+4*cs+0),c4_0);_mm256_storeu_ps(c+4*cs+0,c4_0);
if(mode>0)c4_1=_mm256_add_ps(_mm256_loadu_ps(c+4*cs+8),c4_1);else if(mode<0)c4_1=_mm256_sub_ps(_mm256_loadu_ps(c+4*cs+8),c4_1);_mm256_storeu_ps(c+4*cs+8,c4_1);
if(mode>0)c5_0=_mm256_add_ps(_mm256_loadu_ps(c+5*cs+0),c5_0);else if(mode<0)c5_0=_mm256_sub_ps(_mm256_loadu_ps(c+5*cs+0),c5_0);_mm256_storeu_ps(c+5*cs+0,c5_0);
if(mode>0)c5_1=_mm256_add_ps(_mm256_loadu_ps(c+5*cs+8),c5_1);else if(mode<0)c5_1=_mm256_sub_ps(_mm256_loadu_ps(c+5*cs+8),c5_1);_mm256_storeu_ps(c+5*cs+8,c5_1);
}

#ifndef FUSE_OUTPUT
#define FUSE_OUTPUT 0
#endif
#ifndef FUSE_LEAF
#define FUSE_LEAF 0
#endif
#ifndef FUSE_MAX
#define FUSE_MAX 128
#endif
/* Last-level bilinear forms computed directly into microkernel packing.
   Each expression is generated from a signed support of the rank-7 tensor.
   No materialized S/T matrices. */
static inline __attribute__((always_inline)) void fp1(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *c,int h,int as,int bs,int cs,float *ap,float *bp,int mode){
 int i=0;
 if(FUSE_LEAF==6){
  for(;i+6<=h;i+=6)for(int z=0;z<h;z++)for(int t=0;t<6;t++){size_t off=(size_t)(i+t)*as+z;ap[(size_t)i*h+6*z+t]=a0[off];}
  for(;i<h;i+=2)for(int z=0;z<h;z++)for(int t=0;t<2;t++){size_t off=(size_t)(i+t)*as+z;ap[(size_t)i*h+2*z+t]=a0[off];}
 }else {
  for(;i<h;i+=4)for(int z=0;z<h;z++)for(int t=0;t<4;t++){size_t off=(size_t)(i+t)*as+z;ap[(size_t)i*h+4*z+t]=a0[off];}
 }
 for(int j=0;j<h;j+=16){
  for(int z=0;z<h;z++)for(int t=0;t<16;t+=8){size_t off=(size_t)z*bs+j+t;_mm256_store_ps(bp+16*z+t,_mm256_loadu_ps(b0+off));}
  if(FUSE_LEAF==6){
   i=0;for(;i+6<=h;i+=6)pk6_16_out(ap+(size_t)i*h,bp,c+(size_t)i*cs+j,cs,h,mode);
   for(;i<h;i+=2)pk2_16_out(ap+(size_t)i*h,bp,c+(size_t)i*cs+j,cs,h,mode);
  }else for(i=0;i<h;i+=4)pk4_16_out(ap+(size_t)i*h,bp,c+(size_t)i*cs+j,cs,h,mode);
 }
}
static inline __attribute__((always_inline)) void fp2(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *c,int h,int as,int bs,int cs,float *ap,float *bp,int mode){
 int i=0;
 if(FUSE_LEAF==6){
  for(;i+6<=h;i+=6)for(int z=0;z<h;z++)for(int t=0;t<6;t++){size_t off=(size_t)(i+t)*as+z;ap[(size_t)i*h+6*z+t]=a1[off];}
  for(;i<h;i+=2)for(int z=0;z<h;z++)for(int t=0;t<2;t++){size_t off=(size_t)(i+t)*as+z;ap[(size_t)i*h+2*z+t]=a1[off];}
 }else {
  for(;i<h;i+=4)for(int z=0;z<h;z++)for(int t=0;t<4;t++){size_t off=(size_t)(i+t)*as+z;ap[(size_t)i*h+4*z+t]=a1[off];}
 }
 for(int j=0;j<h;j+=16){
  for(int z=0;z<h;z++)for(int t=0;t<16;t+=8){size_t off=(size_t)z*bs+j+t;_mm256_store_ps(bp+16*z+t,_mm256_loadu_ps(b2+off));}
  if(FUSE_LEAF==6){
   i=0;for(;i+6<=h;i+=6)pk6_16_out(ap+(size_t)i*h,bp,c+(size_t)i*cs+j,cs,h,mode);
   for(;i<h;i+=2)pk2_16_out(ap+(size_t)i*h,bp,c+(size_t)i*cs+j,cs,h,mode);
  }else for(i=0;i<h;i+=4)pk4_16_out(ap+(size_t)i*h,bp,c+(size_t)i*cs+j,cs,h,mode);
 }
}
static inline __attribute__((always_inline)) void fp3(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *c,int h,int as,int bs,int cs,float *ap,float *bp,int mode){
 int i=0;
 if(FUSE_LEAF==6){
  for(;i+6<=h;i+=6)for(int z=0;z<h;z++)for(int t=0;t<6;t++){size_t off=(size_t)(i+t)*as+z;ap[(size_t)i*h+6*z+t]=a1[off]-((a2[off]+a3[off])-a0[off]);}
  for(;i<h;i+=2)for(int z=0;z<h;z++)for(int t=0;t<2;t++){size_t off=(size_t)(i+t)*as+z;ap[(size_t)i*h+2*z+t]=a1[off]-((a2[off]+a3[off])-a0[off]);}
 }else {
  for(;i<h;i+=4)for(int z=0;z<h;z++)for(int t=0;t<4;t++){size_t off=(size_t)(i+t)*as+z;ap[(size_t)i*h+4*z+t]=a1[off]-((a2[off]+a3[off])-a0[off]);}
 }
 for(int j=0;j<h;j+=16){
  for(int z=0;z<h;z++)for(int t=0;t<16;t+=8){size_t off=(size_t)z*bs+j+t;_mm256_store_ps(bp+16*z+t,_mm256_loadu_ps(b3+off));}
  if(FUSE_LEAF==6){
   i=0;for(;i+6<=h;i+=6)pk6_16_out(ap+(size_t)i*h,bp,c+(size_t)i*cs+j,cs,h,mode);
   for(;i<h;i+=2)pk2_16_out(ap+(size_t)i*h,bp,c+(size_t)i*cs+j,cs,h,mode);
  }else for(i=0;i<h;i+=4)pk4_16_out(ap+(size_t)i*h,bp,c+(size_t)i*cs+j,cs,h,mode);
 }
}
static inline __attribute__((always_inline)) void fp4(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *c,int h,int as,int bs,int cs,float *ap,float *bp,int mode){
 int i=0;
 if(FUSE_LEAF==6){
  for(;i+6<=h;i+=6)for(int z=0;z<h;z++)for(int t=0;t<6;t++){size_t off=(size_t)(i+t)*as+z;ap[(size_t)i*h+6*z+t]=a3[off];}
  for(;i<h;i+=2)for(int z=0;z<h;z++)for(int t=0;t<2;t++){size_t off=(size_t)(i+t)*as+z;ap[(size_t)i*h+2*z+t]=a3[off];}
 }else {
  for(;i<h;i+=4)for(int z=0;z<h;z++)for(int t=0;t<4;t++){size_t off=(size_t)(i+t)*as+z;ap[(size_t)i*h+4*z+t]=a3[off];}
 }
 for(int j=0;j<h;j+=16){
  for(int z=0;z<h;z++)for(int t=0;t<16;t+=8){size_t off=(size_t)z*bs+j+t;_mm256_store_ps(bp+16*z+t,_mm256_sub_ps(_mm256_sub_ps(_mm256_loadu_ps(b3+off),_mm256_sub_ps(_mm256_loadu_ps(b1+off),_mm256_loadu_ps(b0+off))),_mm256_loadu_ps(b2+off)));}
  if(FUSE_LEAF==6){
   i=0;for(;i+6<=h;i+=6)pk6_16_out(ap+(size_t)i*h,bp,c+(size_t)i*cs+j,cs,h,mode);
   for(;i<h;i+=2)pk2_16_out(ap+(size_t)i*h,bp,c+(size_t)i*cs+j,cs,h,mode);
  }else for(i=0;i<h;i+=4)pk4_16_out(ap+(size_t)i*h,bp,c+(size_t)i*cs+j,cs,h,mode);
 }
}
static inline __attribute__((always_inline)) void fp5(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *c,int h,int as,int bs,int cs,float *ap,float *bp,int mode){
 int i=0;
 if(FUSE_LEAF==6){
  for(;i+6<=h;i+=6)for(int z=0;z<h;z++)for(int t=0;t<6;t++){size_t off=(size_t)(i+t)*as+z;ap[(size_t)i*h+6*z+t]=a2[off]+a3[off];}
  for(;i<h;i+=2)for(int z=0;z<h;z++)for(int t=0;t<2;t++){size_t off=(size_t)(i+t)*as+z;ap[(size_t)i*h+2*z+t]=a2[off]+a3[off];}
 }else {
  for(;i<h;i+=4)for(int z=0;z<h;z++)for(int t=0;t<4;t++){size_t off=(size_t)(i+t)*as+z;ap[(size_t)i*h+4*z+t]=a2[off]+a3[off];}
 }
 for(int j=0;j<h;j+=16){
  for(int z=0;z<h;z++)for(int t=0;t<16;t+=8){size_t off=(size_t)z*bs+j+t;_mm256_store_ps(bp+16*z+t,_mm256_sub_ps(_mm256_loadu_ps(b1+off),_mm256_loadu_ps(b0+off)));}
  if(FUSE_LEAF==6){
   i=0;for(;i+6<=h;i+=6)pk6_16_out(ap+(size_t)i*h,bp,c+(size_t)i*cs+j,cs,h,mode);
   for(;i<h;i+=2)pk2_16_out(ap+(size_t)i*h,bp,c+(size_t)i*cs+j,cs,h,mode);
  }else for(i=0;i<h;i+=4)pk4_16_out(ap+(size_t)i*h,bp,c+(size_t)i*cs+j,cs,h,mode);
 }
}
static inline __attribute__((always_inline)) void fp6(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *c,int h,int as,int bs,int cs,float *ap,float *bp,int mode){
 int i=0;
 if(FUSE_LEAF==6){
  for(;i+6<=h;i+=6)for(int z=0;z<h;z++)for(int t=0;t<6;t++){size_t off=(size_t)(i+t)*as+z;ap[(size_t)i*h+6*z+t]=(a2[off]+a3[off])-a0[off];}
  for(;i<h;i+=2)for(int z=0;z<h;z++)for(int t=0;t<2;t++){size_t off=(size_t)(i+t)*as+z;ap[(size_t)i*h+2*z+t]=(a2[off]+a3[off])-a0[off];}
 }else {
  for(;i<h;i+=4)for(int z=0;z<h;z++)for(int t=0;t<4;t++){size_t off=(size_t)(i+t)*as+z;ap[(size_t)i*h+4*z+t]=(a2[off]+a3[off])-a0[off];}
 }
 for(int j=0;j<h;j+=16){
  for(int z=0;z<h;z++)for(int t=0;t<16;t+=8){size_t off=(size_t)z*bs+j+t;_mm256_store_ps(bp+16*z+t,_mm256_sub_ps(_mm256_loadu_ps(b3+off),_mm256_sub_ps(_mm256_loadu_ps(b1+off),_mm256_loadu_ps(b0+off))));}
  if(FUSE_LEAF==6){
   i=0;for(;i+6<=h;i+=6)pk6_16_out(ap+(size_t)i*h,bp,c+(size_t)i*cs+j,cs,h,mode);
   for(;i<h;i+=2)pk2_16_out(ap+(size_t)i*h,bp,c+(size_t)i*cs+j,cs,h,mode);
  }else for(i=0;i<h;i+=4)pk4_16_out(ap+(size_t)i*h,bp,c+(size_t)i*cs+j,cs,h,mode);
 }
}
static inline __attribute__((always_inline)) void fp7(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *c,int h,int as,int bs,int cs,float *ap,float *bp,int mode){
 int i=0;
 if(FUSE_LEAF==6){
  for(;i+6<=h;i+=6)for(int z=0;z<h;z++)for(int t=0;t<6;t++){size_t off=(size_t)(i+t)*as+z;ap[(size_t)i*h+6*z+t]=a0[off]-a2[off];}
  for(;i<h;i+=2)for(int z=0;z<h;z++)for(int t=0;t<2;t++){size_t off=(size_t)(i+t)*as+z;ap[(size_t)i*h+2*z+t]=a0[off]-a2[off];}
 }else {
  for(;i<h;i+=4)for(int z=0;z<h;z++)for(int t=0;t<4;t++){size_t off=(size_t)(i+t)*as+z;ap[(size_t)i*h+4*z+t]=a0[off]-a2[off];}
 }
 for(int j=0;j<h;j+=16){
  for(int z=0;z<h;z++)for(int t=0;t<16;t+=8){size_t off=(size_t)z*bs+j+t;_mm256_store_ps(bp+16*z+t,_mm256_sub_ps(_mm256_loadu_ps(b3+off),_mm256_loadu_ps(b1+off)));}
  if(FUSE_LEAF==6){
   i=0;for(;i+6<=h;i+=6)pk6_16_out(ap+(size_t)i*h,bp,c+(size_t)i*cs+j,cs,h,mode);
   for(;i<h;i+=2)pk2_16_out(ap+(size_t)i*h,bp,c+(size_t)i*cs+j,cs,h,mode);
  }else for(i=0;i<h;i+=4)pk4_16_out(ap+(size_t)i*h,bp,c+(size_t)i*cs+j,cs,h,mode);
 }
}
#ifndef SHARED_FMA
#define SHARED_FMA 0
#endif
/* Shared-prefix contraction: P1, P2, P6, P5, P7, -P4, P3.
   Seven independent packed operand forms, no full product temporaries. */
static inline __attribute__((always_inline)) void sh2_16(const float *ap,const float *bp,int h,int cs,float *c0,float *c1,float *c2,float *c3){
size_t az=(size_t)h*h,bz=(size_t)h*16;
__m256 x0=_mm256_setzero_ps();
__m256 x1=_mm256_setzero_ps();
__m256 x2=_mm256_setzero_ps();
__m256 x3=_mm256_setzero_ps();
{
const float *aa=ap+0*az,*bb=bp+0*bz;
#pragma GCC unroll 2
for(int k=0;k<h;k++){
__m256 b0=_mm256_load_ps(bb+16*k+0);
__m256 b1=_mm256_load_ps(bb+16*k+8);
{__m256 a=_mm256_broadcast_ss(aa+2*k+0);
x0=_mm256_fmadd_ps(a,b0,x0);
x1=_mm256_fmadd_ps(a,b1,x1);
}
{__m256 a=_mm256_broadcast_ss(aa+2*k+1);
x2=_mm256_fmadd_ps(a,b0,x2);
x3=_mm256_fmadd_ps(a,b1,x3);
}
}}
{
__m256 t0=x0;
__m256 t1=x1;
__m256 t2=x2;
__m256 t3=x3;
{
const float *aa=ap+1*az,*bb=bp+1*bz;
#pragma GCC unroll 2
for(int k=0;k<h;k++){
__m256 b0=_mm256_load_ps(bb+16*k+0);
__m256 b1=_mm256_load_ps(bb+16*k+8);
{__m256 a=_mm256_broadcast_ss(aa+2*k+0);
t0=_mm256_fmadd_ps(a,b0,t0);
t1=_mm256_fmadd_ps(a,b1,t1);
}
{__m256 a=_mm256_broadcast_ss(aa+2*k+1);
t2=_mm256_fmadd_ps(a,b0,t2);
t3=_mm256_fmadd_ps(a,b1,t3);
}
}}
_mm256_storeu_ps(c0+(size_t)0*cs+0,t0);
_mm256_storeu_ps(c0+(size_t)0*cs+8,t1);
_mm256_storeu_ps(c0+(size_t)1*cs+0,t2);
_mm256_storeu_ps(c0+(size_t)1*cs+8,t3);
}
{
const float *aa=ap+5*az,*bb=bp+5*bz;
#pragma GCC unroll 2
for(int k=0;k<h;k++){
__m256 b0=_mm256_load_ps(bb+16*k+0);
__m256 b1=_mm256_load_ps(bb+16*k+8);
{__m256 a=_mm256_broadcast_ss(aa+2*k+0);
x0=_mm256_fmadd_ps(a,b0,x0);
x1=_mm256_fmadd_ps(a,b1,x1);
}
{__m256 a=_mm256_broadcast_ss(aa+2*k+1);
x2=_mm256_fmadd_ps(a,b0,x2);
x3=_mm256_fmadd_ps(a,b1,x3);
}
}}
__m256 y0=_mm256_setzero_ps();
__m256 y1=_mm256_setzero_ps();
__m256 y2=_mm256_setzero_ps();
__m256 y3=_mm256_setzero_ps();
{
const float *aa=ap+4*az,*bb=bp+4*bz;
#pragma GCC unroll 2
for(int k=0;k<h;k++){
__m256 b0=_mm256_load_ps(bb+16*k+0);
__m256 b1=_mm256_load_ps(bb+16*k+8);
{__m256 a=_mm256_broadcast_ss(aa+2*k+0);
y0=_mm256_fmadd_ps(a,b0,y0);
y1=_mm256_fmadd_ps(a,b1,y1);
}
{__m256 a=_mm256_broadcast_ss(aa+2*k+1);
y2=_mm256_fmadd_ps(a,b0,y2);
y3=_mm256_fmadd_ps(a,b1,y3);
}
}}
{
__m256 t0=x0;
__m256 t1=x1;
__m256 t2=x2;
__m256 t3=x3;
{
const float *aa=ap+6*az,*bb=bp+6*bz;
#pragma GCC unroll 2
for(int k=0;k<h;k++){
__m256 b0=_mm256_load_ps(bb+16*k+0);
__m256 b1=_mm256_load_ps(bb+16*k+8);
{__m256 a=_mm256_broadcast_ss(aa+2*k+0);
t0=_mm256_fmadd_ps(a,b0,t0);
t1=_mm256_fmadd_ps(a,b1,t1);
}
{__m256 a=_mm256_broadcast_ss(aa+2*k+1);
t2=_mm256_fmadd_ps(a,b0,t2);
t3=_mm256_fmadd_ps(a,b1,t3);
}
}}
_mm256_storeu_ps(c3+(size_t)0*cs+0,_mm256_add_ps(t0,y0));
_mm256_storeu_ps(c3+(size_t)0*cs+8,_mm256_add_ps(t1,y1));
_mm256_storeu_ps(c3+(size_t)1*cs+0,_mm256_add_ps(t2,y2));
_mm256_storeu_ps(c3+(size_t)1*cs+8,_mm256_add_ps(t3,y3));
{
const float *aa=ap+3*az,*bb=bp+3*bz;
#pragma GCC unroll 2
for(int k=0;k<h;k++){
__m256 b0=_mm256_load_ps(bb+16*k+0);
__m256 b1=_mm256_load_ps(bb+16*k+8);
{__m256 a=_mm256_broadcast_ss(aa+2*k+0);
t0=_mm256_fnmadd_ps(a,b0,t0);
t1=_mm256_fnmadd_ps(a,b1,t1);
}
{__m256 a=_mm256_broadcast_ss(aa+2*k+1);
t2=_mm256_fnmadd_ps(a,b0,t2);
t3=_mm256_fnmadd_ps(a,b1,t3);
}
}}
_mm256_storeu_ps(c2+(size_t)0*cs+0,t0);
_mm256_storeu_ps(c2+(size_t)0*cs+8,t1);
_mm256_storeu_ps(c2+(size_t)1*cs+0,t2);
_mm256_storeu_ps(c2+(size_t)1*cs+8,t3);
}
x0=_mm256_add_ps(x0,y0);
x1=_mm256_add_ps(x1,y1);
x2=_mm256_add_ps(x2,y2);
x3=_mm256_add_ps(x3,y3);
{
const float *aa=ap+2*az,*bb=bp+2*bz;
#pragma GCC unroll 2
for(int k=0;k<h;k++){
__m256 b0=_mm256_load_ps(bb+16*k+0);
__m256 b1=_mm256_load_ps(bb+16*k+8);
{__m256 a=_mm256_broadcast_ss(aa+2*k+0);
x0=_mm256_fmadd_ps(a,b0,x0);
x1=_mm256_fmadd_ps(a,b1,x1);
}
{__m256 a=_mm256_broadcast_ss(aa+2*k+1);
x2=_mm256_fmadd_ps(a,b0,x2);
x3=_mm256_fmadd_ps(a,b1,x3);
}
}}
_mm256_storeu_ps(c1+(size_t)0*cs+0,x0);
_mm256_storeu_ps(c1+(size_t)0*cs+8,x1);
_mm256_storeu_ps(c1+(size_t)1*cs+0,x2);
_mm256_storeu_ps(c1+(size_t)1*cs+8,x3);
}
static inline __attribute__((always_inline)) void sh4_8(const float *ap,const float *bp,int h,int cs,float *c0,float *c1,float *c2,float *c3){
size_t az=(size_t)h*h,bz=(size_t)h*8;
__m256 x0=_mm256_setzero_ps();
__m256 x1=_mm256_setzero_ps();
__m256 x2=_mm256_setzero_ps();
__m256 x3=_mm256_setzero_ps();
{
const float *aa=ap+0*az,*bb=bp+0*bz;
#pragma GCC unroll 2
for(int k=0;k<h;k++){
__m256 b0=_mm256_load_ps(bb+8*k+0);
{__m256 a=_mm256_broadcast_ss(aa+4*k+0);
x0=_mm256_fmadd_ps(a,b0,x0);
}
{__m256 a=_mm256_broadcast_ss(aa+4*k+1);
x1=_mm256_fmadd_ps(a,b0,x1);
}
{__m256 a=_mm256_broadcast_ss(aa+4*k+2);
x2=_mm256_fmadd_ps(a,b0,x2);
}
{__m256 a=_mm256_broadcast_ss(aa+4*k+3);
x3=_mm256_fmadd_ps(a,b0,x3);
}
}}
{
__m256 t0=x0;
__m256 t1=x1;
__m256 t2=x2;
__m256 t3=x3;
{
const float *aa=ap+1*az,*bb=bp+1*bz;
#pragma GCC unroll 2
for(int k=0;k<h;k++){
__m256 b0=_mm256_load_ps(bb+8*k+0);
{__m256 a=_mm256_broadcast_ss(aa+4*k+0);
t0=_mm256_fmadd_ps(a,b0,t0);
}
{__m256 a=_mm256_broadcast_ss(aa+4*k+1);
t1=_mm256_fmadd_ps(a,b0,t1);
}
{__m256 a=_mm256_broadcast_ss(aa+4*k+2);
t2=_mm256_fmadd_ps(a,b0,t2);
}
{__m256 a=_mm256_broadcast_ss(aa+4*k+3);
t3=_mm256_fmadd_ps(a,b0,t3);
}
}}
_mm256_storeu_ps(c0+(size_t)0*cs+0,t0);
_mm256_storeu_ps(c0+(size_t)1*cs+0,t1);
_mm256_storeu_ps(c0+(size_t)2*cs+0,t2);
_mm256_storeu_ps(c0+(size_t)3*cs+0,t3);
}
{
const float *aa=ap+5*az,*bb=bp+5*bz;
#pragma GCC unroll 2
for(int k=0;k<h;k++){
__m256 b0=_mm256_load_ps(bb+8*k+0);
{__m256 a=_mm256_broadcast_ss(aa+4*k+0);
x0=_mm256_fmadd_ps(a,b0,x0);
}
{__m256 a=_mm256_broadcast_ss(aa+4*k+1);
x1=_mm256_fmadd_ps(a,b0,x1);
}
{__m256 a=_mm256_broadcast_ss(aa+4*k+2);
x2=_mm256_fmadd_ps(a,b0,x2);
}
{__m256 a=_mm256_broadcast_ss(aa+4*k+3);
x3=_mm256_fmadd_ps(a,b0,x3);
}
}}
__m256 y0=_mm256_setzero_ps();
__m256 y1=_mm256_setzero_ps();
__m256 y2=_mm256_setzero_ps();
__m256 y3=_mm256_setzero_ps();
{
const float *aa=ap+4*az,*bb=bp+4*bz;
#pragma GCC unroll 2
for(int k=0;k<h;k++){
__m256 b0=_mm256_load_ps(bb+8*k+0);
{__m256 a=_mm256_broadcast_ss(aa+4*k+0);
y0=_mm256_fmadd_ps(a,b0,y0);
}
{__m256 a=_mm256_broadcast_ss(aa+4*k+1);
y1=_mm256_fmadd_ps(a,b0,y1);
}
{__m256 a=_mm256_broadcast_ss(aa+4*k+2);
y2=_mm256_fmadd_ps(a,b0,y2);
}
{__m256 a=_mm256_broadcast_ss(aa+4*k+3);
y3=_mm256_fmadd_ps(a,b0,y3);
}
}}
{
__m256 t0=x0;
__m256 t1=x1;
__m256 t2=x2;
__m256 t3=x3;
{
const float *aa=ap+6*az,*bb=bp+6*bz;
#pragma GCC unroll 2
for(int k=0;k<h;k++){
__m256 b0=_mm256_load_ps(bb+8*k+0);
{__m256 a=_mm256_broadcast_ss(aa+4*k+0);
t0=_mm256_fmadd_ps(a,b0,t0);
}
{__m256 a=_mm256_broadcast_ss(aa+4*k+1);
t1=_mm256_fmadd_ps(a,b0,t1);
}
{__m256 a=_mm256_broadcast_ss(aa+4*k+2);
t2=_mm256_fmadd_ps(a,b0,t2);
}
{__m256 a=_mm256_broadcast_ss(aa+4*k+3);
t3=_mm256_fmadd_ps(a,b0,t3);
}
}}
_mm256_storeu_ps(c3+(size_t)0*cs+0,_mm256_add_ps(t0,y0));
_mm256_storeu_ps(c3+(size_t)1*cs+0,_mm256_add_ps(t1,y1));
_mm256_storeu_ps(c3+(size_t)2*cs+0,_mm256_add_ps(t2,y2));
_mm256_storeu_ps(c3+(size_t)3*cs+0,_mm256_add_ps(t3,y3));
{
const float *aa=ap+3*az,*bb=bp+3*bz;
#pragma GCC unroll 2
for(int k=0;k<h;k++){
__m256 b0=_mm256_load_ps(bb+8*k+0);
{__m256 a=_mm256_broadcast_ss(aa+4*k+0);
t0=_mm256_fnmadd_ps(a,b0,t0);
}
{__m256 a=_mm256_broadcast_ss(aa+4*k+1);
t1=_mm256_fnmadd_ps(a,b0,t1);
}
{__m256 a=_mm256_broadcast_ss(aa+4*k+2);
t2=_mm256_fnmadd_ps(a,b0,t2);
}
{__m256 a=_mm256_broadcast_ss(aa+4*k+3);
t3=_mm256_fnmadd_ps(a,b0,t3);
}
}}
_mm256_storeu_ps(c2+(size_t)0*cs+0,t0);
_mm256_storeu_ps(c2+(size_t)1*cs+0,t1);
_mm256_storeu_ps(c2+(size_t)2*cs+0,t2);
_mm256_storeu_ps(c2+(size_t)3*cs+0,t3);
}
x0=_mm256_add_ps(x0,y0);
x1=_mm256_add_ps(x1,y1);
x2=_mm256_add_ps(x2,y2);
x3=_mm256_add_ps(x3,y3);
{
const float *aa=ap+2*az,*bb=bp+2*bz;
#pragma GCC unroll 2
for(int k=0;k<h;k++){
__m256 b0=_mm256_load_ps(bb+8*k+0);
{__m256 a=_mm256_broadcast_ss(aa+4*k+0);
x0=_mm256_fmadd_ps(a,b0,x0);
}
{__m256 a=_mm256_broadcast_ss(aa+4*k+1);
x1=_mm256_fmadd_ps(a,b0,x1);
}
{__m256 a=_mm256_broadcast_ss(aa+4*k+2);
x2=_mm256_fmadd_ps(a,b0,x2);
}
{__m256 a=_mm256_broadcast_ss(aa+4*k+3);
x3=_mm256_fmadd_ps(a,b0,x3);
}
}}
_mm256_storeu_ps(c1+(size_t)0*cs+0,x0);
_mm256_storeu_ps(c1+(size_t)1*cs+0,x1);
_mm256_storeu_ps(c1+(size_t)2*cs+0,x2);
_mm256_storeu_ps(c1+(size_t)3*cs+0,x3);
}
static void shared_node(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *c0,float *c1,float *c2,float *c3,int h,int as,int bs,int cs){
 const int r=SHARED_FMA==1?2:4,w=SHARED_FMA==1?16:8;
 size_t az=(size_t)h*h,bz=(size_t)h*w;
 _Alignas(64) float ap[7*FUSE_MAX*FUSE_MAX],bp[7*FUSE_MAX*16];
 for(int i=0;i<h;i+=r)for(int k=0;k<h;k++)for(int t=0;t<r;t++){
   size_t z=(size_t)(i+t)*as+k,d=(size_t)i*h+r*k+t;
   float a=a0[z],b=a1[z],c=a2[z],e=a3[z],s1=c+e,s2=s1-a;
   ap[d]=a;ap[az+d]=b;ap[2*az+d]=b-s2;ap[3*az+d]=e;ap[4*az+d]=s1;ap[5*az+d]=s2;ap[6*az+d]=a-c;
 }
 for(int j=0;j<h;j+=w){
   for(int k=0;k<h;k++)for(int t=0;t<w;t+=8){
     size_t z=(size_t)k*bs+j+t,d=(size_t)k*w+t;
     __m256 a=_mm256_loadu_ps(b0+z),b=_mm256_loadu_ps(b1+z),c=_mm256_loadu_ps(b2+z),e=_mm256_loadu_ps(b3+z);
     __m256 s1=_mm256_sub_ps(b,a),s2=_mm256_sub_ps(e,s1);
     _mm256_store_ps(bp+d,a);_mm256_store_ps(bp+bz+d,c);_mm256_store_ps(bp+2*bz+d,e);_mm256_store_ps(bp+3*bz+d,_mm256_sub_ps(s2,c));
     _mm256_store_ps(bp+4*bz+d,s1);_mm256_store_ps(bp+5*bz+d,s2);_mm256_store_ps(bp+6*bz+d,_mm256_sub_ps(e,b));
   }
   for(int i=0;i<h;i+=r){size_t d=(size_t)i*cs+j;const float *a=ap+(size_t)i*h;
     if(SHARED_FMA==1)sh2_16(a,bp,h,cs,c0+d,c1+d,c2+d,c3+d);
     else sh4_8(a,bp,h,cs,c0+d,c1+d,c2+d,c3+d);
   }
 }
}

static void fused_node(const float *a11,const float *a12,const float *a21,const float *a22,const float *b11,const float *b12,const float *b21,const float *b22,float *c11,float *c12,float *c21,float *c22,int h,int as,int bs,int cs,float *p){
 if(SHARED_FMA){shared_node(a11,a12,a21,a22,b11,b12,b21,b22,c11,c12,c21,c22,h,as,bs,cs);return;}
 _Alignas(64) float ap[FUSE_MAX*FUSE_MAX],bp[FUSE_MAX*16];
#define FP(P,C,CS) fp##P(a11,a12,a21,a22,b11,b12,b21,b22,C,h,as,bs,CS,ap,bp,0)
#define FPA(P,C,S) fp##P(a11,a12,a21,a22,b11,b12,b21,b22,C,h,as,bs,cs,ap,bp,S)
 FP(1,c11,cs);FP(5,c22,cs);FP(6,c12,cs);if(!FUSE_OUTPUT){FP(3,p,h);}FP(7,c21,cs);
 for(int i=0;i<h;i++)for(int j=0;j<h;j++){
  size_t d=(size_t)i*cs+j,e=(size_t)i*h+j;
  float u2=c11[d]+c12[d],u3=u2+c21[d],u4=u2+c22[d];
  c12[d]=FUSE_OUTPUT?u4:u4+p[e];c21[d]=u3;c22[d]=u3+c22[d];
 }
 if(FUSE_OUTPUT){FPA(3,c12,1);FPA(4,c21,-1);FPA(2,c11,1);}
 else {FP(4,p,h);put(c21,p,h,cs,-1);FP(2,p,h);put(c11,p,h,cs,1);}
#undef FPA
#undef FP
}

#ifndef HYBRID_CUTOFF
#define HYBRID_CUTOFF 0
#endif
#ifndef AB_FUSED
#define AB_FUSED 0
#endif
static void ab_sub(const float *a,const float *b,float *c,int n,int as,int bs,int cs,int d,float *w);
#ifndef BRANCH_WEIGHT
#define BRANCH_WEIGHT 0
#endif
#ifndef BRANCH_ORIENT
#define BRANCH_ORIENT 0
#endif
/* The path weight is the product of the local absolute coefficient
   norms. Only the last level can be pruned by this policy. */
#ifndef ASYM_FUSE
#define ASYM_FUSE 0
#endif
#if ASYM_FUSE
#include "asym_fuse_generated.h"
#endif
#ifndef STRASSEN_C
#define STRASSEN_C 0
#endif
static void rec(const float *a,const float *b,float *c,int n,int as,int bs,int cs,int depth,float *w,float *hy,unsigned weight,unsigned branch){
 if(HYBRID_CUTOFF && hy && n<=HYBRID_CUTOFF && depth>=2 && n>=2*LEAF && n%4==0){
  int dd=0,h0=n;
  while(dd<depth&&h0>=LEAF&&!(h0&1)){dd++;h0/=2;}
  if(dd>=2){ab_sub(a,b,c,n,as,bs,cs,dd,hy);return;}
 }
 if((BRANCH_WEIGHT && depth==1 && weight>BRANCH_WEIGHT)||depth==0||n<LEAF||(n&1)){base(a,b,c,n,n,n,as,bs,cs);return;}
 int h=n/2;size_t q=(size_t)h*h;
 float *x=w,*y=x+q,*z=y+q,*p=z+q,*next=p+q;
 unsigned o=ORBIT_PATTERN ? ((unsigned)ORBIT_PATTERN >> (3*((depth-1)%10)))&7u : ORBIT;
 if(BRANCH_ORIENT && branch){static const unsigned orbit_by_product[7]={0,5,1,4,4,5,1};o=orbit_by_product[branch-1];}
 int r=o&1,k=(o>>1)&1,t=(o>>2)&1;
 const float *a11=a+(size_t)r*h*as+k*h,*a12=a+(size_t)r*h*as+(1-k)*h;
 const float *a21=a+(size_t)(1-r)*h*as+k*h,*a22=a+(size_t)(1-r)*h*as+(1-k)*h;
 const float *b11=b+(size_t)k*h*bs+t*h,*b12=b+(size_t)k*h*bs+(1-t)*h;
 const float *b21=b+(size_t)(1-k)*h*bs+t*h,*b22=b+(size_t)(1-k)*h*bs+(1-t)*h;
 float *c11=c+(size_t)r*h*cs+t*h,*c12=c+(size_t)r*h*cs+(1-t)*h;
 float *c21=c+(size_t)(1-r)*h*cs+t*h,*c22=c+(size_t)(1-r)*h*cs+(1-t)*h;
 /* Output blocks temporarily hold completed products. Never read
    an output block before its first complete overwrite. */
 if(STRASSEN_C==1 || (STRASSEN_C==2 && depth==DEPTH) ||
    (STRASSEN_C==3 && (depth==1 || h<LEAF))){
  lin(x,a11,a22,h,as,as,1);lin(y,b11,b22,h,bs,bs,1);
  rec(x,y,c11,h,h,h,cs,depth-1,next,hy,weight,1u);
  lin(x,a21,a22,h,as,as,1);
  rec(x,b11,c21,h,h,bs,cs,depth-1,next,hy,weight,2u);
  lin(y,b12,b22,h,bs,bs,-1);
  rec(a11,y,c12,h,as,h,cs,depth-1,next,hy,weight,3u);
  lin(x,a21,a11,h,as,as,-1);lin(y,b11,b12,h,bs,bs,1);
  rec(x,y,c22,h,h,h,cs,depth-1,next,hy,weight,6u);
  for(int i=0;i<h;i++)for(int j=0;j<h;j++){
    size_t d=(size_t)i*cs+j;
    c22[d]=(c22[d]+c11[d]-c21[d])+c12[d];
  }
  lin(y,b21,b11,h,bs,bs,-1);
  rec(a22,y,p,h,as,h,h,depth-1,next,hy,weight,4u);
  for(int i=0;i<h;i++)for(int j=0;j<h;j++){
    size_t d=(size_t)i*cs+j;float v=p[(size_t)i*h+j];
    c11[d]+=v;c21[d]+=v;
  }
  lin(x,a11,a12,h,as,as,1);
  rec(x,b22,p,h,h,bs,h,depth-1,next,hy,weight,5u);
  for(int i=0;i<h;i++)for(int j=0;j<h;j++){
    size_t d=(size_t)i*cs+j;float v=p[(size_t)i*h+j];
    c11[d]-=v;c12[d]+=v;
  }
  lin(x,a12,a22,h,as,as,-1);lin(y,b21,b22,h,bs,bs,1);
  rec(x,y,p,h,h,h,h,depth-1,next,hy,weight,7u);put(c11,p,h,cs,1);
  return;
 }
#if ASYM_FUSE
 if(h<=128&&h>=32&&h%16==0&&(depth==1||h<LEAF)){
  asym_node(a11,a12,a21,a22,b11,b12,b21,b22,c11,c12,c21,c22,h,as,bs,cs,p);return;
 }
#endif
 if(FUSE_LEAF && h<=FUSE_MAX && h>=32 && h%16==0 && (depth==1 || h<LEAF)){
  fused_node(a11,a12,a21,a22,b11,b12,b21,b22,c11,c12,c21,c22,h,as,bs,cs,p);return;
 }
 rec(a11,b11,c11,h,as,bs,cs,depth-1,next,hy,weight*1u,1u);
 lin(x,a21,a22,h,as,as,1);lin(y,b12,b11,h,bs,bs,-1);
 rec(x,y,c22,h,h,h,cs,depth-1,next,hy,weight*4u,5u);
 lin(x,x,a11,h,h,as,-1);lin(y,b22,y,h,bs,h,-1);
 rec(x,y,c12,h,h,h,cs,depth-1,next,hy,weight*9u,6u);
 lin(x,a12,x,h,as,h,-1);rec(x,b22,p,h,h,bs,h,depth-1,next,hy,weight*4u,3u);
 lin(x,a11,a21,h,as,as,-1);lin(z,b22,b12,h,bs,bs,-1);
 rec(x,z,c21,h,h,h,cs,depth-1,next,hy,weight*4u,7u);
 for(int i=0;i<h;i++)for(int j=0;j<h;j++){
  size_t d=(size_t)i*cs+j, e=(size_t)i*h+j;
  float u2=c11[d]+c12[d],u3=u2+c21[d],u4=u2+c22[d];
  c12[d]=u4+p[e];c21[d]=u3;c22[d]=u3+c22[d];
 }
 lin(y,y,b21,h,h,bs,-1);rec(a22,y,p,h,as,h,h,depth-1,next,hy,weight*4u,4u);put(c21,p,h,cs,-1);
 rec(a12,b21,p,h,as,bs,h,depth-1,next,hy,weight*1u,2u);put(c11,p,h,cs,1);
}

#ifndef ALT_BASIS
#define ALT_BASIS 0
#endif
/* Recursive block layout. At each of d levels transform coordinates
   A=(a,b,a-c,d), B=(e,f-e,g,h). Output is (C11,C12,C22-C21,C22).
   Transforms on distinct tensor factors commute. */
static void ab_encode(float *out,const float *in,int n,int stride,int d,int side){
 if(!d){for(int i=0;i<n;i++)memcpy(out+(size_t)i*n,in+(size_t)i*stride,n*sizeof(float));return;}
 int h=n/2;size_t q=(size_t)h*h;
 for(int i=0;i<2;i++)for(int j=0;j<2;j++)ab_encode(out+(2*i+j)*q,in+(size_t)i*h*stride+j*h,h,stride,d-1,side);
 if(side==0){for(size_t i=0;i<q;i++)out[2*q+i]=out[i]-out[2*q+i];}
 else {for(size_t i=0;i<q;i++)out[q+i]-=out[i];}
}
/* Fuse the innermost change of basis with the quadrant copy. Each row
   is contiguous; no intermediate write/read of the transformed quadrant. */
static void ab_encode_fused(float *out,const float *in,int n,int stride,int d,int side){
 if(d!=1){int h=n/2;size_t q=(size_t)h*h;
  for(int i=0;i<2;i++)for(int j=0;j<2;j++)ab_encode_fused(out+(2*i+j)*q,in+(size_t)i*h*stride+j*h,h,stride,d-1,side);
  if(side==0){for(size_t i=0;i<q;i++)out[2*q+i]=out[i]-out[2*q+i];}
  else {for(size_t i=0;i<q;i++)out[q+i]-=out[i];}
  return;
 }
 int h=n/2;size_t q=(size_t)h*h;
 for(int i=0;i<h;i++){
  const float *u=in+(size_t)i*stride,*v=u+(size_t)h*stride;
  float *a=out+(size_t)i*h,*b=a+q,*c=b+q,*d0=c+q;
  if(!side){
   memcpy(a,u,h*sizeof(float));memcpy(b,u+h,h*sizeof(float));memcpy(d0,v+h,h*sizeof(float));
   for(int j=0;j<h;j++)c[j]=u[j]-v[j];
  }else{
   memcpy(a,u,h*sizeof(float));memcpy(c,v,h*sizeof(float));memcpy(d0,v+h,h*sizeof(float));
   for(int j=0;j<h;j++)b[j]=u[j+h]-u[j];
  }
 }
}
static void ab_decode(float *in,float *out,int n,int stride,int d){
 if(!d){for(int i=0;i<n;i++)memcpy(out+(size_t)i*stride,in+(size_t)i*n,n*sizeof(float));return;}
 int h=n/2;size_t q=(size_t)h*h;
 for(size_t i=0;i<q;i++)in[2*q+i]=in[3*q+i]-in[2*q+i];
 for(int i=0;i<2;i++)for(int j=0;j<2;j++)ab_decode(in+(2*i+j)*q,out+(size_t)i*h*stride+j*h,h,stride,d-1);
}
static void ab_decode_fused(float *in,float *out,int n,int stride,int d){
 if(d!=1){int h=n/2;size_t q=(size_t)h*h;
  for(size_t i=0;i<q;i++)in[2*q+i]=in[3*q+i]-in[2*q+i];
  for(int i=0;i<2;i++)for(int j=0;j<2;j++)ab_decode_fused(in+(2*i+j)*q,out+(size_t)i*h*stride+j*h,h,stride,d-1);
  return;
 }
 int h=n/2;size_t q=(size_t)h*h;
 for(int i=0;i<h;i++){
  float *u=out+(size_t)i*stride,*v=u+(size_t)h*stride;
  const float *a=in+(size_t)i*h,*b=a+q,*c=b+q,*d0=c+q;
  memcpy(u,a,h*sizeof(float));memcpy(u+h,b,h*sizeof(float));memcpy(v+h,d0,h*sizeof(float));
  for(int j=0;j<h;j++)v[j]=d0[j]-c[j];
 }
}
static void ab_lin(float *d,const float *a,const float *b,size_t q,int sign){
 if(sign==1){for(size_t i=0;i<q;i++)d[i]=a[i]+b[i];}
 else {for(size_t i=0;i<q;i++)d[i]=a[i]-b[i];}
}
static void ab_rec(const float *a,const float *b,float *c,int n,int d,float *w){
 if(!d){base(a,b,c,n,n,n,n,n,n);return;}
 int h=n/2;size_t q=(size_t)h*h;
 const float *a0=a,*a1=a+q,*a2=a+2*q,*a3=a+3*q;
 const float *b0=b,*b1=b+q,*b2=b+2*q,*b3=b+3*q;
 float *c0=c,*c1=c+q,*c2=c+2*q,*c3=c+3*q;
 float *x=w,*y=x+q,*z=y+q,*p=z+q,*next=p+q;
 /* p1=a*e; p6=(d-s3)*(h-t1); p5=(d-s3+a)*t1;
    p7=s3*(h-t1-e). */
 ab_rec(a0,b0,c0,h,d-1,next);
 ab_lin(x,a3,a2,q,-1);ab_lin(y,b3,b1,q,-1);
 ab_rec(x,y,c1,h,d-1,next);
 ab_lin(z,x,a0,q,1);ab_rec(z,b1,c3,h,d-1,next);
 ab_lin(z,y,b0,q,-1);ab_rec(a2,z,c2,h,d-1,next);
 for(size_t i=0;i<q;i++){
  float p5=c3[i],u4=(c0[i]+c1[i])+p5;
  c1[i]=u4;c3[i]=u4+c2[i];c2[i]=p5;
 }
 /* p3=(b-s2)*h; p4=d*(t2-g); p2=b*g. */
 ab_lin(x,a1,x,q,-1);ab_rec(x,b3,p,h,d-1,next);
 for(size_t i=0;i<q;i++)c1[i]+=p[i];
 ab_lin(y,y,b2,q,-1);ab_rec(a3,y,p,h,d-1,next);
 for(size_t i=0;i<q;i++)c2[i]+=p[i];
 ab_rec(a1,b2,p,h,d-1,next);
 for(size_t i=0;i<q;i++)c0[i]+=p[i];
}

#ifndef AB_CUBE
#define AB_CUBE 0
#endif
/* Full-depth change of basis on disjoint Boolean cubes. Each leaf vector
   is loaded/stored once. Work on at most 2^4 live vectors per cube;
   for higher depth fall back to the previous implementation. */
static inline int cube_morton(int i,int j,int d){
 int z=0;for(int b=d-1;b>=0;b--)z=4*z+2*((i>>b)&1)+((j>>b)&1);return z;
}
static void cube_transform(float *dst,const float *src,int n,int stride,int d,int side){
 int m=1<<d,h=n/m;size_t q=(size_t)h*h;
 for(int fixed=0;fixed<m;fixed++){
   int mask=side==2?fixed:(m-1)^fixed;
   for(int root=0;root<m;root++)if(!(root&mask)){
     int ids[16],p[16],rr[16],cc[16],bits[4],nb=0;
     for(int b=0;b<d;b++)if(mask&(1<<b))bits[nb++]=b;
     int count=1<<nb;
     for(int v=0;v<count;v++){
       int idx=root;
       for(int b=0;b<nb;b++)if(v&(1<<b))idx|=1<<bits[b];
       rr[v]=side==0?idx:fixed;cc[v]=side==0?fixed:idx;
       ids[v]=cube_morton(rr[v],cc[v],d);
       p[v]=rr[v]*h*stride+cc[v]*h;
     }
     for(int i=0;i<h;i++){
       int j=0;
       for(;j+8<=h;j+=8){
         __m256 x[16];
         for(int v=0;v<count;v++)x[v]=_mm256_loadu_ps(src+(side==2?(size_t)ids[v]*q+(size_t)i*h+j:(size_t)p[v]+(size_t)i*stride+j));
         if(side==2){
           for(int b=nb-1;b>=0;b--)for(int v=0;v<count;v++)if(!(v&(1<<b)))x[v]=_mm256_sub_ps(x[v|(1<<b)],x[v]);
         }else{
           for(int b=0;b<nb;b++)for(int v=0;v<count;v++)if(v&(1<<b))x[v]=side==0?_mm256_sub_ps(x[v^(1<<b)],x[v]):_mm256_sub_ps(x[v],x[v^(1<<b)]);
         }
         for(int v=0;v<count;v++)_mm256_storeu_ps(dst+(side==2?(size_t)p[v]+(size_t)i*stride+j:(size_t)ids[v]*q+(size_t)i*h+j),x[v]);
       }
       for(;j<h;j++){
         float x[16];
         for(int v=0;v<count;v++)x[v]=src[side==2?(size_t)ids[v]*q+(size_t)i*h+j:(size_t)p[v]+(size_t)i*stride+j];
         if(side==2){
           for(int b=nb-1;b>=0;b--)for(int v=0;v<count;v++)if(!(v&(1<<b)))x[v]=x[v|(1<<b)]-x[v];
         }else{
           for(int b=0;b<nb;b++)for(int v=0;v<count;v++)if(v&(1<<b))x[v]=side==0?x[v^(1<<b)]-x[v]:x[v]-x[v^(1<<b)];
         }
         for(int v=0;v<count;v++)dst[side==2?(size_t)p[v]+(size_t)i*stride+j:(size_t)ids[v]*q+(size_t)i*h+j]=x[v];
       }
     }
   }
 }
}

static void ab_sub(const float *a,const float *b,float *c,int n,int as,int bs,int cs,int d,float *w){
 size_t q=(size_t)n*n;float *aa=w,*bb=w+q,*cc=w+2*q,*ww=w+3*q;
 if(AB_CUBE && d<=4){cube_transform(aa,a,n,as,d,0);cube_transform(bb,b,n,bs,d,1);}
 else if(AB_FUSED){ab_encode_fused(aa,a,n,as,d,0);ab_encode_fused(bb,b,n,bs,d,1);}
 else {ab_encode(aa,a,n,as,d,0);ab_encode(bb,b,n,bs,d,1);}
 ab_rec(aa,bb,cc,n,d,ww);
 if(AB_CUBE==1 && d<=4)cube_transform(c,cc,n,cs,d,2);
 else if(AB_FUSED)ab_decode_fused(cc,c,n,cs,d);else ab_decode(cc,c,n,cs,d);
}
static int ab_gemm(const float *a,const float *b,float *c,int n){
 int d=0,h=n;
 while(d<DEPTH&&h>=LEAF&&!(h&1)){d++;h/=2;}
 if(!d)return 0;
 size_t q=(size_t)n*n;
 if(q>SIZE_MAX/(5*sizeof(float)))return 0;
 float *w=malloc((q*4+q/3+32)*sizeof(float));if(!w)return 0;
 ab_sub(a,b,c,n,n,n,n,d,w);free(w);return 1;
}


#ifndef MORTON_LAYOUT
#define MORTON_LAYOUT 0
#endif
/* Tensor-product layout indexed by pairs of bits. Each quadrant at each
 * recursive level is contiguous. Leaves retain row-major layout. */
static void mo_pack(float *out,const float *in,int n,int stride,int d){
 if(!d){for(int i=0;i<n;i++)memcpy(out+(size_t)i*n,in+(size_t)i*stride,n*sizeof(float));return;}
 int h=n/2;size_t q=(size_t)h*h;
 for(int i=0;i<2;i++)for(int j=0;j<2;j++)mo_pack(out+(2*i+j)*q,in+(size_t)i*h*stride+j*h,h,stride,d-1);
}
static void mo_unpack(const float *in,float *out,int n,int stride,int d){
 if(!d){for(int i=0;i<n;i++)memcpy(out+(size_t)i*stride,in+(size_t)i*n,n*sizeof(float));return;}
 int h=n/2;size_t q=(size_t)h*h;
 for(int i=0;i<2;i++)for(int j=0;j<2;j++)mo_unpack(in+(2*i+j)*q,out+(size_t)i*h*stride+j*h,h,stride,d-1);
}
static void mo_rec(const float *a,const float *b,float *c,int n,int d,float *w){
 if(!d){base(a,b,c,n,n,n,n,n,n);return;}
 int h=n/2;size_t q=(size_t)h*h;
 unsigned o=ORBIT_PATTERN?((unsigned)ORBIT_PATTERN>>(3*((d-1)%10)))&7u:ORBIT;
 int r=o&1,k=(o>>1)&1,t=(o>>2)&1;
 const float *a0=a+(2*r+k)*q,*a1=a+(2*r+1-k)*q,*a2=a+(2*(1-r)+k)*q,*a3=a+(2*(1-r)+1-k)*q;
 const float *b0=b+(2*k+t)*q,*b1=b+(2*k+1-t)*q,*b2=b+(2*(1-k)+t)*q,*b3=b+(2*(1-k)+1-t)*q;
 float *c0=c+(2*r+t)*q,*c1=c+(2*r+1-t)*q,*c2=c+(2*(1-r)+t)*q,*c3=c+(2*(1-r)+1-t)*q;
 float *x=w,*y=x+q,*z=y+q,*p=z+q,*next=p+q;
 mo_rec(a0,b0,c0,h,d-1,next);
 ab_lin(x,a2,a3,q,1);ab_lin(y,b1,b0,q,-1);
 mo_rec(x,y,c3,h,d-1,next);
 ab_lin(x,x,a0,q,-1);ab_lin(y,b3,y,q,-1);
 mo_rec(x,y,c1,h,d-1,next);
 ab_lin(x,a1,x,q,-1);mo_rec(x,b3,p,h,d-1,next);
 ab_lin(x,a0,a2,q,-1);ab_lin(z,b3,b1,q,-1);
 mo_rec(x,z,c2,h,d-1,next);
 for(size_t i=0;i<q;i++){
  float u2=c0[i]+c1[i],u3=u2+c2[i],u4=u2+c3[i];
  c1[i]=u4+p[i];c2[i]=u3;c3[i]=u3+c3[i];
 }
 ab_lin(y,y,b2,q,-1);mo_rec(a3,y,p,h,d-1,next);
 for(size_t i=0;i<q;i++)c2[i]-=p[i];
 mo_rec(a1,b2,p,h,d-1,next);
 for(size_t i=0;i<q;i++)c0[i]+=p[i];
}
static int mo_gemm(const float *a,const float *b,float *c,int n){
 int d=0,h=n;while(d<DEPTH&&h>=LEAF&&!(h&1)){d++;h/=2;}
 if(!d)return 0;
 size_t q=(size_t)n*n;if(q>SIZE_MAX/(5*sizeof(float)))return 0;
 float *w=malloc((4*q+q/3+32)*sizeof(float));if(!w)return 0;
 float *aa=w,*bb=w+q,*cc=w+2*q,*ww=w+3*q;
 mo_pack(aa,a,n,n,d);mo_pack(bb,b,n,n,d);
 mo_rec(aa,bb,cc,n,d,ww);mo_unpack(cc,c,n,n,d);free(w);return 1;
}

#ifndef SMALL_SCHEDULE
#define SMALL_SCHEDULE 0
#endif
#ifndef SMALL_XOR
#define SMALL_XOR 0
#endif
/* Partition the contraction bit cube into residue classes modulo 2^c.
   Each class has its own FMA dependency chain, then a balanced reduction.
   Simultaneous XOR permutation of A columns and B rows preserves AB. */
static inline __attribute__((always_inline)) void sm1(const float *a,const float *b,float *c,int n){
__m256 c0_0_0=_mm256_setzero_ps();
__m256 c1_0_0=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int z=0;z<n;z+=1){
{int k=(z+0)^SMALL_XOR;
__m256 b0=_mm256_loadu_ps(b+(size_t)k*n+0);
__m256 a0=_mm256_broadcast_ss(a+(size_t)0*n+k);
c0_0_0=_mm256_fmadd_ps(a0,b0,c0_0_0);
__m256 a1=_mm256_broadcast_ss(a+(size_t)1*n+k);
c1_0_0=_mm256_fmadd_ps(a1,b0,c1_0_0);
}
}
_mm256_storeu_ps(c+(size_t)0*n+0,c0_0_0);
_mm256_storeu_ps(c+(size_t)1*n+0,c1_0_0);
}
static inline __attribute__((always_inline)) void sm2(const float *a,const float *b,float *c,int n){
__m256 c0_0_0=_mm256_setzero_ps();
__m256 c0_0_1=_mm256_setzero_ps();
__m256 c1_0_0=_mm256_setzero_ps();
__m256 c1_0_1=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int z=0;z<n;z+=2){
{int k=(z+0)^SMALL_XOR;
__m256 b0=_mm256_loadu_ps(b+(size_t)k*n+0);
__m256 a0=_mm256_broadcast_ss(a+(size_t)0*n+k);
c0_0_0=_mm256_fmadd_ps(a0,b0,c0_0_0);
__m256 a1=_mm256_broadcast_ss(a+(size_t)1*n+k);
c1_0_0=_mm256_fmadd_ps(a1,b0,c1_0_0);
}
{int k=(z+1)^SMALL_XOR;
__m256 b0=_mm256_loadu_ps(b+(size_t)k*n+0);
__m256 a0=_mm256_broadcast_ss(a+(size_t)0*n+k);
c0_0_1=_mm256_fmadd_ps(a0,b0,c0_0_1);
__m256 a1=_mm256_broadcast_ss(a+(size_t)1*n+k);
c1_0_1=_mm256_fmadd_ps(a1,b0,c1_0_1);
}
}
_mm256_storeu_ps(c+(size_t)0*n+0,_mm256_add_ps(c0_0_0,c0_0_1));
_mm256_storeu_ps(c+(size_t)1*n+0,_mm256_add_ps(c1_0_0,c1_0_1));
}
static inline __attribute__((always_inline)) void sm3(const float *a,const float *b,float *c,int n){
__m256 c0_0_0=_mm256_setzero_ps();
__m256 c0_0_1=_mm256_setzero_ps();
__m256 c0_0_2=_mm256_setzero_ps();
__m256 c0_0_3=_mm256_setzero_ps();
__m256 c1_0_0=_mm256_setzero_ps();
__m256 c1_0_1=_mm256_setzero_ps();
__m256 c1_0_2=_mm256_setzero_ps();
__m256 c1_0_3=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int z=0;z<n;z+=4){
{int k=(z+0)^SMALL_XOR;
__m256 b0=_mm256_loadu_ps(b+(size_t)k*n+0);
__m256 a0=_mm256_broadcast_ss(a+(size_t)0*n+k);
c0_0_0=_mm256_fmadd_ps(a0,b0,c0_0_0);
__m256 a1=_mm256_broadcast_ss(a+(size_t)1*n+k);
c1_0_0=_mm256_fmadd_ps(a1,b0,c1_0_0);
}
{int k=(z+1)^SMALL_XOR;
__m256 b0=_mm256_loadu_ps(b+(size_t)k*n+0);
__m256 a0=_mm256_broadcast_ss(a+(size_t)0*n+k);
c0_0_1=_mm256_fmadd_ps(a0,b0,c0_0_1);
__m256 a1=_mm256_broadcast_ss(a+(size_t)1*n+k);
c1_0_1=_mm256_fmadd_ps(a1,b0,c1_0_1);
}
{int k=(z+2)^SMALL_XOR;
__m256 b0=_mm256_loadu_ps(b+(size_t)k*n+0);
__m256 a0=_mm256_broadcast_ss(a+(size_t)0*n+k);
c0_0_2=_mm256_fmadd_ps(a0,b0,c0_0_2);
__m256 a1=_mm256_broadcast_ss(a+(size_t)1*n+k);
c1_0_2=_mm256_fmadd_ps(a1,b0,c1_0_2);
}
{int k=(z+3)^SMALL_XOR;
__m256 b0=_mm256_loadu_ps(b+(size_t)k*n+0);
__m256 a0=_mm256_broadcast_ss(a+(size_t)0*n+k);
c0_0_3=_mm256_fmadd_ps(a0,b0,c0_0_3);
__m256 a1=_mm256_broadcast_ss(a+(size_t)1*n+k);
c1_0_3=_mm256_fmadd_ps(a1,b0,c1_0_3);
}
}
_mm256_storeu_ps(c+(size_t)0*n+0,_mm256_add_ps(_mm256_add_ps(c0_0_0,c0_0_1),_mm256_add_ps(c0_0_2,c0_0_3)));
_mm256_storeu_ps(c+(size_t)1*n+0,_mm256_add_ps(_mm256_add_ps(c1_0_0,c1_0_1),_mm256_add_ps(c1_0_2,c1_0_3)));
}
static inline __attribute__((always_inline)) void sm4(const float *a,const float *b,float *c,int n){
__m256 c0_0_0=_mm256_setzero_ps();
__m256 c1_0_0=_mm256_setzero_ps();
__m256 c2_0_0=_mm256_setzero_ps();
__m256 c3_0_0=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int z=0;z<n;z+=1){
{int k=(z+0)^SMALL_XOR;
__m256 b0=_mm256_loadu_ps(b+(size_t)k*n+0);
__m256 a0=_mm256_broadcast_ss(a+(size_t)0*n+k);
c0_0_0=_mm256_fmadd_ps(a0,b0,c0_0_0);
__m256 a1=_mm256_broadcast_ss(a+(size_t)1*n+k);
c1_0_0=_mm256_fmadd_ps(a1,b0,c1_0_0);
__m256 a2=_mm256_broadcast_ss(a+(size_t)2*n+k);
c2_0_0=_mm256_fmadd_ps(a2,b0,c2_0_0);
__m256 a3=_mm256_broadcast_ss(a+(size_t)3*n+k);
c3_0_0=_mm256_fmadd_ps(a3,b0,c3_0_0);
}
}
_mm256_storeu_ps(c+(size_t)0*n+0,c0_0_0);
_mm256_storeu_ps(c+(size_t)1*n+0,c1_0_0);
_mm256_storeu_ps(c+(size_t)2*n+0,c2_0_0);
_mm256_storeu_ps(c+(size_t)3*n+0,c3_0_0);
}
static inline __attribute__((always_inline)) void sm5(const float *a,const float *b,float *c,int n){
__m256 c0_0_0=_mm256_setzero_ps();
__m256 c0_0_1=_mm256_setzero_ps();
__m256 c1_0_0=_mm256_setzero_ps();
__m256 c1_0_1=_mm256_setzero_ps();
__m256 c2_0_0=_mm256_setzero_ps();
__m256 c2_0_1=_mm256_setzero_ps();
__m256 c3_0_0=_mm256_setzero_ps();
__m256 c3_0_1=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int z=0;z<n;z+=2){
{int k=(z+0)^SMALL_XOR;
__m256 b0=_mm256_loadu_ps(b+(size_t)k*n+0);
__m256 a0=_mm256_broadcast_ss(a+(size_t)0*n+k);
c0_0_0=_mm256_fmadd_ps(a0,b0,c0_0_0);
__m256 a1=_mm256_broadcast_ss(a+(size_t)1*n+k);
c1_0_0=_mm256_fmadd_ps(a1,b0,c1_0_0);
__m256 a2=_mm256_broadcast_ss(a+(size_t)2*n+k);
c2_0_0=_mm256_fmadd_ps(a2,b0,c2_0_0);
__m256 a3=_mm256_broadcast_ss(a+(size_t)3*n+k);
c3_0_0=_mm256_fmadd_ps(a3,b0,c3_0_0);
}
{int k=(z+1)^SMALL_XOR;
__m256 b0=_mm256_loadu_ps(b+(size_t)k*n+0);
__m256 a0=_mm256_broadcast_ss(a+(size_t)0*n+k);
c0_0_1=_mm256_fmadd_ps(a0,b0,c0_0_1);
__m256 a1=_mm256_broadcast_ss(a+(size_t)1*n+k);
c1_0_1=_mm256_fmadd_ps(a1,b0,c1_0_1);
__m256 a2=_mm256_broadcast_ss(a+(size_t)2*n+k);
c2_0_1=_mm256_fmadd_ps(a2,b0,c2_0_1);
__m256 a3=_mm256_broadcast_ss(a+(size_t)3*n+k);
c3_0_1=_mm256_fmadd_ps(a3,b0,c3_0_1);
}
}
_mm256_storeu_ps(c+(size_t)0*n+0,_mm256_add_ps(c0_0_0,c0_0_1));
_mm256_storeu_ps(c+(size_t)1*n+0,_mm256_add_ps(c1_0_0,c1_0_1));
_mm256_storeu_ps(c+(size_t)2*n+0,_mm256_add_ps(c2_0_0,c2_0_1));
_mm256_storeu_ps(c+(size_t)3*n+0,_mm256_add_ps(c3_0_0,c3_0_1));
}
static inline __attribute__((always_inline)) void sm6(const float *a,const float *b,float *c,int n){
__m256 c0_0_0=_mm256_setzero_ps();
__m256 c1_0_0=_mm256_setzero_ps();
__m256 c2_0_0=_mm256_setzero_ps();
__m256 c3_0_0=_mm256_setzero_ps();
__m256 c4_0_0=_mm256_setzero_ps();
__m256 c5_0_0=_mm256_setzero_ps();
__m256 c6_0_0=_mm256_setzero_ps();
__m256 c7_0_0=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int z=0;z<n;z+=1){
{int k=(z+0)^SMALL_XOR;
__m256 b0=_mm256_loadu_ps(b+(size_t)k*n+0);
__m256 a0=_mm256_broadcast_ss(a+(size_t)0*n+k);
c0_0_0=_mm256_fmadd_ps(a0,b0,c0_0_0);
__m256 a1=_mm256_broadcast_ss(a+(size_t)1*n+k);
c1_0_0=_mm256_fmadd_ps(a1,b0,c1_0_0);
__m256 a2=_mm256_broadcast_ss(a+(size_t)2*n+k);
c2_0_0=_mm256_fmadd_ps(a2,b0,c2_0_0);
__m256 a3=_mm256_broadcast_ss(a+(size_t)3*n+k);
c3_0_0=_mm256_fmadd_ps(a3,b0,c3_0_0);
__m256 a4=_mm256_broadcast_ss(a+(size_t)4*n+k);
c4_0_0=_mm256_fmadd_ps(a4,b0,c4_0_0);
__m256 a5=_mm256_broadcast_ss(a+(size_t)5*n+k);
c5_0_0=_mm256_fmadd_ps(a5,b0,c5_0_0);
__m256 a6=_mm256_broadcast_ss(a+(size_t)6*n+k);
c6_0_0=_mm256_fmadd_ps(a6,b0,c6_0_0);
__m256 a7=_mm256_broadcast_ss(a+(size_t)7*n+k);
c7_0_0=_mm256_fmadd_ps(a7,b0,c7_0_0);
}
}
_mm256_storeu_ps(c+(size_t)0*n+0,c0_0_0);
_mm256_storeu_ps(c+(size_t)1*n+0,c1_0_0);
_mm256_storeu_ps(c+(size_t)2*n+0,c2_0_0);
_mm256_storeu_ps(c+(size_t)3*n+0,c3_0_0);
_mm256_storeu_ps(c+(size_t)4*n+0,c4_0_0);
_mm256_storeu_ps(c+(size_t)5*n+0,c5_0_0);
_mm256_storeu_ps(c+(size_t)6*n+0,c6_0_0);
_mm256_storeu_ps(c+(size_t)7*n+0,c7_0_0);
}
static inline __attribute__((always_inline)) void sm7(const float *a,const float *b,float *c,int n){
__m256 c0_0_0=_mm256_setzero_ps();
__m256 c0_1_0=_mm256_setzero_ps();
__m256 c1_0_0=_mm256_setzero_ps();
__m256 c1_1_0=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int z=0;z<n;z+=1){
{int k=(z+0)^SMALL_XOR;
__m256 b0=_mm256_loadu_ps(b+(size_t)k*n+0);
__m256 b1=_mm256_loadu_ps(b+(size_t)k*n+8);
__m256 a0=_mm256_broadcast_ss(a+(size_t)0*n+k);
c0_0_0=_mm256_fmadd_ps(a0,b0,c0_0_0);
c0_1_0=_mm256_fmadd_ps(a0,b1,c0_1_0);
__m256 a1=_mm256_broadcast_ss(a+(size_t)1*n+k);
c1_0_0=_mm256_fmadd_ps(a1,b0,c1_0_0);
c1_1_0=_mm256_fmadd_ps(a1,b1,c1_1_0);
}
}
_mm256_storeu_ps(c+(size_t)0*n+0,c0_0_0);
_mm256_storeu_ps(c+(size_t)0*n+8,c0_1_0);
_mm256_storeu_ps(c+(size_t)1*n+0,c1_0_0);
_mm256_storeu_ps(c+(size_t)1*n+8,c1_1_0);
}
static inline __attribute__((always_inline)) void sm8(const float *a,const float *b,float *c,int n){
__m256 c0_0_0=_mm256_setzero_ps();
__m256 c0_0_1=_mm256_setzero_ps();
__m256 c0_1_0=_mm256_setzero_ps();
__m256 c0_1_1=_mm256_setzero_ps();
__m256 c1_0_0=_mm256_setzero_ps();
__m256 c1_0_1=_mm256_setzero_ps();
__m256 c1_1_0=_mm256_setzero_ps();
__m256 c1_1_1=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int z=0;z<n;z+=2){
{int k=(z+0)^SMALL_XOR;
__m256 b0=_mm256_loadu_ps(b+(size_t)k*n+0);
__m256 b1=_mm256_loadu_ps(b+(size_t)k*n+8);
__m256 a0=_mm256_broadcast_ss(a+(size_t)0*n+k);
c0_0_0=_mm256_fmadd_ps(a0,b0,c0_0_0);
c0_1_0=_mm256_fmadd_ps(a0,b1,c0_1_0);
__m256 a1=_mm256_broadcast_ss(a+(size_t)1*n+k);
c1_0_0=_mm256_fmadd_ps(a1,b0,c1_0_0);
c1_1_0=_mm256_fmadd_ps(a1,b1,c1_1_0);
}
{int k=(z+1)^SMALL_XOR;
__m256 b0=_mm256_loadu_ps(b+(size_t)k*n+0);
__m256 b1=_mm256_loadu_ps(b+(size_t)k*n+8);
__m256 a0=_mm256_broadcast_ss(a+(size_t)0*n+k);
c0_0_1=_mm256_fmadd_ps(a0,b0,c0_0_1);
c0_1_1=_mm256_fmadd_ps(a0,b1,c0_1_1);
__m256 a1=_mm256_broadcast_ss(a+(size_t)1*n+k);
c1_0_1=_mm256_fmadd_ps(a1,b0,c1_0_1);
c1_1_1=_mm256_fmadd_ps(a1,b1,c1_1_1);
}
}
_mm256_storeu_ps(c+(size_t)0*n+0,_mm256_add_ps(c0_0_0,c0_0_1));
_mm256_storeu_ps(c+(size_t)0*n+8,_mm256_add_ps(c0_1_0,c0_1_1));
_mm256_storeu_ps(c+(size_t)1*n+0,_mm256_add_ps(c1_0_0,c1_0_1));
_mm256_storeu_ps(c+(size_t)1*n+8,_mm256_add_ps(c1_1_0,c1_1_1));
}
static inline __attribute__((always_inline)) void sm9(const float *a,const float *b,float *c,int n){
__m256 c0_0_0=_mm256_setzero_ps();
__m256 c0_1_0=_mm256_setzero_ps();
__m256 c1_0_0=_mm256_setzero_ps();
__m256 c1_1_0=_mm256_setzero_ps();
__m256 c2_0_0=_mm256_setzero_ps();
__m256 c2_1_0=_mm256_setzero_ps();
__m256 c3_0_0=_mm256_setzero_ps();
__m256 c3_1_0=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int z=0;z<n;z+=1){
{int k=(z+0)^SMALL_XOR;
__m256 b0=_mm256_loadu_ps(b+(size_t)k*n+0);
__m256 b1=_mm256_loadu_ps(b+(size_t)k*n+8);
__m256 a0=_mm256_broadcast_ss(a+(size_t)0*n+k);
c0_0_0=_mm256_fmadd_ps(a0,b0,c0_0_0);
c0_1_0=_mm256_fmadd_ps(a0,b1,c0_1_0);
__m256 a1=_mm256_broadcast_ss(a+(size_t)1*n+k);
c1_0_0=_mm256_fmadd_ps(a1,b0,c1_0_0);
c1_1_0=_mm256_fmadd_ps(a1,b1,c1_1_0);
__m256 a2=_mm256_broadcast_ss(a+(size_t)2*n+k);
c2_0_0=_mm256_fmadd_ps(a2,b0,c2_0_0);
c2_1_0=_mm256_fmadd_ps(a2,b1,c2_1_0);
__m256 a3=_mm256_broadcast_ss(a+(size_t)3*n+k);
c3_0_0=_mm256_fmadd_ps(a3,b0,c3_0_0);
c3_1_0=_mm256_fmadd_ps(a3,b1,c3_1_0);
}
}
_mm256_storeu_ps(c+(size_t)0*n+0,c0_0_0);
_mm256_storeu_ps(c+(size_t)0*n+8,c0_1_0);
_mm256_storeu_ps(c+(size_t)1*n+0,c1_0_0);
_mm256_storeu_ps(c+(size_t)1*n+8,c1_1_0);
_mm256_storeu_ps(c+(size_t)2*n+0,c2_0_0);
_mm256_storeu_ps(c+(size_t)2*n+8,c2_1_0);
_mm256_storeu_ps(c+(size_t)3*n+0,c3_0_0);
_mm256_storeu_ps(c+(size_t)3*n+8,c3_1_0);
}
static int small_gemm(const float *a,const float *b,float *c,int n){
 if(n!=8&&n!=16&&n!=32&&n!=64)return 0;
 if(SMALL_XOR<0||SMALL_XOR>=n)return 0;
if(SMALL_SCHEDULE==1 && n%8==0){for(int i=0;i<n;i+=2)for(int j=0;j<n;j+=8)sm1(a+(size_t)i*n,b+j,c+(size_t)i*n+j,n);return 1;}
if(SMALL_SCHEDULE==2 && n%8==0){for(int i=0;i<n;i+=2)for(int j=0;j<n;j+=8)sm2(a+(size_t)i*n,b+j,c+(size_t)i*n+j,n);return 1;}
if(SMALL_SCHEDULE==3 && n%8==0){for(int i=0;i<n;i+=2)for(int j=0;j<n;j+=8)sm3(a+(size_t)i*n,b+j,c+(size_t)i*n+j,n);return 1;}
if(SMALL_SCHEDULE==4 && n%8==0){for(int i=0;i<n;i+=4)for(int j=0;j<n;j+=8)sm4(a+(size_t)i*n,b+j,c+(size_t)i*n+j,n);return 1;}
if(SMALL_SCHEDULE==5 && n%8==0){for(int i=0;i<n;i+=4)for(int j=0;j<n;j+=8)sm5(a+(size_t)i*n,b+j,c+(size_t)i*n+j,n);return 1;}
if(SMALL_SCHEDULE==6 && n%8==0){for(int i=0;i<n;i+=8)for(int j=0;j<n;j+=8)sm6(a+(size_t)i*n,b+j,c+(size_t)i*n+j,n);return 1;}
if(SMALL_SCHEDULE==7 && n%16==0){for(int i=0;i<n;i+=2)for(int j=0;j<n;j+=16)sm7(a+(size_t)i*n,b+j,c+(size_t)i*n+j,n);return 1;}
if(SMALL_SCHEDULE==8 && n%16==0){for(int i=0;i<n;i+=2)for(int j=0;j<n;j+=16)sm8(a+(size_t)i*n,b+j,c+(size_t)i*n+j,n);return 1;}
if(SMALL_SCHEDULE==9 && n%16==0){for(int i=0;i<n;i+=4)for(int j=0;j<n;j+=16)sm9(a+(size_t)i*n,b+j,c+(size_t)i*n+j,n);return 1;}
return 0;
}

#ifndef FIXED16
#define FIXED16 0
#endif
#if FIXED16
#include "fixed16_generated.h"
#endif
#ifndef TINY_RANK7
#define TINY_RANK7 0
#endif
#ifndef TINY_ROWS
#define TINY_ROWS 4
#endif
/* Signed sparse forms of the rank-seven tensor evaluated on demand.
   No packed input matrices. Constant-size products over SIMD column blocks. */
static inline __attribute__((always_inline)) void tr4p1(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *out){
for(int i=0;i<4;i+=TINY_ROWS)for(int j=0;j<4;j+=4){
__m128 acc[TINY_ROWS];
for(int u=0;u<TINY_ROWS;u++)acc[u]=_mm_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<4;k++){size_t bo=(size_t)k*8+j;__m128 bb=_mm_loadu_ps(b0+bo);
#pragma GCC unroll 4
for(int u=0;u<TINY_ROWS;u++){size_t ao=(size_t)(i+u)*8+k;__m128 aa=_mm_set1_ps(a0[ao]);acc[u]=_mm_fmadd_ps(aa,bb,acc[u]);}}
for(int u=0;u<TINY_ROWS;u++)_mm_storeu_ps(out+(size_t)(i+u)*4+j,acc[u]);}}
static inline __attribute__((always_inline)) void tr4p2(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *out){
for(int i=0;i<4;i+=TINY_ROWS)for(int j=0;j<4;j+=4){
__m128 acc[TINY_ROWS];
for(int u=0;u<TINY_ROWS;u++)acc[u]=_mm_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<4;k++){size_t bo=(size_t)k*8+j;__m128 bb=_mm_loadu_ps(b2+bo);
#pragma GCC unroll 4
for(int u=0;u<TINY_ROWS;u++){size_t ao=(size_t)(i+u)*8+k;__m128 aa=_mm_set1_ps(a1[ao]);acc[u]=_mm_fmadd_ps(aa,bb,acc[u]);}}
for(int u=0;u<TINY_ROWS;u++)_mm_storeu_ps(out+(size_t)(i+u)*4+j,acc[u]);}}
static inline __attribute__((always_inline)) void tr4p3(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *out){
for(int i=0;i<4;i+=TINY_ROWS)for(int j=0;j<4;j+=4){
__m128 acc[TINY_ROWS];
for(int u=0;u<TINY_ROWS;u++)acc[u]=_mm_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<4;k++){size_t bo=(size_t)k*8+j;__m128 bb=_mm_loadu_ps(b3+bo);
#pragma GCC unroll 4
for(int u=0;u<TINY_ROWS;u++){size_t ao=(size_t)(i+u)*8+k;__m128 aa=_mm_set1_ps((a1[ao]-((a2[ao]+a3[ao])-a0[ao])));acc[u]=_mm_fmadd_ps(aa,bb,acc[u]);}}
for(int u=0;u<TINY_ROWS;u++)_mm_storeu_ps(out+(size_t)(i+u)*4+j,acc[u]);}}
static inline __attribute__((always_inline)) void tr4p4(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *out){
for(int i=0;i<4;i+=TINY_ROWS)for(int j=0;j<4;j+=4){
__m128 acc[TINY_ROWS];
for(int u=0;u<TINY_ROWS;u++)acc[u]=_mm_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<4;k++){size_t bo=(size_t)k*8+j;__m128 bb=_mm_sub_ps(_mm_sub_ps(_mm_loadu_ps(b3+bo),_mm_sub_ps(_mm_loadu_ps(b1+bo),_mm_loadu_ps(b0+bo))),_mm_loadu_ps(b2+bo));
#pragma GCC unroll 4
for(int u=0;u<TINY_ROWS;u++){size_t ao=(size_t)(i+u)*8+k;__m128 aa=_mm_set1_ps(a3[ao]);acc[u]=_mm_fmadd_ps(aa,bb,acc[u]);}}
for(int u=0;u<TINY_ROWS;u++)_mm_storeu_ps(out+(size_t)(i+u)*4+j,acc[u]);}}
static inline __attribute__((always_inline)) void tr4p5(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *out){
for(int i=0;i<4;i+=TINY_ROWS)for(int j=0;j<4;j+=4){
__m128 acc[TINY_ROWS];
for(int u=0;u<TINY_ROWS;u++)acc[u]=_mm_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<4;k++){size_t bo=(size_t)k*8+j;__m128 bb=_mm_sub_ps(_mm_loadu_ps(b1+bo),_mm_loadu_ps(b0+bo));
#pragma GCC unroll 4
for(int u=0;u<TINY_ROWS;u++){size_t ao=(size_t)(i+u)*8+k;__m128 aa=_mm_set1_ps((a2[ao]+a3[ao]));acc[u]=_mm_fmadd_ps(aa,bb,acc[u]);}}
for(int u=0;u<TINY_ROWS;u++)_mm_storeu_ps(out+(size_t)(i+u)*4+j,acc[u]);}}
static inline __attribute__((always_inline)) void tr4p6(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *out){
for(int i=0;i<4;i+=TINY_ROWS)for(int j=0;j<4;j+=4){
__m128 acc[TINY_ROWS];
for(int u=0;u<TINY_ROWS;u++)acc[u]=_mm_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<4;k++){size_t bo=(size_t)k*8+j;__m128 bb=_mm_sub_ps(_mm_loadu_ps(b3+bo),_mm_sub_ps(_mm_loadu_ps(b1+bo),_mm_loadu_ps(b0+bo)));
#pragma GCC unroll 4
for(int u=0;u<TINY_ROWS;u++){size_t ao=(size_t)(i+u)*8+k;__m128 aa=_mm_set1_ps(((a2[ao]+a3[ao])-a0[ao]));acc[u]=_mm_fmadd_ps(aa,bb,acc[u]);}}
for(int u=0;u<TINY_ROWS;u++)_mm_storeu_ps(out+(size_t)(i+u)*4+j,acc[u]);}}
static inline __attribute__((always_inline)) void tr4p7(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *out){
for(int i=0;i<4;i+=TINY_ROWS)for(int j=0;j<4;j+=4){
__m128 acc[TINY_ROWS];
for(int u=0;u<TINY_ROWS;u++)acc[u]=_mm_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<4;k++){size_t bo=(size_t)k*8+j;__m128 bb=_mm_sub_ps(_mm_loadu_ps(b3+bo),_mm_loadu_ps(b1+bo));
#pragma GCC unroll 4
for(int u=0;u<TINY_ROWS;u++){size_t ao=(size_t)(i+u)*8+k;__m128 aa=_mm_set1_ps((a0[ao]-a2[ao]));acc[u]=_mm_fmadd_ps(aa,bb,acc[u]);}}
for(int u=0;u<TINY_ROWS;u++)_mm_storeu_ps(out+(size_t)(i+u)*4+j,acc[u]);}}
static void tr4(const float *a,const float *b,float *c){
const int h=4,n=8;const size_t q=16;
const int r=ORBIT&1,k=(ORBIT>>1)&1,t=(ORBIT>>2)&1;
const float *a0=a+(size_t)r*h*n+k*h,*a1=a+(size_t)r*h*n+(1-k)*h,*a2=a+(size_t)(1-r)*h*n+k*h,*a3=a+(size_t)(1-r)*h*n+(1-k)*h;
const float *b0=b+(size_t)k*h*n+t*h,*b1=b+(size_t)k*h*n+(1-t)*h,*b2=b+(size_t)(1-k)*h*n+t*h,*b3=b+(size_t)(1-k)*h*n+(1-t)*h;
float *c0=c+(size_t)r*h*n+t*h,*c1=c+(size_t)r*h*n+(1-t)*h,*c2=c+(size_t)(1-r)*h*n+t*h,*c3=c+(size_t)(1-r)*h*n+(1-t)*h;
_Alignas(64) float p[7*16];
tr4p1(a0,a1,a2,a3,b0,b1,b2,b3,p+0*q);
tr4p2(a0,a1,a2,a3,b0,b1,b2,b3,p+1*q);
tr4p3(a0,a1,a2,a3,b0,b1,b2,b3,p+2*q);
tr4p4(a0,a1,a2,a3,b0,b1,b2,b3,p+3*q);
tr4p5(a0,a1,a2,a3,b0,b1,b2,b3,p+4*q);
tr4p6(a0,a1,a2,a3,b0,b1,b2,b3,p+5*q);
tr4p7(a0,a1,a2,a3,b0,b1,b2,b3,p+6*q);
for(int i=0;i<h;i++)for(int j=0;j<h;j++){size_t z=(size_t)i*h+j,d=(size_t)i*n+j;float u2=p[z]+p[5*q+z],u3=u2+p[6*q+z],u4=u2+p[4*q+z];c0[d]=p[z]+p[q+z];c1[d]=u4+p[2*q+z];c2[d]=u3-p[3*q+z];c3[d]=u3+p[4*q+z];}}
static inline __attribute__((always_inline)) void tr8p1(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *out){
for(int i=0;i<8;i+=TINY_ROWS)for(int j=0;j<8;j+=8){
__m256 acc[TINY_ROWS];
for(int u=0;u<TINY_ROWS;u++)acc[u]=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<8;k++){size_t bo=(size_t)k*16+j;__m256 bb=_mm256_loadu_ps(b0+bo);
#pragma GCC unroll 4
for(int u=0;u<TINY_ROWS;u++){size_t ao=(size_t)(i+u)*16+k;__m256 aa=_mm256_set1_ps(a0[ao]);acc[u]=_mm256_fmadd_ps(aa,bb,acc[u]);}}
for(int u=0;u<TINY_ROWS;u++)_mm256_storeu_ps(out+(size_t)(i+u)*8+j,acc[u]);}}
static inline __attribute__((always_inline)) void tr8p2(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *out){
for(int i=0;i<8;i+=TINY_ROWS)for(int j=0;j<8;j+=8){
__m256 acc[TINY_ROWS];
for(int u=0;u<TINY_ROWS;u++)acc[u]=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<8;k++){size_t bo=(size_t)k*16+j;__m256 bb=_mm256_loadu_ps(b2+bo);
#pragma GCC unroll 4
for(int u=0;u<TINY_ROWS;u++){size_t ao=(size_t)(i+u)*16+k;__m256 aa=_mm256_set1_ps(a1[ao]);acc[u]=_mm256_fmadd_ps(aa,bb,acc[u]);}}
for(int u=0;u<TINY_ROWS;u++)_mm256_storeu_ps(out+(size_t)(i+u)*8+j,acc[u]);}}
static inline __attribute__((always_inline)) void tr8p3(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *out){
for(int i=0;i<8;i+=TINY_ROWS)for(int j=0;j<8;j+=8){
__m256 acc[TINY_ROWS];
for(int u=0;u<TINY_ROWS;u++)acc[u]=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<8;k++){size_t bo=(size_t)k*16+j;__m256 bb=_mm256_loadu_ps(b3+bo);
#pragma GCC unroll 4
for(int u=0;u<TINY_ROWS;u++){size_t ao=(size_t)(i+u)*16+k;__m256 aa=_mm256_set1_ps((a1[ao]-((a2[ao]+a3[ao])-a0[ao])));acc[u]=_mm256_fmadd_ps(aa,bb,acc[u]);}}
for(int u=0;u<TINY_ROWS;u++)_mm256_storeu_ps(out+(size_t)(i+u)*8+j,acc[u]);}}
static inline __attribute__((always_inline)) void tr8p4(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *out){
for(int i=0;i<8;i+=TINY_ROWS)for(int j=0;j<8;j+=8){
__m256 acc[TINY_ROWS];
for(int u=0;u<TINY_ROWS;u++)acc[u]=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<8;k++){size_t bo=(size_t)k*16+j;__m256 bb=_mm256_sub_ps(_mm256_sub_ps(_mm256_loadu_ps(b3+bo),_mm256_sub_ps(_mm256_loadu_ps(b1+bo),_mm256_loadu_ps(b0+bo))),_mm256_loadu_ps(b2+bo));
#pragma GCC unroll 4
for(int u=0;u<TINY_ROWS;u++){size_t ao=(size_t)(i+u)*16+k;__m256 aa=_mm256_set1_ps(a3[ao]);acc[u]=_mm256_fmadd_ps(aa,bb,acc[u]);}}
for(int u=0;u<TINY_ROWS;u++)_mm256_storeu_ps(out+(size_t)(i+u)*8+j,acc[u]);}}
static inline __attribute__((always_inline)) void tr8p5(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *out){
for(int i=0;i<8;i+=TINY_ROWS)for(int j=0;j<8;j+=8){
__m256 acc[TINY_ROWS];
for(int u=0;u<TINY_ROWS;u++)acc[u]=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<8;k++){size_t bo=(size_t)k*16+j;__m256 bb=_mm256_sub_ps(_mm256_loadu_ps(b1+bo),_mm256_loadu_ps(b0+bo));
#pragma GCC unroll 4
for(int u=0;u<TINY_ROWS;u++){size_t ao=(size_t)(i+u)*16+k;__m256 aa=_mm256_set1_ps((a2[ao]+a3[ao]));acc[u]=_mm256_fmadd_ps(aa,bb,acc[u]);}}
for(int u=0;u<TINY_ROWS;u++)_mm256_storeu_ps(out+(size_t)(i+u)*8+j,acc[u]);}}
static inline __attribute__((always_inline)) void tr8p6(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *out){
for(int i=0;i<8;i+=TINY_ROWS)for(int j=0;j<8;j+=8){
__m256 acc[TINY_ROWS];
for(int u=0;u<TINY_ROWS;u++)acc[u]=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<8;k++){size_t bo=(size_t)k*16+j;__m256 bb=_mm256_sub_ps(_mm256_loadu_ps(b3+bo),_mm256_sub_ps(_mm256_loadu_ps(b1+bo),_mm256_loadu_ps(b0+bo)));
#pragma GCC unroll 4
for(int u=0;u<TINY_ROWS;u++){size_t ao=(size_t)(i+u)*16+k;__m256 aa=_mm256_set1_ps(((a2[ao]+a3[ao])-a0[ao]));acc[u]=_mm256_fmadd_ps(aa,bb,acc[u]);}}
for(int u=0;u<TINY_ROWS;u++)_mm256_storeu_ps(out+(size_t)(i+u)*8+j,acc[u]);}}
static inline __attribute__((always_inline)) void tr8p7(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *out){
for(int i=0;i<8;i+=TINY_ROWS)for(int j=0;j<8;j+=8){
__m256 acc[TINY_ROWS];
for(int u=0;u<TINY_ROWS;u++)acc[u]=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<8;k++){size_t bo=(size_t)k*16+j;__m256 bb=_mm256_sub_ps(_mm256_loadu_ps(b3+bo),_mm256_loadu_ps(b1+bo));
#pragma GCC unroll 4
for(int u=0;u<TINY_ROWS;u++){size_t ao=(size_t)(i+u)*16+k;__m256 aa=_mm256_set1_ps((a0[ao]-a2[ao]));acc[u]=_mm256_fmadd_ps(aa,bb,acc[u]);}}
for(int u=0;u<TINY_ROWS;u++)_mm256_storeu_ps(out+(size_t)(i+u)*8+j,acc[u]);}}
static void tr8(const float *a,const float *b,float *c){
const int h=8,n=16;const size_t q=64;
const int r=ORBIT&1,k=(ORBIT>>1)&1,t=(ORBIT>>2)&1;
const float *a0=a+(size_t)r*h*n+k*h,*a1=a+(size_t)r*h*n+(1-k)*h,*a2=a+(size_t)(1-r)*h*n+k*h,*a3=a+(size_t)(1-r)*h*n+(1-k)*h;
const float *b0=b+(size_t)k*h*n+t*h,*b1=b+(size_t)k*h*n+(1-t)*h,*b2=b+(size_t)(1-k)*h*n+t*h,*b3=b+(size_t)(1-k)*h*n+(1-t)*h;
float *c0=c+(size_t)r*h*n+t*h,*c1=c+(size_t)r*h*n+(1-t)*h,*c2=c+(size_t)(1-r)*h*n+t*h,*c3=c+(size_t)(1-r)*h*n+(1-t)*h;
_Alignas(64) float p[7*64];
tr8p1(a0,a1,a2,a3,b0,b1,b2,b3,p+0*q);
tr8p2(a0,a1,a2,a3,b0,b1,b2,b3,p+1*q);
tr8p3(a0,a1,a2,a3,b0,b1,b2,b3,p+2*q);
tr8p4(a0,a1,a2,a3,b0,b1,b2,b3,p+3*q);
tr8p5(a0,a1,a2,a3,b0,b1,b2,b3,p+4*q);
tr8p6(a0,a1,a2,a3,b0,b1,b2,b3,p+5*q);
tr8p7(a0,a1,a2,a3,b0,b1,b2,b3,p+6*q);
for(int i=0;i<h;i++)for(int j=0;j<h;j++){size_t z=(size_t)i*h+j,d=(size_t)i*n+j;float u2=p[z]+p[5*q+z],u3=u2+p[6*q+z],u4=u2+p[4*q+z];c0[d]=p[z]+p[q+z];c1[d]=u4+p[2*q+z];c2[d]=u3-p[3*q+z];c3[d]=u3+p[4*q+z];}}
static inline __attribute__((always_inline)) void tr16p1(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *out){
for(int i=0;i<16;i+=TINY_ROWS)for(int j=0;j<16;j+=8){
__m256 acc[TINY_ROWS];
for(int u=0;u<TINY_ROWS;u++)acc[u]=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<16;k++){size_t bo=(size_t)k*32+j;__m256 bb=_mm256_loadu_ps(b0+bo);
#pragma GCC unroll 4
for(int u=0;u<TINY_ROWS;u++){size_t ao=(size_t)(i+u)*32+k;__m256 aa=_mm256_set1_ps(a0[ao]);acc[u]=_mm256_fmadd_ps(aa,bb,acc[u]);}}
for(int u=0;u<TINY_ROWS;u++)_mm256_storeu_ps(out+(size_t)(i+u)*16+j,acc[u]);}}
static inline __attribute__((always_inline)) void tr16p2(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *out){
for(int i=0;i<16;i+=TINY_ROWS)for(int j=0;j<16;j+=8){
__m256 acc[TINY_ROWS];
for(int u=0;u<TINY_ROWS;u++)acc[u]=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<16;k++){size_t bo=(size_t)k*32+j;__m256 bb=_mm256_loadu_ps(b2+bo);
#pragma GCC unroll 4
for(int u=0;u<TINY_ROWS;u++){size_t ao=(size_t)(i+u)*32+k;__m256 aa=_mm256_set1_ps(a1[ao]);acc[u]=_mm256_fmadd_ps(aa,bb,acc[u]);}}
for(int u=0;u<TINY_ROWS;u++)_mm256_storeu_ps(out+(size_t)(i+u)*16+j,acc[u]);}}
static inline __attribute__((always_inline)) void tr16p3(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *out){
for(int i=0;i<16;i+=TINY_ROWS)for(int j=0;j<16;j+=8){
__m256 acc[TINY_ROWS];
for(int u=0;u<TINY_ROWS;u++)acc[u]=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<16;k++){size_t bo=(size_t)k*32+j;__m256 bb=_mm256_loadu_ps(b3+bo);
#pragma GCC unroll 4
for(int u=0;u<TINY_ROWS;u++){size_t ao=(size_t)(i+u)*32+k;__m256 aa=_mm256_set1_ps((a1[ao]-((a2[ao]+a3[ao])-a0[ao])));acc[u]=_mm256_fmadd_ps(aa,bb,acc[u]);}}
for(int u=0;u<TINY_ROWS;u++)_mm256_storeu_ps(out+(size_t)(i+u)*16+j,acc[u]);}}
static inline __attribute__((always_inline)) void tr16p4(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *out){
for(int i=0;i<16;i+=TINY_ROWS)for(int j=0;j<16;j+=8){
__m256 acc[TINY_ROWS];
for(int u=0;u<TINY_ROWS;u++)acc[u]=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<16;k++){size_t bo=(size_t)k*32+j;__m256 bb=_mm256_sub_ps(_mm256_sub_ps(_mm256_loadu_ps(b3+bo),_mm256_sub_ps(_mm256_loadu_ps(b1+bo),_mm256_loadu_ps(b0+bo))),_mm256_loadu_ps(b2+bo));
#pragma GCC unroll 4
for(int u=0;u<TINY_ROWS;u++){size_t ao=(size_t)(i+u)*32+k;__m256 aa=_mm256_set1_ps(a3[ao]);acc[u]=_mm256_fmadd_ps(aa,bb,acc[u]);}}
for(int u=0;u<TINY_ROWS;u++)_mm256_storeu_ps(out+(size_t)(i+u)*16+j,acc[u]);}}
static inline __attribute__((always_inline)) void tr16p5(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *out){
for(int i=0;i<16;i+=TINY_ROWS)for(int j=0;j<16;j+=8){
__m256 acc[TINY_ROWS];
for(int u=0;u<TINY_ROWS;u++)acc[u]=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<16;k++){size_t bo=(size_t)k*32+j;__m256 bb=_mm256_sub_ps(_mm256_loadu_ps(b1+bo),_mm256_loadu_ps(b0+bo));
#pragma GCC unroll 4
for(int u=0;u<TINY_ROWS;u++){size_t ao=(size_t)(i+u)*32+k;__m256 aa=_mm256_set1_ps((a2[ao]+a3[ao]));acc[u]=_mm256_fmadd_ps(aa,bb,acc[u]);}}
for(int u=0;u<TINY_ROWS;u++)_mm256_storeu_ps(out+(size_t)(i+u)*16+j,acc[u]);}}
static inline __attribute__((always_inline)) void tr16p6(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *out){
for(int i=0;i<16;i+=TINY_ROWS)for(int j=0;j<16;j+=8){
__m256 acc[TINY_ROWS];
for(int u=0;u<TINY_ROWS;u++)acc[u]=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<16;k++){size_t bo=(size_t)k*32+j;__m256 bb=_mm256_sub_ps(_mm256_loadu_ps(b3+bo),_mm256_sub_ps(_mm256_loadu_ps(b1+bo),_mm256_loadu_ps(b0+bo)));
#pragma GCC unroll 4
for(int u=0;u<TINY_ROWS;u++){size_t ao=(size_t)(i+u)*32+k;__m256 aa=_mm256_set1_ps(((a2[ao]+a3[ao])-a0[ao]));acc[u]=_mm256_fmadd_ps(aa,bb,acc[u]);}}
for(int u=0;u<TINY_ROWS;u++)_mm256_storeu_ps(out+(size_t)(i+u)*16+j,acc[u]);}}
static inline __attribute__((always_inline)) void tr16p7(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *out){
for(int i=0;i<16;i+=TINY_ROWS)for(int j=0;j<16;j+=8){
__m256 acc[TINY_ROWS];
for(int u=0;u<TINY_ROWS;u++)acc[u]=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<16;k++){size_t bo=(size_t)k*32+j;__m256 bb=_mm256_sub_ps(_mm256_loadu_ps(b3+bo),_mm256_loadu_ps(b1+bo));
#pragma GCC unroll 4
for(int u=0;u<TINY_ROWS;u++){size_t ao=(size_t)(i+u)*32+k;__m256 aa=_mm256_set1_ps((a0[ao]-a2[ao]));acc[u]=_mm256_fmadd_ps(aa,bb,acc[u]);}}
for(int u=0;u<TINY_ROWS;u++)_mm256_storeu_ps(out+(size_t)(i+u)*16+j,acc[u]);}}
static void tr16(const float *a,const float *b,float *c){
const int h=16,n=32;const size_t q=256;
const int r=ORBIT&1,k=(ORBIT>>1)&1,t=(ORBIT>>2)&1;
const float *a0=a+(size_t)r*h*n+k*h,*a1=a+(size_t)r*h*n+(1-k)*h,*a2=a+(size_t)(1-r)*h*n+k*h,*a3=a+(size_t)(1-r)*h*n+(1-k)*h;
const float *b0=b+(size_t)k*h*n+t*h,*b1=b+(size_t)k*h*n+(1-t)*h,*b2=b+(size_t)(1-k)*h*n+t*h,*b3=b+(size_t)(1-k)*h*n+(1-t)*h;
float *c0=c+(size_t)r*h*n+t*h,*c1=c+(size_t)r*h*n+(1-t)*h,*c2=c+(size_t)(1-r)*h*n+t*h,*c3=c+(size_t)(1-r)*h*n+(1-t)*h;
_Alignas(64) float p[7*256];
tr16p1(a0,a1,a2,a3,b0,b1,b2,b3,p+0*q);
tr16p2(a0,a1,a2,a3,b0,b1,b2,b3,p+1*q);
tr16p3(a0,a1,a2,a3,b0,b1,b2,b3,p+2*q);
tr16p4(a0,a1,a2,a3,b0,b1,b2,b3,p+3*q);
tr16p5(a0,a1,a2,a3,b0,b1,b2,b3,p+4*q);
tr16p6(a0,a1,a2,a3,b0,b1,b2,b3,p+5*q);
tr16p7(a0,a1,a2,a3,b0,b1,b2,b3,p+6*q);
for(int i=0;i<h;i++)for(int j=0;j<h;j++){size_t z=(size_t)i*h+j,d=(size_t)i*n+j;float u2=p[z]+p[5*q+z],u3=u2+p[6*q+z],u4=u2+p[4*q+z];c0[d]=p[z]+p[q+z];c1[d]=u4+p[2*q+z];c2[d]=u3-p[3*q+z];c3[d]=u3+p[4*q+z];}}
static inline __attribute__((always_inline)) void tr32p1(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *out){
for(int i=0;i<32;i+=TINY_ROWS)for(int j=0;j<32;j+=8){
__m256 acc[TINY_ROWS];
for(int u=0;u<TINY_ROWS;u++)acc[u]=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<32;k++){size_t bo=(size_t)k*64+j;__m256 bb=_mm256_loadu_ps(b0+bo);
#pragma GCC unroll 4
for(int u=0;u<TINY_ROWS;u++){size_t ao=(size_t)(i+u)*64+k;__m256 aa=_mm256_set1_ps(a0[ao]);acc[u]=_mm256_fmadd_ps(aa,bb,acc[u]);}}
for(int u=0;u<TINY_ROWS;u++)_mm256_storeu_ps(out+(size_t)(i+u)*32+j,acc[u]);}}
static inline __attribute__((always_inline)) void tr32p2(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *out){
for(int i=0;i<32;i+=TINY_ROWS)for(int j=0;j<32;j+=8){
__m256 acc[TINY_ROWS];
for(int u=0;u<TINY_ROWS;u++)acc[u]=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<32;k++){size_t bo=(size_t)k*64+j;__m256 bb=_mm256_loadu_ps(b2+bo);
#pragma GCC unroll 4
for(int u=0;u<TINY_ROWS;u++){size_t ao=(size_t)(i+u)*64+k;__m256 aa=_mm256_set1_ps(a1[ao]);acc[u]=_mm256_fmadd_ps(aa,bb,acc[u]);}}
for(int u=0;u<TINY_ROWS;u++)_mm256_storeu_ps(out+(size_t)(i+u)*32+j,acc[u]);}}
static inline __attribute__((always_inline)) void tr32p3(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *out){
for(int i=0;i<32;i+=TINY_ROWS)for(int j=0;j<32;j+=8){
__m256 acc[TINY_ROWS];
for(int u=0;u<TINY_ROWS;u++)acc[u]=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<32;k++){size_t bo=(size_t)k*64+j;__m256 bb=_mm256_loadu_ps(b3+bo);
#pragma GCC unroll 4
for(int u=0;u<TINY_ROWS;u++){size_t ao=(size_t)(i+u)*64+k;__m256 aa=_mm256_set1_ps((a1[ao]-((a2[ao]+a3[ao])-a0[ao])));acc[u]=_mm256_fmadd_ps(aa,bb,acc[u]);}}
for(int u=0;u<TINY_ROWS;u++)_mm256_storeu_ps(out+(size_t)(i+u)*32+j,acc[u]);}}
static inline __attribute__((always_inline)) void tr32p4(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *out){
for(int i=0;i<32;i+=TINY_ROWS)for(int j=0;j<32;j+=8){
__m256 acc[TINY_ROWS];
for(int u=0;u<TINY_ROWS;u++)acc[u]=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<32;k++){size_t bo=(size_t)k*64+j;__m256 bb=_mm256_sub_ps(_mm256_sub_ps(_mm256_loadu_ps(b3+bo),_mm256_sub_ps(_mm256_loadu_ps(b1+bo),_mm256_loadu_ps(b0+bo))),_mm256_loadu_ps(b2+bo));
#pragma GCC unroll 4
for(int u=0;u<TINY_ROWS;u++){size_t ao=(size_t)(i+u)*64+k;__m256 aa=_mm256_set1_ps(a3[ao]);acc[u]=_mm256_fmadd_ps(aa,bb,acc[u]);}}
for(int u=0;u<TINY_ROWS;u++)_mm256_storeu_ps(out+(size_t)(i+u)*32+j,acc[u]);}}
static inline __attribute__((always_inline)) void tr32p5(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *out){
for(int i=0;i<32;i+=TINY_ROWS)for(int j=0;j<32;j+=8){
__m256 acc[TINY_ROWS];
for(int u=0;u<TINY_ROWS;u++)acc[u]=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<32;k++){size_t bo=(size_t)k*64+j;__m256 bb=_mm256_sub_ps(_mm256_loadu_ps(b1+bo),_mm256_loadu_ps(b0+bo));
#pragma GCC unroll 4
for(int u=0;u<TINY_ROWS;u++){size_t ao=(size_t)(i+u)*64+k;__m256 aa=_mm256_set1_ps((a2[ao]+a3[ao]));acc[u]=_mm256_fmadd_ps(aa,bb,acc[u]);}}
for(int u=0;u<TINY_ROWS;u++)_mm256_storeu_ps(out+(size_t)(i+u)*32+j,acc[u]);}}
static inline __attribute__((always_inline)) void tr32p6(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *out){
for(int i=0;i<32;i+=TINY_ROWS)for(int j=0;j<32;j+=8){
__m256 acc[TINY_ROWS];
for(int u=0;u<TINY_ROWS;u++)acc[u]=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<32;k++){size_t bo=(size_t)k*64+j;__m256 bb=_mm256_sub_ps(_mm256_loadu_ps(b3+bo),_mm256_sub_ps(_mm256_loadu_ps(b1+bo),_mm256_loadu_ps(b0+bo)));
#pragma GCC unroll 4
for(int u=0;u<TINY_ROWS;u++){size_t ao=(size_t)(i+u)*64+k;__m256 aa=_mm256_set1_ps(((a2[ao]+a3[ao])-a0[ao]));acc[u]=_mm256_fmadd_ps(aa,bb,acc[u]);}}
for(int u=0;u<TINY_ROWS;u++)_mm256_storeu_ps(out+(size_t)(i+u)*32+j,acc[u]);}}
static inline __attribute__((always_inline)) void tr32p7(const float *a0,const float *a1,const float *a2,const float *a3,const float *b0,const float *b1,const float *b2,const float *b3,float *out){
for(int i=0;i<32;i+=TINY_ROWS)for(int j=0;j<32;j+=8){
__m256 acc[TINY_ROWS];
for(int u=0;u<TINY_ROWS;u++)acc[u]=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<32;k++){size_t bo=(size_t)k*64+j;__m256 bb=_mm256_sub_ps(_mm256_loadu_ps(b3+bo),_mm256_loadu_ps(b1+bo));
#pragma GCC unroll 4
for(int u=0;u<TINY_ROWS;u++){size_t ao=(size_t)(i+u)*64+k;__m256 aa=_mm256_set1_ps((a0[ao]-a2[ao]));acc[u]=_mm256_fmadd_ps(aa,bb,acc[u]);}}
for(int u=0;u<TINY_ROWS;u++)_mm256_storeu_ps(out+(size_t)(i+u)*32+j,acc[u]);}}
static void tr32(const float *a,const float *b,float *c){
const int h=32,n=64;const size_t q=1024;
const int r=ORBIT&1,k=(ORBIT>>1)&1,t=(ORBIT>>2)&1;
const float *a0=a+(size_t)r*h*n+k*h,*a1=a+(size_t)r*h*n+(1-k)*h,*a2=a+(size_t)(1-r)*h*n+k*h,*a3=a+(size_t)(1-r)*h*n+(1-k)*h;
const float *b0=b+(size_t)k*h*n+t*h,*b1=b+(size_t)k*h*n+(1-t)*h,*b2=b+(size_t)(1-k)*h*n+t*h,*b3=b+(size_t)(1-k)*h*n+(1-t)*h;
float *c0=c+(size_t)r*h*n+t*h,*c1=c+(size_t)r*h*n+(1-t)*h,*c2=c+(size_t)(1-r)*h*n+t*h,*c3=c+(size_t)(1-r)*h*n+(1-t)*h;
_Alignas(64) float p[7*1024];
tr32p1(a0,a1,a2,a3,b0,b1,b2,b3,p+0*q);
tr32p2(a0,a1,a2,a3,b0,b1,b2,b3,p+1*q);
tr32p3(a0,a1,a2,a3,b0,b1,b2,b3,p+2*q);
tr32p4(a0,a1,a2,a3,b0,b1,b2,b3,p+3*q);
tr32p5(a0,a1,a2,a3,b0,b1,b2,b3,p+4*q);
tr32p6(a0,a1,a2,a3,b0,b1,b2,b3,p+5*q);
tr32p7(a0,a1,a2,a3,b0,b1,b2,b3,p+6*q);
for(int i=0;i<h;i++)for(int j=0;j<h;j++){size_t z=(size_t)i*h+j,d=(size_t)i*n+j;float u2=p[z]+p[5*q+z],u3=u2+p[6*q+z],u4=u2+p[4*q+z];c0[d]=p[z]+p[q+z];c1[d]=u4+p[2*q+z];c2[d]=u3-p[3*q+z];c3[d]=u3+p[4*q+z];}}
static int tiny_rank7(const float *a,const float *b,float *c,int n){switch(n){case 8:tr4(a,b,c);return 1;case 16:tr8(a,b,c);return 1;case 32:tr16(a,b,c);return 1;case 64:tr32(a,b,c);return 1;default:return 0;}}


#ifndef CACHE_PAD
#define CACHE_PAD 0
#endif
#ifndef CACHE_ROOT
#define CACHE_ROOT 0
#endif
/* For a power-of-two block width >=32, adding an odd number of
   64-byte lines makes consecutive row-start indices a full cycle
   in an ideal power-of-two cache-set index. No change to arithmetic. */
static void padlin(float *d,const float *a,const float *b,int n,int ds,int as,int bs,int sign){
 if(sign==1){for(int i=0;i<n;i++)for(int j=0;j<n;j++)d[(size_t)i*ds+j]=a[(size_t)i*as+j]+b[(size_t)i*bs+j];}
 else {for(int i=0;i<n;i++)for(int j=0;j<n;j++)d[(size_t)i*ds+j]=a[(size_t)i*as+j]-b[(size_t)i*bs+j];}
}
static void padput(float *c,const float *p,int n,int cs,int ps,int sign){
 if(sign==1){for(int i=0;i<n;i++)for(int j=0;j<n;j++)c[(size_t)i*cs+j]+=p[(size_t)i*ps+j];}
 else {for(int i=0;i<n;i++)for(int j=0;j<n;j++)c[(size_t)i*cs+j]-=p[(size_t)i*ps+j];}
}
static size_t pad_space(int n,int d){
 size_t total=0;while(d>0&&n>=LEAF&&!(n&1)){n/=2;total+=4*(size_t)n*(n+CACHE_PAD);d--;}return total;
}
static void padrec(const float *a,const float *b,float *c,int n,int as,int bs,int cs,int d,float *w){
 if(d==0||n<LEAF||(n&1)){base(a,b,c,n,n,n,as,bs,cs);return;}
 int h=n/2,hs=h+CACHE_PAD;size_t q=(size_t)h*hs;
 float *x=w,*y=x+q,*z=y+q,*p=z+q,*next=p+q;
 unsigned o=ORBIT_PATTERN?((unsigned)ORBIT_PATTERN>>(3*((d-1)%10)))&7u:ORBIT;
 int r=o&1,k=(o>>1)&1,t=(o>>2)&1;
 const float *a0=a+(size_t)r*h*as+k*h,*a1=a+(size_t)r*h*as+(1-k)*h,*a2=a+(size_t)(1-r)*h*as+k*h,*a3=a+(size_t)(1-r)*h*as+(1-k)*h;
 const float *b0=b+(size_t)k*h*bs+t*h,*b1=b+(size_t)k*h*bs+(1-t)*h,*b2=b+(size_t)(1-k)*h*bs+t*h,*b3=b+(size_t)(1-k)*h*bs+(1-t)*h;
 float *c0=c+(size_t)r*h*cs+t*h,*c1=c+(size_t)r*h*cs+(1-t)*h,*c2=c+(size_t)(1-r)*h*cs+t*h,*c3=c+(size_t)(1-r)*h*cs+(1-t)*h;
 padrec(a0,b0,c0,h,as,bs,cs,d-1,next);
 padlin(x,a2,a3,h,hs,as,as,1);padlin(y,b1,b0,h,hs,bs,bs,-1);
 padrec(x,y,c3,h,hs,hs,cs,d-1,next);
 padlin(x,x,a0,h,hs,hs,as,-1);padlin(y,b3,y,h,hs,bs,hs,-1);
 padrec(x,y,c1,h,hs,hs,cs,d-1,next);
 padlin(x,a1,x,h,hs,as,hs,-1);padrec(x,b3,p,h,hs,bs,hs,d-1,next);
 padlin(x,a0,a2,h,hs,as,as,-1);padlin(z,b3,b1,h,hs,bs,bs,-1);
 padrec(x,z,c2,h,hs,hs,cs,d-1,next);
 for(int i=0;i<h;i++)for(int j=0;j<h;j++){
  size_t u=(size_t)i*cs+j,v=(size_t)i*hs+j;
  float u2=c0[u]+c1[u],u3=u2+c2[u],u4=u2+c3[u];
  c1[u]=u4+p[v];c2[u]=u3;c3[u]=u3+c3[u];
 }
 padlin(y,y,b2,h,hs,hs,bs,-1);padrec(a3,y,p,h,as,hs,hs,d-1,next);padput(c2,p,h,cs,hs,-1);
 padrec(a1,b2,p,h,as,bs,hs,d-1,next);padput(c0,p,h,cs,hs,1);
}
static int padgemm(const float *a,const float *b,float *c,int n){
 if(n<LEAF||n>8192||(n&(n-1))||DEPTH==0)return 0;
 int stride=n+CACHE_PAD;size_t q=(size_t)n*stride,need=pad_space(n,DEPTH);
 size_t extra=CACHE_ROOT==1?2*q:CACHE_ROOT==2?3*q:0;
 float *w=malloc((need+extra+16)*sizeof(float));if(!w)return 0;
 const float *aa=a,*bb=b;float *cc=c;int as=n,bs=n,cs=n;
 if(CACHE_ROOT){
  float *x=w+need,*y=x+q;
  for(int i=0;i<n;i++){memcpy(x+(size_t)i*stride,a+(size_t)i*n,n*sizeof(float));memcpy(y+(size_t)i*stride,b+(size_t)i*n,n*sizeof(float));}
  aa=x;bb=y;as=bs=stride;
  if(CACHE_ROOT==2){cc=y+q;cs=stride;}
 }
 padrec(aa,bb,cc,n,as,bs,cs,DEPTH,w);
 if(CACHE_ROOT==2)for(int i=0;i<n;i++)memcpy(c+(size_t)i*n,cc+(size_t)i*cs,n*sizeof(float));
 free(w);return 1;
}

#ifndef MIXED64
#define MIXED64 0
#endif
/* Exact covers of the output rectangle. Direct AVX2, no packing. */
static inline __attribute__((always_inline)) void mx4_16(const float *a,const float *b,float *c){
__m256 t0_0=_mm256_setzero_ps();
__m256 t0_1=_mm256_setzero_ps();
__m256 t1_0=_mm256_setzero_ps();
__m256 t1_1=_mm256_setzero_ps();
__m256 t2_0=_mm256_setzero_ps();
__m256 t2_1=_mm256_setzero_ps();
__m256 t3_0=_mm256_setzero_ps();
__m256 t3_1=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<64;k++){
__m256 b0=_mm256_loadu_ps(b+64*k+0);
__m256 b1=_mm256_loadu_ps(b+64*k+8);
{__m256 a0=_mm256_broadcast_ss(a+0+k);
t0_0=_mm256_fmadd_ps(a0,b0,t0_0);
t0_1=_mm256_fmadd_ps(a0,b1,t0_1);
}
{__m256 a0=_mm256_broadcast_ss(a+64+k);
t1_0=_mm256_fmadd_ps(a0,b0,t1_0);
t1_1=_mm256_fmadd_ps(a0,b1,t1_1);
}
{__m256 a0=_mm256_broadcast_ss(a+128+k);
t2_0=_mm256_fmadd_ps(a0,b0,t2_0);
t2_1=_mm256_fmadd_ps(a0,b1,t2_1);
}
{__m256 a0=_mm256_broadcast_ss(a+192+k);
t3_0=_mm256_fmadd_ps(a0,b0,t3_0);
t3_1=_mm256_fmadd_ps(a0,b1,t3_1);
}
}
_mm256_storeu_ps(c+0,t0_0);
_mm256_storeu_ps(c+8,t0_1);
_mm256_storeu_ps(c+64,t1_0);
_mm256_storeu_ps(c+72,t1_1);
_mm256_storeu_ps(c+128,t2_0);
_mm256_storeu_ps(c+136,t2_1);
_mm256_storeu_ps(c+192,t3_0);
_mm256_storeu_ps(c+200,t3_1);
}
static inline __attribute__((always_inline)) void mx4_24(const float *a,const float *b,float *c){
__m256 t0_0=_mm256_setzero_ps();
__m256 t0_1=_mm256_setzero_ps();
__m256 t0_2=_mm256_setzero_ps();
__m256 t1_0=_mm256_setzero_ps();
__m256 t1_1=_mm256_setzero_ps();
__m256 t1_2=_mm256_setzero_ps();
__m256 t2_0=_mm256_setzero_ps();
__m256 t2_1=_mm256_setzero_ps();
__m256 t2_2=_mm256_setzero_ps();
__m256 t3_0=_mm256_setzero_ps();
__m256 t3_1=_mm256_setzero_ps();
__m256 t3_2=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<64;k++){
__m256 b0=_mm256_loadu_ps(b+64*k+0);
__m256 b1=_mm256_loadu_ps(b+64*k+8);
__m256 b2=_mm256_loadu_ps(b+64*k+16);
{__m256 a0=_mm256_broadcast_ss(a+0+k);
t0_0=_mm256_fmadd_ps(a0,b0,t0_0);
t0_1=_mm256_fmadd_ps(a0,b1,t0_1);
t0_2=_mm256_fmadd_ps(a0,b2,t0_2);
}
{__m256 a0=_mm256_broadcast_ss(a+64+k);
t1_0=_mm256_fmadd_ps(a0,b0,t1_0);
t1_1=_mm256_fmadd_ps(a0,b1,t1_1);
t1_2=_mm256_fmadd_ps(a0,b2,t1_2);
}
{__m256 a0=_mm256_broadcast_ss(a+128+k);
t2_0=_mm256_fmadd_ps(a0,b0,t2_0);
t2_1=_mm256_fmadd_ps(a0,b1,t2_1);
t2_2=_mm256_fmadd_ps(a0,b2,t2_2);
}
{__m256 a0=_mm256_broadcast_ss(a+192+k);
t3_0=_mm256_fmadd_ps(a0,b0,t3_0);
t3_1=_mm256_fmadd_ps(a0,b1,t3_1);
t3_2=_mm256_fmadd_ps(a0,b2,t3_2);
}
}
_mm256_storeu_ps(c+0,t0_0);
_mm256_storeu_ps(c+8,t0_1);
_mm256_storeu_ps(c+16,t0_2);
_mm256_storeu_ps(c+64,t1_0);
_mm256_storeu_ps(c+72,t1_1);
_mm256_storeu_ps(c+80,t1_2);
_mm256_storeu_ps(c+128,t2_0);
_mm256_storeu_ps(c+136,t2_1);
_mm256_storeu_ps(c+144,t2_2);
_mm256_storeu_ps(c+192,t3_0);
_mm256_storeu_ps(c+200,t3_1);
_mm256_storeu_ps(c+208,t3_2);
}
static inline __attribute__((always_inline)) void mx6_16(const float *a,const float *b,float *c){
__m256 t0_0=_mm256_setzero_ps();
__m256 t0_1=_mm256_setzero_ps();
__m256 t1_0=_mm256_setzero_ps();
__m256 t1_1=_mm256_setzero_ps();
__m256 t2_0=_mm256_setzero_ps();
__m256 t2_1=_mm256_setzero_ps();
__m256 t3_0=_mm256_setzero_ps();
__m256 t3_1=_mm256_setzero_ps();
__m256 t4_0=_mm256_setzero_ps();
__m256 t4_1=_mm256_setzero_ps();
__m256 t5_0=_mm256_setzero_ps();
__m256 t5_1=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<64;k++){
__m256 b0=_mm256_loadu_ps(b+64*k+0);
__m256 b1=_mm256_loadu_ps(b+64*k+8);
{__m256 a0=_mm256_broadcast_ss(a+0+k);
t0_0=_mm256_fmadd_ps(a0,b0,t0_0);
t0_1=_mm256_fmadd_ps(a0,b1,t0_1);
}
{__m256 a0=_mm256_broadcast_ss(a+64+k);
t1_0=_mm256_fmadd_ps(a0,b0,t1_0);
t1_1=_mm256_fmadd_ps(a0,b1,t1_1);
}
{__m256 a0=_mm256_broadcast_ss(a+128+k);
t2_0=_mm256_fmadd_ps(a0,b0,t2_0);
t2_1=_mm256_fmadd_ps(a0,b1,t2_1);
}
{__m256 a0=_mm256_broadcast_ss(a+192+k);
t3_0=_mm256_fmadd_ps(a0,b0,t3_0);
t3_1=_mm256_fmadd_ps(a0,b1,t3_1);
}
{__m256 a0=_mm256_broadcast_ss(a+256+k);
t4_0=_mm256_fmadd_ps(a0,b0,t4_0);
t4_1=_mm256_fmadd_ps(a0,b1,t4_1);
}
{__m256 a0=_mm256_broadcast_ss(a+320+k);
t5_0=_mm256_fmadd_ps(a0,b0,t5_0);
t5_1=_mm256_fmadd_ps(a0,b1,t5_1);
}
}
_mm256_storeu_ps(c+0,t0_0);
_mm256_storeu_ps(c+8,t0_1);
_mm256_storeu_ps(c+64,t1_0);
_mm256_storeu_ps(c+72,t1_1);
_mm256_storeu_ps(c+128,t2_0);
_mm256_storeu_ps(c+136,t2_1);
_mm256_storeu_ps(c+192,t3_0);
_mm256_storeu_ps(c+200,t3_1);
_mm256_storeu_ps(c+256,t4_0);
_mm256_storeu_ps(c+264,t4_1);
_mm256_storeu_ps(c+320,t5_0);
_mm256_storeu_ps(c+328,t5_1);
}
static inline __attribute__((always_inline)) void mx3_32(const float *a,const float *b,float *c){
__m256 t0_0=_mm256_setzero_ps();
__m256 t0_1=_mm256_setzero_ps();
__m256 t0_2=_mm256_setzero_ps();
__m256 t0_3=_mm256_setzero_ps();
__m256 t1_0=_mm256_setzero_ps();
__m256 t1_1=_mm256_setzero_ps();
__m256 t1_2=_mm256_setzero_ps();
__m256 t1_3=_mm256_setzero_ps();
__m256 t2_0=_mm256_setzero_ps();
__m256 t2_1=_mm256_setzero_ps();
__m256 t2_2=_mm256_setzero_ps();
__m256 t2_3=_mm256_setzero_ps();
#pragma GCC unroll 4
for(int k=0;k<64;k++){
__m256 a0=_mm256_broadcast_ss(a+0+k);
__m256 a1=_mm256_broadcast_ss(a+64+k);
__m256 a2=_mm256_broadcast_ss(a+128+k);
{__m256 b0=_mm256_loadu_ps(b+64*k+0);
t0_0=_mm256_fmadd_ps(a0,b0,t0_0);
t1_0=_mm256_fmadd_ps(a1,b0,t1_0);
t2_0=_mm256_fmadd_ps(a2,b0,t2_0);
}
{__m256 b0=_mm256_loadu_ps(b+64*k+8);
t0_1=_mm256_fmadd_ps(a0,b0,t0_1);
t1_1=_mm256_fmadd_ps(a1,b0,t1_1);
t2_1=_mm256_fmadd_ps(a2,b0,t2_1);
}
{__m256 b0=_mm256_loadu_ps(b+64*k+16);
t0_2=_mm256_fmadd_ps(a0,b0,t0_2);
t1_2=_mm256_fmadd_ps(a1,b0,t1_2);
t2_2=_mm256_fmadd_ps(a2,b0,t2_2);
}
{__m256 b0=_mm256_loadu_ps(b+64*k+24);
t0_3=_mm256_fmadd_ps(a0,b0,t0_3);
t1_3=_mm256_fmadd_ps(a1,b0,t1_3);
t2_3=_mm256_fmadd_ps(a2,b0,t2_3);
}
}
_mm256_storeu_ps(c+0,t0_0);
_mm256_storeu_ps(c+8,t0_1);
_mm256_storeu_ps(c+16,t0_2);
_mm256_storeu_ps(c+24,t0_3);
_mm256_storeu_ps(c+64,t1_0);
_mm256_storeu_ps(c+72,t1_1);
_mm256_storeu_ps(c+80,t1_2);
_mm256_storeu_ps(c+88,t1_3);
_mm256_storeu_ps(c+128,t2_0);
_mm256_storeu_ps(c+136,t2_1);
_mm256_storeu_ps(c+144,t2_2);
_mm256_storeu_ps(c+152,t2_3);
}
static void mixed64(const float *a,const float *b,float *c){
#define MX(R,W,I,J) mx##R##_##W(a+(I)*64,b+(J),c+(I)*64+(J))
 if(MIXED64==1){for(int i=0;i<64;i+=4)for(int j=0;j<64;j+=16)MX(4,16,i,j);}
 else if(MIXED64==2){for(int i=0;i<64;i+=4){MX(4,24,i,0);MX(4,24,i,24);MX(4,16,i,48);}}
 else if(MIXED64==3){for(int i=0;i<64;i+=4){MX(4,24,i,0);MX(4,24,i,24);}for(int i=0;i<60;i+=6)MX(6,16,i,48);MX(4,16,60,48);}
 else if(MIXED64==4){for(int i=0;i<60;i+=3){MX(3,32,i,0);MX(3,32,i,32);}MX(4,24,60,0);MX(4,24,60,24);MX(4,16,60,48);}
 else if(MIXED64==5){for(int i=0;i<60;i+=3){MX(3,32,i,0);MX(3,32,i,32);}for(int j=0;j<64;j+=16)MX(4,16,60,j);}
 else {for(int i=0;i<60;i+=6)for(int j=0;j<64;j+=16)MX(6,16,i,j);for(int j=0;j<64;j+=16)MX(4,16,60,j);}
#undef MX
}

#ifndef COVER_DP
#define COVER_DP 0
#endif
#if COVER_DP
#include "cover_generated.h"
#endif
#ifndef MATCH8
#define MATCH8 0
#endif
/* Two perfect matchings of K-half and column-half coordinates.
 * Lower/upper lanes hold independent four-term contractions.
 * X + exchange128(Y) reconstructs one entire output row. */
static inline __attribute__((always_inline)) __m256 match_d(__m256 u,__m256 v){return _mm256_permute2f128_ps(u,v,0x30);}
static inline __attribute__((always_inline)) __m256 match_e(__m256 u,__m256 v){return _mm256_permute2f128_ps(u,v,0x21);}
static void match8(const float *a,const float *b,float *c){
 if(MATCH8==1 || MATCH8==2){
  _Alignas(32) __m256 d[4],e[4];
  for(int k=0;k<4;k++){__m256 u=_mm256_loadu_ps(b+8*k),v=_mm256_loadu_ps(b+8*(k+4));d[k]=match_d(u,v);e[k]=match_e(u,v);}
  for(int i=0;i<8;i+=2){
   __m256 a0=_mm256_loadu_ps(a+8*i),a1=_mm256_loadu_ps(a+8*(i+1));
   __m256 x0=_mm256_setzero_ps(),y0=x0,x1=x0,y1=x0;
#define MS(K,I) do { __m256 s0=_mm256_permute_ps(a0,I),s1=_mm256_permute_ps(a1,I); x0=_mm256_fmadd_ps(s0,d[K],x0); y0=_mm256_fmadd_ps(s0,e[K],y0); x1=_mm256_fmadd_ps(s1,d[K],x1); y1=_mm256_fmadd_ps(s1,e[K],y1); }while(0)
   if(MATCH8==1){MS(0,0);MS(1,85);MS(2,170);MS(3,255);}
   else {MS(0,0);MS(2,170);MS(1,85);MS(3,255);}
#undef MS
   _mm256_storeu_ps(c+8*i,_mm256_add_ps(x0,_mm256_permute2f128_ps(y0,y0,1)));
   _mm256_storeu_ps(c+8*(i+1),_mm256_add_ps(x1,_mm256_permute2f128_ps(y1,y1,1)));
  }
 }else{
  for(int i=0;i<8;i+=4){
   __m256 av[4],x[4],y[4];
   for(int r=0;r<4;r++){av[r]=_mm256_loadu_ps(a+8*(i+r));x[r]=_mm256_setzero_ps();y[r]=x[r];}
#define MT(K,I) do { __m256 u=_mm256_loadu_ps(b+8*(K)),v=_mm256_loadu_ps(b+8*((K)+4));__m256 d=match_d(u,v),e=match_e(u,v); for(int r=0;r<4;r++){__m256 sv=_mm256_permute_ps(av[r],I);x[r]=_mm256_fmadd_ps(sv,d,x[r]);y[r]=_mm256_fmadd_ps(sv,e,y[r]);} }while(0)
   if(MATCH8==3){MT(0,0);MT(1,85);MT(2,170);MT(3,255);}
   else {MT(0,0);MT(2,170);MT(1,85);MT(3,255);}
#undef MT
   for(int r=0;r<4;r++)_mm256_storeu_ps(c+8*(i+r),_mm256_add_ps(x[r],_mm256_permute2f128_ps(y[r],y[r],1)));
  }
 }
}

#ifndef DIAG_TILE
#define DIAG_TILE 0
#endif
/* Diagonal accumulators on the translation group (Z/2)^2.
   Within each 4-row group D_v[h,t] represents C[t,4*h+(t xor v)]. */
static inline __attribute__((always_inline)) void diag_store(__m256 d0,__m256 d1,__m256 d2,__m256 d3,float *c,int cs){
 __m256 a=_mm256_unpacklo_ps(d0,d1),b=_mm256_unpackhi_ps(d0,d1),e=_mm256_unpacklo_ps(d2,d3),f=_mm256_unpackhi_ps(d2,d3);
 __m256 t0=_mm256_shuffle_ps(a,e,0x44),t1=_mm256_shuffle_ps(a,e,0xee),t2=_mm256_shuffle_ps(b,f,0x44),t3=_mm256_shuffle_ps(b,f,0xee);
 _mm256_storeu_ps(c,t0);
 _mm256_storeu_ps(c+(size_t)cs,_mm256_permute_ps(t1,0xb1));
 _mm256_storeu_ps(c+(size_t)2*cs,_mm256_permute_ps(t2,0x4e));
 _mm256_storeu_ps(c+(size_t)3*cs,_mm256_permute_ps(t3,0x1b));
}
static inline __attribute__((always_inline)) void diag4(const float *a,const float *b,float *c,int bs,int cs,int k,int add){
__m256 d0_0=_mm256_setzero_ps();
__m256 d0_1=_mm256_setzero_ps();
__m256 d0_2=_mm256_setzero_ps();
__m256 d0_3=_mm256_setzero_ps();
for(int z=0;z<k;z++){
__m256 a0=_mm256_broadcast_ps((const __m128*)(a+(size_t)z*4+0));
__m256 b0=_mm256_loadu_ps(b+(size_t)z*bs);
d0_0=_mm256_fmadd_ps(a0,b0,d0_0);
b0=_mm256_permute_ps(b0,0xb1);
d0_1=_mm256_fmadd_ps(a0,b0,d0_1);
b0=_mm256_permute_ps(b0,0x4e);
d0_3=_mm256_fmadd_ps(a0,b0,d0_3);
b0=_mm256_permute_ps(b0,0xb1);
d0_2=_mm256_fmadd_ps(a0,b0,d0_2);
}
if(!add)diag_store(d0_0,d0_1,d0_2,d0_3,c+(size_t)0*cs,cs);else{
_Alignas(32) float tmp[32];diag_store(d0_0,d0_1,d0_2,d0_3,tmp,8);
for(int t=0;t<4;t++){float *p=c+(size_t)(0+t)*cs;_mm256_storeu_ps(p,_mm256_add_ps(_mm256_loadu_ps(p),_mm256_load_ps(tmp+8*t)));}}
}
static inline __attribute__((always_inline)) void diag8(const float *a,const float *b,float *c,int bs,int cs,int k,int add){
__m256 d0_0=_mm256_setzero_ps();
__m256 d0_1=_mm256_setzero_ps();
__m256 d0_2=_mm256_setzero_ps();
__m256 d0_3=_mm256_setzero_ps();
__m256 d1_0=_mm256_setzero_ps();
__m256 d1_1=_mm256_setzero_ps();
__m256 d1_2=_mm256_setzero_ps();
__m256 d1_3=_mm256_setzero_ps();
for(int z=0;z<k;z++){
__m256 a0=_mm256_broadcast_ps((const __m128*)(a+(size_t)z*8+0));
__m256 a1=_mm256_broadcast_ps((const __m128*)(a+(size_t)z*8+4));
__m256 b0=_mm256_loadu_ps(b+(size_t)z*bs);
d0_0=_mm256_fmadd_ps(a0,b0,d0_0);
d1_0=_mm256_fmadd_ps(a1,b0,d1_0);
b0=_mm256_permute_ps(b0,0xb1);
d0_1=_mm256_fmadd_ps(a0,b0,d0_1);
d1_1=_mm256_fmadd_ps(a1,b0,d1_1);
b0=_mm256_permute_ps(b0,0x4e);
d0_3=_mm256_fmadd_ps(a0,b0,d0_3);
d1_3=_mm256_fmadd_ps(a1,b0,d1_3);
b0=_mm256_permute_ps(b0,0xb1);
d0_2=_mm256_fmadd_ps(a0,b0,d0_2);
d1_2=_mm256_fmadd_ps(a1,b0,d1_2);
}
if(!add)diag_store(d0_0,d0_1,d0_2,d0_3,c+(size_t)0*cs,cs);else{
_Alignas(32) float tmp[32];diag_store(d0_0,d0_1,d0_2,d0_3,tmp,8);
for(int t=0;t<4;t++){float *p=c+(size_t)(0+t)*cs;_mm256_storeu_ps(p,_mm256_add_ps(_mm256_loadu_ps(p),_mm256_load_ps(tmp+8*t)));}}
if(!add)diag_store(d1_0,d1_1,d1_2,d1_3,c+(size_t)4*cs,cs);else{
_Alignas(32) float tmp[32];diag_store(d1_0,d1_1,d1_2,d1_3,tmp,8);
for(int t=0;t<4;t++){float *p=c+(size_t)(4+t)*cs;_mm256_storeu_ps(p,_mm256_add_ps(_mm256_loadu_ps(p),_mm256_load_ps(tmp+8*t)));}}
}
static inline __attribute__((always_inline)) void diag12(const float *a,const float *b,float *c,int bs,int cs,int k,int add){
__m256 d0_0=_mm256_setzero_ps();
__m256 d0_1=_mm256_setzero_ps();
__m256 d0_2=_mm256_setzero_ps();
__m256 d0_3=_mm256_setzero_ps();
__m256 d1_0=_mm256_setzero_ps();
__m256 d1_1=_mm256_setzero_ps();
__m256 d1_2=_mm256_setzero_ps();
__m256 d1_3=_mm256_setzero_ps();
__m256 d2_0=_mm256_setzero_ps();
__m256 d2_1=_mm256_setzero_ps();
__m256 d2_2=_mm256_setzero_ps();
__m256 d2_3=_mm256_setzero_ps();
for(int z=0;z<k;z++){
__m256 a0=_mm256_broadcast_ps((const __m128*)(a+(size_t)z*12+0));
__m256 a1=_mm256_broadcast_ps((const __m128*)(a+(size_t)z*12+4));
__m256 a2=_mm256_broadcast_ps((const __m128*)(a+(size_t)z*12+8));
__m256 b0=_mm256_loadu_ps(b+(size_t)z*bs);
d0_0=_mm256_fmadd_ps(a0,b0,d0_0);
d1_0=_mm256_fmadd_ps(a1,b0,d1_0);
d2_0=_mm256_fmadd_ps(a2,b0,d2_0);
b0=_mm256_permute_ps(b0,0xb1);
d0_1=_mm256_fmadd_ps(a0,b0,d0_1);
d1_1=_mm256_fmadd_ps(a1,b0,d1_1);
d2_1=_mm256_fmadd_ps(a2,b0,d2_1);
b0=_mm256_permute_ps(b0,0x4e);
d0_3=_mm256_fmadd_ps(a0,b0,d0_3);
d1_3=_mm256_fmadd_ps(a1,b0,d1_3);
d2_3=_mm256_fmadd_ps(a2,b0,d2_3);
b0=_mm256_permute_ps(b0,0xb1);
d0_2=_mm256_fmadd_ps(a0,b0,d0_2);
d1_2=_mm256_fmadd_ps(a1,b0,d1_2);
d2_2=_mm256_fmadd_ps(a2,b0,d2_2);
}
if(!add)diag_store(d0_0,d0_1,d0_2,d0_3,c+(size_t)0*cs,cs);else{
_Alignas(32) float tmp[32];diag_store(d0_0,d0_1,d0_2,d0_3,tmp,8);
for(int t=0;t<4;t++){float *p=c+(size_t)(0+t)*cs;_mm256_storeu_ps(p,_mm256_add_ps(_mm256_loadu_ps(p),_mm256_load_ps(tmp+8*t)));}}
if(!add)diag_store(d1_0,d1_1,d1_2,d1_3,c+(size_t)4*cs,cs);else{
_Alignas(32) float tmp[32];diag_store(d1_0,d1_1,d1_2,d1_3,tmp,8);
for(int t=0;t<4;t++){float *p=c+(size_t)(4+t)*cs;_mm256_storeu_ps(p,_mm256_add_ps(_mm256_loadu_ps(p),_mm256_load_ps(tmp+8*t)));}}
if(!add)diag_store(d2_0,d2_1,d2_2,d2_3,c+(size_t)8*cs,cs);else{
_Alignas(32) float tmp[32];diag_store(d2_0,d2_1,d2_2,d2_3,tmp,8);
for(int t=0;t<4;t++){float *p=c+(size_t)(8+t)*cs;_mm256_storeu_ps(p,_mm256_add_ps(_mm256_loadu_ps(p),_mm256_load_ps(tmp+8*t)));}}
}
static int diag_rect(const float *a,const float *b,float *c,int m,int n,int k){
 if(k<16||m<4||n<8)return 0;
 _Alignas(64) float ap[12*KC];
 int r=DIAG_TILE==1?8:DIAG_TILE==2?12:4;
 int i=0;
 for(;i+4<=m;){
   int h=(m-i>=r)?r:4;
   for(int kk=0;kk<k;kk+=KC){
     int nk=mn(KC,k-kk);
     for(int z=0;z<nk;z++)for(int t=0;t<h;t++)ap[(size_t)z*h+t]=a[(size_t)(i+t)*k+kk+z];
     for(int j=0;j+8<=n;j+=8){
       float *out=c+(size_t)i*n+j;const float *bb=b+(size_t)kk*n+j;
       if(h==12)diag12(ap,bb,out,n,n,nk,kk!=0);
       else if(h==8)diag8(ap,bb,out,n,n,nk,kk!=0);
       else diag4(ap,bb,out,n,n,nk,kk!=0);
     }
   }
   for(int j=n&~7;j<n;j++)for(int t=0;t<h;t++){float x=0;for(int z=0;z<k;z++)x+=a[(size_t)(i+t)*k+z]*b[(size_t)z*n+j];c[(size_t)(i+t)*n+j]=x;}
   i+=h;
 }
 if(i<m)base(a+(size_t)i*k,b,c+(size_t)i*n,m-i,n,k,k,n,n);
 return 1;
}

#ifndef PHASE_RECT
#define PHASE_RECT 0
#endif
/* Late reduction of contraction-lane classes for narrow B. */
static inline float phase_sum(__m256 x){
 __m128 y=_mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
 y=_mm_hadd_ps(y,y);y=_mm_hadd_ps(y,y);return _mm_cvtss_f32(y);
}
static void ph1(const float *a,const float *b,float *c,int m,int k){
const __m256i idx0=_mm256_setr_epi32(0,1,2,3,4,5,6,7);
for(int i=0;i<m;i++){
__m256 t0=_mm256_setzero_ps();
int z=0;for(;z+8<=k;z+=8){
__m256 av=_mm256_loadu_ps(a+(size_t)i*k+z);
t0=_mm256_fmadd_ps(_mm256_permutevar8x32_ps(av,idx0),_mm256_loadu_ps(b+(size_t)z*1+0),t0);
}
float x0=phase_sum(t0);
for(;z<k;z++){
x0+=a[(size_t)i*k+z]*b[(size_t)z*1+0];
}
c[(size_t)i*1+0]=x0;
}}
static void ph2(const float *a,const float *b,float *c,int m,int k){
const __m256i mask=_mm256_setr_epi32(-1,-1,-1,-1,0,0,0,0);
const __m256i idx0=_mm256_setr_epi32(0,0,1,1,2,2,3,3);
for(int i=0;i<m;i++){
__m256 t0=_mm256_setzero_ps();
int z=0;for(;z+4<=k;z+=4){
__m256 av=_mm256_maskload_ps(a+(size_t)i*k+z,mask);
t0=_mm256_fmadd_ps(_mm256_permutevar8x32_ps(av,idx0),_mm256_loadu_ps(b+(size_t)z*2+0),t0);
}
_Alignas(32) float tmp[8];
_mm256_store_ps(tmp+0,t0);
float x0=tmp[0]+tmp[2]+tmp[4]+tmp[6];
float x1=tmp[1]+tmp[3]+tmp[5]+tmp[7];
for(;z<k;z++){
x0+=a[(size_t)i*k+z]*b[(size_t)z*2+0];
x1+=a[(size_t)i*k+z]*b[(size_t)z*2+1];
}
c[(size_t)i*2+0]=x0;
c[(size_t)i*2+1]=x1;
}}
static void ph3(const float *a,const float *b,float *c,int m,int k){
const __m256i idx0=_mm256_setr_epi32(0,0,0,1,1,1,2,2);
const __m256i idx1=_mm256_setr_epi32(2,3,3,3,4,4,4,5);
const __m256i idx2=_mm256_setr_epi32(5,5,6,6,6,7,7,7);
for(int i=0;i<m;i++){
__m256 t0=_mm256_setzero_ps();
__m256 t1=_mm256_setzero_ps();
__m256 t2=_mm256_setzero_ps();
int z=0;for(;z+8<=k;z+=8){
__m256 av=_mm256_loadu_ps(a+(size_t)i*k+z);
t0=_mm256_fmadd_ps(_mm256_permutevar8x32_ps(av,idx0),_mm256_loadu_ps(b+(size_t)z*3+0),t0);
t1=_mm256_fmadd_ps(_mm256_permutevar8x32_ps(av,idx1),_mm256_loadu_ps(b+(size_t)z*3+8),t1);
t2=_mm256_fmadd_ps(_mm256_permutevar8x32_ps(av,idx2),_mm256_loadu_ps(b+(size_t)z*3+16),t2);
}
_Alignas(32) float tmp[24];
_mm256_store_ps(tmp+0,t0);
_mm256_store_ps(tmp+8,t1);
_mm256_store_ps(tmp+16,t2);
float x0=tmp[0]+tmp[3]+tmp[6]+tmp[9]+tmp[12]+tmp[15]+tmp[18]+tmp[21];
float x1=tmp[1]+tmp[4]+tmp[7]+tmp[10]+tmp[13]+tmp[16]+tmp[19]+tmp[22];
float x2=tmp[2]+tmp[5]+tmp[8]+tmp[11]+tmp[14]+tmp[17]+tmp[20]+tmp[23];
for(;z<k;z++){
x0+=a[(size_t)i*k+z]*b[(size_t)z*3+0];
x1+=a[(size_t)i*k+z]*b[(size_t)z*3+1];
x2+=a[(size_t)i*k+z]*b[(size_t)z*3+2];
}
c[(size_t)i*3+0]=x0;
c[(size_t)i*3+1]=x1;
c[(size_t)i*3+2]=x2;
}}
static void ph4(const float *a,const float *b,float *c,int m,int k){
const __m256i mask=_mm256_setr_epi32(-1,-1,0,0,0,0,0,0);
const __m256i idx0=_mm256_setr_epi32(0,0,0,0,1,1,1,1);
for(int i=0;i<m;i++){
__m256 t0=_mm256_setzero_ps();
int z=0;for(;z+2<=k;z+=2){
__m256 av=_mm256_maskload_ps(a+(size_t)i*k+z,mask);
t0=_mm256_fmadd_ps(_mm256_permutevar8x32_ps(av,idx0),_mm256_loadu_ps(b+(size_t)z*4+0),t0);
}
_Alignas(32) float tmp[8];
_mm256_store_ps(tmp+0,t0);
float x0=tmp[0]+tmp[4];
float x1=tmp[1]+tmp[5];
float x2=tmp[2]+tmp[6];
float x3=tmp[3]+tmp[7];
for(;z<k;z++){
x0+=a[(size_t)i*k+z]*b[(size_t)z*4+0];
x1+=a[(size_t)i*k+z]*b[(size_t)z*4+1];
x2+=a[(size_t)i*k+z]*b[(size_t)z*4+2];
x3+=a[(size_t)i*k+z]*b[(size_t)z*4+3];
}
c[(size_t)i*4+0]=x0;
c[(size_t)i*4+1]=x1;
c[(size_t)i*4+2]=x2;
c[(size_t)i*4+3]=x3;
}}
static void ph5(const float *a,const float *b,float *c,int m,int k){
const __m256i idx0=_mm256_setr_epi32(0,0,0,0,0,1,1,1);
const __m256i idx1=_mm256_setr_epi32(1,1,2,2,2,2,2,3);
const __m256i idx2=_mm256_setr_epi32(3,3,3,3,4,4,4,4);
const __m256i idx3=_mm256_setr_epi32(4,5,5,5,5,5,6,6);
const __m256i idx4=_mm256_setr_epi32(6,6,6,7,7,7,7,7);
for(int i=0;i<m;i++){
__m256 t0=_mm256_setzero_ps();
__m256 t1=_mm256_setzero_ps();
__m256 t2=_mm256_setzero_ps();
__m256 t3=_mm256_setzero_ps();
__m256 t4=_mm256_setzero_ps();
int z=0;for(;z+8<=k;z+=8){
__m256 av=_mm256_loadu_ps(a+(size_t)i*k+z);
t0=_mm256_fmadd_ps(_mm256_permutevar8x32_ps(av,idx0),_mm256_loadu_ps(b+(size_t)z*5+0),t0);
t1=_mm256_fmadd_ps(_mm256_permutevar8x32_ps(av,idx1),_mm256_loadu_ps(b+(size_t)z*5+8),t1);
t2=_mm256_fmadd_ps(_mm256_permutevar8x32_ps(av,idx2),_mm256_loadu_ps(b+(size_t)z*5+16),t2);
t3=_mm256_fmadd_ps(_mm256_permutevar8x32_ps(av,idx3),_mm256_loadu_ps(b+(size_t)z*5+24),t3);
t4=_mm256_fmadd_ps(_mm256_permutevar8x32_ps(av,idx4),_mm256_loadu_ps(b+(size_t)z*5+32),t4);
}
_Alignas(32) float tmp[40];
_mm256_store_ps(tmp+0,t0);
_mm256_store_ps(tmp+8,t1);
_mm256_store_ps(tmp+16,t2);
_mm256_store_ps(tmp+24,t3);
_mm256_store_ps(tmp+32,t4);
float x0=tmp[0]+tmp[5]+tmp[10]+tmp[15]+tmp[20]+tmp[25]+tmp[30]+tmp[35];
float x1=tmp[1]+tmp[6]+tmp[11]+tmp[16]+tmp[21]+tmp[26]+tmp[31]+tmp[36];
float x2=tmp[2]+tmp[7]+tmp[12]+tmp[17]+tmp[22]+tmp[27]+tmp[32]+tmp[37];
float x3=tmp[3]+tmp[8]+tmp[13]+tmp[18]+tmp[23]+tmp[28]+tmp[33]+tmp[38];
float x4=tmp[4]+tmp[9]+tmp[14]+tmp[19]+tmp[24]+tmp[29]+tmp[34]+tmp[39];
for(;z<k;z++){
x0+=a[(size_t)i*k+z]*b[(size_t)z*5+0];
x1+=a[(size_t)i*k+z]*b[(size_t)z*5+1];
x2+=a[(size_t)i*k+z]*b[(size_t)z*5+2];
x3+=a[(size_t)i*k+z]*b[(size_t)z*5+3];
x4+=a[(size_t)i*k+z]*b[(size_t)z*5+4];
}
c[(size_t)i*5+0]=x0;
c[(size_t)i*5+1]=x1;
c[(size_t)i*5+2]=x2;
c[(size_t)i*5+3]=x3;
c[(size_t)i*5+4]=x4;
}}
static void ph6(const float *a,const float *b,float *c,int m,int k){
const __m256i mask=_mm256_setr_epi32(-1,-1,-1,-1,0,0,0,0);
const __m256i idx0=_mm256_setr_epi32(0,0,0,0,0,0,1,1);
const __m256i idx1=_mm256_setr_epi32(1,1,1,1,2,2,2,2);
const __m256i idx2=_mm256_setr_epi32(2,2,3,3,3,3,3,3);
for(int i=0;i<m;i++){
__m256 t0=_mm256_setzero_ps();
__m256 t1=_mm256_setzero_ps();
__m256 t2=_mm256_setzero_ps();
int z=0;for(;z+4<=k;z+=4){
__m256 av=_mm256_maskload_ps(a+(size_t)i*k+z,mask);
t0=_mm256_fmadd_ps(_mm256_permutevar8x32_ps(av,idx0),_mm256_loadu_ps(b+(size_t)z*6+0),t0);
t1=_mm256_fmadd_ps(_mm256_permutevar8x32_ps(av,idx1),_mm256_loadu_ps(b+(size_t)z*6+8),t1);
t2=_mm256_fmadd_ps(_mm256_permutevar8x32_ps(av,idx2),_mm256_loadu_ps(b+(size_t)z*6+16),t2);
}
_Alignas(32) float tmp[24];
_mm256_store_ps(tmp+0,t0);
_mm256_store_ps(tmp+8,t1);
_mm256_store_ps(tmp+16,t2);
float x0=tmp[0]+tmp[6]+tmp[12]+tmp[18];
float x1=tmp[1]+tmp[7]+tmp[13]+tmp[19];
float x2=tmp[2]+tmp[8]+tmp[14]+tmp[20];
float x3=tmp[3]+tmp[9]+tmp[15]+tmp[21];
float x4=tmp[4]+tmp[10]+tmp[16]+tmp[22];
float x5=tmp[5]+tmp[11]+tmp[17]+tmp[23];
for(;z<k;z++){
x0+=a[(size_t)i*k+z]*b[(size_t)z*6+0];
x1+=a[(size_t)i*k+z]*b[(size_t)z*6+1];
x2+=a[(size_t)i*k+z]*b[(size_t)z*6+2];
x3+=a[(size_t)i*k+z]*b[(size_t)z*6+3];
x4+=a[(size_t)i*k+z]*b[(size_t)z*6+4];
x5+=a[(size_t)i*k+z]*b[(size_t)z*6+5];
}
c[(size_t)i*6+0]=x0;
c[(size_t)i*6+1]=x1;
c[(size_t)i*6+2]=x2;
c[(size_t)i*6+3]=x3;
c[(size_t)i*6+4]=x4;
c[(size_t)i*6+5]=x5;
}}
static void ph7(const float *a,const float *b,float *c,int m,int k){
const __m256i idx0=_mm256_setr_epi32(0,0,0,0,0,0,0,1);
const __m256i idx1=_mm256_setr_epi32(1,1,1,1,1,1,2,2);
const __m256i idx2=_mm256_setr_epi32(2,2,2,2,2,3,3,3);
const __m256i idx3=_mm256_setr_epi32(3,3,3,3,4,4,4,4);
const __m256i idx4=_mm256_setr_epi32(4,4,4,5,5,5,5,5);
const __m256i idx5=_mm256_setr_epi32(5,5,6,6,6,6,6,6);
const __m256i idx6=_mm256_setr_epi32(6,7,7,7,7,7,7,7);
for(int i=0;i<m;i++){
__m256 t0=_mm256_setzero_ps();
__m256 t1=_mm256_setzero_ps();
__m256 t2=_mm256_setzero_ps();
__m256 t3=_mm256_setzero_ps();
__m256 t4=_mm256_setzero_ps();
__m256 t5=_mm256_setzero_ps();
__m256 t6=_mm256_setzero_ps();
int z=0;for(;z+8<=k;z+=8){
__m256 av=_mm256_loadu_ps(a+(size_t)i*k+z);
t0=_mm256_fmadd_ps(_mm256_permutevar8x32_ps(av,idx0),_mm256_loadu_ps(b+(size_t)z*7+0),t0);
t1=_mm256_fmadd_ps(_mm256_permutevar8x32_ps(av,idx1),_mm256_loadu_ps(b+(size_t)z*7+8),t1);
t2=_mm256_fmadd_ps(_mm256_permutevar8x32_ps(av,idx2),_mm256_loadu_ps(b+(size_t)z*7+16),t2);
t3=_mm256_fmadd_ps(_mm256_permutevar8x32_ps(av,idx3),_mm256_loadu_ps(b+(size_t)z*7+24),t3);
t4=_mm256_fmadd_ps(_mm256_permutevar8x32_ps(av,idx4),_mm256_loadu_ps(b+(size_t)z*7+32),t4);
t5=_mm256_fmadd_ps(_mm256_permutevar8x32_ps(av,idx5),_mm256_loadu_ps(b+(size_t)z*7+40),t5);
t6=_mm256_fmadd_ps(_mm256_permutevar8x32_ps(av,idx6),_mm256_loadu_ps(b+(size_t)z*7+48),t6);
}
_Alignas(32) float tmp[56];
_mm256_store_ps(tmp+0,t0);
_mm256_store_ps(tmp+8,t1);
_mm256_store_ps(tmp+16,t2);
_mm256_store_ps(tmp+24,t3);
_mm256_store_ps(tmp+32,t4);
_mm256_store_ps(tmp+40,t5);
_mm256_store_ps(tmp+48,t6);
float x0=tmp[0]+tmp[7]+tmp[14]+tmp[21]+tmp[28]+tmp[35]+tmp[42]+tmp[49];
float x1=tmp[1]+tmp[8]+tmp[15]+tmp[22]+tmp[29]+tmp[36]+tmp[43]+tmp[50];
float x2=tmp[2]+tmp[9]+tmp[16]+tmp[23]+tmp[30]+tmp[37]+tmp[44]+tmp[51];
float x3=tmp[3]+tmp[10]+tmp[17]+tmp[24]+tmp[31]+tmp[38]+tmp[45]+tmp[52];
float x4=tmp[4]+tmp[11]+tmp[18]+tmp[25]+tmp[32]+tmp[39]+tmp[46]+tmp[53];
float x5=tmp[5]+tmp[12]+tmp[19]+tmp[26]+tmp[33]+tmp[40]+tmp[47]+tmp[54];
float x6=tmp[6]+tmp[13]+tmp[20]+tmp[27]+tmp[34]+tmp[41]+tmp[48]+tmp[55];
for(;z<k;z++){
x0+=a[(size_t)i*k+z]*b[(size_t)z*7+0];
x1+=a[(size_t)i*k+z]*b[(size_t)z*7+1];
x2+=a[(size_t)i*k+z]*b[(size_t)z*7+2];
x3+=a[(size_t)i*k+z]*b[(size_t)z*7+3];
x4+=a[(size_t)i*k+z]*b[(size_t)z*7+4];
x5+=a[(size_t)i*k+z]*b[(size_t)z*7+5];
x6+=a[(size_t)i*k+z]*b[(size_t)z*7+6];
}
c[(size_t)i*7+0]=x0;
c[(size_t)i*7+1]=x1;
c[(size_t)i*7+2]=x2;
c[(size_t)i*7+3]=x3;
c[(size_t)i*7+4]=x4;
c[(size_t)i*7+5]=x5;
c[(size_t)i*7+6]=x6;
}}
static int phase_rect(const float *a,const float *b,float *c,int m,int n,int k){
 if(k<16)return 0;
 if(n==8){int i=0;for(;i+8<=m;i+=8)uk8_8(a+(size_t)i*k,b,c+(size_t)i*n,k,n,n,k,0);
  for(;i<m;i++)uk1_8(a+(size_t)i*k,b,c+(size_t)i*n,k,n,n,k,0);return 1;}
 if(PHASE_RECT==1)return 0;
 switch(n){case 1:ph1(a,b,c,m,k);return 1;case 2:ph2(a,b,c,m,k);return 1;case 3:ph3(a,b,c,m,k);return 1;case 4:ph4(a,b,c,m,k);return 1;case 5:ph5(a,b,c,m,k);return 1;case 6:ph6(a,b,c,m,k);return 1;case 7:ph7(a,b,c,m,k);return 1;default:return 0;}
}

#ifndef RECT_PORTFOLIO
#define RECT_PORTFOLIO 0
#endif
/* Exact strip cover with adaptive panel retention. No reads beyond tails. */
static inline __attribute__((always_inline)) void rp3_32(const float *a,const float *b,float *c,int as,int bs,int cs,int k,int add){
__m256 t0_0=add?_mm256_loadu_ps(c+(size_t)0*cs+0):_mm256_setzero_ps();
__m256 t0_1=add?_mm256_loadu_ps(c+(size_t)0*cs+8):_mm256_setzero_ps();
__m256 t0_2=add?_mm256_loadu_ps(c+(size_t)0*cs+16):_mm256_setzero_ps();
__m256 t0_3=add?_mm256_loadu_ps(c+(size_t)0*cs+24):_mm256_setzero_ps();
__m256 t1_0=add?_mm256_loadu_ps(c+(size_t)1*cs+0):_mm256_setzero_ps();
__m256 t1_1=add?_mm256_loadu_ps(c+(size_t)1*cs+8):_mm256_setzero_ps();
__m256 t1_2=add?_mm256_loadu_ps(c+(size_t)1*cs+16):_mm256_setzero_ps();
__m256 t1_3=add?_mm256_loadu_ps(c+(size_t)1*cs+24):_mm256_setzero_ps();
__m256 t2_0=add?_mm256_loadu_ps(c+(size_t)2*cs+0):_mm256_setzero_ps();
__m256 t2_1=add?_mm256_loadu_ps(c+(size_t)2*cs+8):_mm256_setzero_ps();
__m256 t2_2=add?_mm256_loadu_ps(c+(size_t)2*cs+16):_mm256_setzero_ps();
__m256 t2_3=add?_mm256_loadu_ps(c+(size_t)2*cs+24):_mm256_setzero_ps();
#pragma GCC unroll 2
for(int z=0;z<k;z++){
__m256 a0=_mm256_broadcast_ss(a+(size_t)0*as+z);
__m256 a1=_mm256_broadcast_ss(a+(size_t)1*as+z);
__m256 a2=_mm256_broadcast_ss(a+(size_t)2*as+z);
{__m256 b0=_mm256_loadu_ps(b+(size_t)z*bs+0);
t0_0=_mm256_fmadd_ps(a0,b0,t0_0);
t1_0=_mm256_fmadd_ps(a1,b0,t1_0);
t2_0=_mm256_fmadd_ps(a2,b0,t2_0);
}
{__m256 b0=_mm256_loadu_ps(b+(size_t)z*bs+8);
t0_1=_mm256_fmadd_ps(a0,b0,t0_1);
t1_1=_mm256_fmadd_ps(a1,b0,t1_1);
t2_1=_mm256_fmadd_ps(a2,b0,t2_1);
}
{__m256 b0=_mm256_loadu_ps(b+(size_t)z*bs+16);
t0_2=_mm256_fmadd_ps(a0,b0,t0_2);
t1_2=_mm256_fmadd_ps(a1,b0,t1_2);
t2_2=_mm256_fmadd_ps(a2,b0,t2_2);
}
{__m256 b0=_mm256_loadu_ps(b+(size_t)z*bs+24);
t0_3=_mm256_fmadd_ps(a0,b0,t0_3);
t1_3=_mm256_fmadd_ps(a1,b0,t1_3);
t2_3=_mm256_fmadd_ps(a2,b0,t2_3);
}
}
_mm256_storeu_ps(c+(size_t)0*cs+0,t0_0);
_mm256_storeu_ps(c+(size_t)0*cs+8,t0_1);
_mm256_storeu_ps(c+(size_t)0*cs+16,t0_2);
_mm256_storeu_ps(c+(size_t)0*cs+24,t0_3);
_mm256_storeu_ps(c+(size_t)1*cs+0,t1_0);
_mm256_storeu_ps(c+(size_t)1*cs+8,t1_1);
_mm256_storeu_ps(c+(size_t)1*cs+16,t1_2);
_mm256_storeu_ps(c+(size_t)1*cs+24,t1_3);
_mm256_storeu_ps(c+(size_t)2*cs+0,t2_0);
_mm256_storeu_ps(c+(size_t)2*cs+8,t2_1);
_mm256_storeu_ps(c+(size_t)2*cs+16,t2_2);
_mm256_storeu_ps(c+(size_t)2*cs+24,t2_3);
}
static inline __attribute__((always_inline)) void rp4_24(const float *a,const float *b,float *c,int as,int bs,int cs,int k,int add){
__m256 t0_0=add?_mm256_loadu_ps(c+(size_t)0*cs+0):_mm256_setzero_ps();
__m256 t0_1=add?_mm256_loadu_ps(c+(size_t)0*cs+8):_mm256_setzero_ps();
__m256 t0_2=add?_mm256_loadu_ps(c+(size_t)0*cs+16):_mm256_setzero_ps();
__m256 t1_0=add?_mm256_loadu_ps(c+(size_t)1*cs+0):_mm256_setzero_ps();
__m256 t1_1=add?_mm256_loadu_ps(c+(size_t)1*cs+8):_mm256_setzero_ps();
__m256 t1_2=add?_mm256_loadu_ps(c+(size_t)1*cs+16):_mm256_setzero_ps();
__m256 t2_0=add?_mm256_loadu_ps(c+(size_t)2*cs+0):_mm256_setzero_ps();
__m256 t2_1=add?_mm256_loadu_ps(c+(size_t)2*cs+8):_mm256_setzero_ps();
__m256 t2_2=add?_mm256_loadu_ps(c+(size_t)2*cs+16):_mm256_setzero_ps();
__m256 t3_0=add?_mm256_loadu_ps(c+(size_t)3*cs+0):_mm256_setzero_ps();
__m256 t3_1=add?_mm256_loadu_ps(c+(size_t)3*cs+8):_mm256_setzero_ps();
__m256 t3_2=add?_mm256_loadu_ps(c+(size_t)3*cs+16):_mm256_setzero_ps();
#pragma GCC unroll 2
for(int z=0;z<k;z++){
__m256 b0=_mm256_loadu_ps(b+(size_t)z*bs+0);
__m256 b1=_mm256_loadu_ps(b+(size_t)z*bs+8);
__m256 b2=_mm256_loadu_ps(b+(size_t)z*bs+16);
{__m256 a0=_mm256_broadcast_ss(a+(size_t)0*as+z);
t0_0=_mm256_fmadd_ps(a0,b0,t0_0);
t0_1=_mm256_fmadd_ps(a0,b1,t0_1);
t0_2=_mm256_fmadd_ps(a0,b2,t0_2);
}
{__m256 a0=_mm256_broadcast_ss(a+(size_t)1*as+z);
t1_0=_mm256_fmadd_ps(a0,b0,t1_0);
t1_1=_mm256_fmadd_ps(a0,b1,t1_1);
t1_2=_mm256_fmadd_ps(a0,b2,t1_2);
}
{__m256 a0=_mm256_broadcast_ss(a+(size_t)2*as+z);
t2_0=_mm256_fmadd_ps(a0,b0,t2_0);
t2_1=_mm256_fmadd_ps(a0,b1,t2_1);
t2_2=_mm256_fmadd_ps(a0,b2,t2_2);
}
{__m256 a0=_mm256_broadcast_ss(a+(size_t)3*as+z);
t3_0=_mm256_fmadd_ps(a0,b0,t3_0);
t3_1=_mm256_fmadd_ps(a0,b1,t3_1);
t3_2=_mm256_fmadd_ps(a0,b2,t3_2);
}
}
_mm256_storeu_ps(c+(size_t)0*cs+0,t0_0);
_mm256_storeu_ps(c+(size_t)0*cs+8,t0_1);
_mm256_storeu_ps(c+(size_t)0*cs+16,t0_2);
_mm256_storeu_ps(c+(size_t)1*cs+0,t1_0);
_mm256_storeu_ps(c+(size_t)1*cs+8,t1_1);
_mm256_storeu_ps(c+(size_t)1*cs+16,t1_2);
_mm256_storeu_ps(c+(size_t)2*cs+0,t2_0);
_mm256_storeu_ps(c+(size_t)2*cs+8,t2_1);
_mm256_storeu_ps(c+(size_t)2*cs+16,t2_2);
_mm256_storeu_ps(c+(size_t)3*cs+0,t3_0);
_mm256_storeu_ps(c+(size_t)3*cs+8,t3_1);
_mm256_storeu_ps(c+(size_t)3*cs+16,t3_2);
}
static inline __attribute__((always_inline)) void rp1_32(const float *a,const float *b,float *c,int as,int bs,int cs,int k,int add){
__m256 t0_0=add?_mm256_loadu_ps(c+(size_t)0*cs+0):_mm256_setzero_ps();
__m256 t0_1=add?_mm256_loadu_ps(c+(size_t)0*cs+8):_mm256_setzero_ps();
__m256 t0_2=add?_mm256_loadu_ps(c+(size_t)0*cs+16):_mm256_setzero_ps();
__m256 t0_3=add?_mm256_loadu_ps(c+(size_t)0*cs+24):_mm256_setzero_ps();
#pragma GCC unroll 2
for(int z=0;z<k;z++){
__m256 a0=_mm256_broadcast_ss(a+(size_t)0*as+z);
{__m256 b0=_mm256_loadu_ps(b+(size_t)z*bs+0);
t0_0=_mm256_fmadd_ps(a0,b0,t0_0);
}
{__m256 b0=_mm256_loadu_ps(b+(size_t)z*bs+8);
t0_1=_mm256_fmadd_ps(a0,b0,t0_1);
}
{__m256 b0=_mm256_loadu_ps(b+(size_t)z*bs+16);
t0_2=_mm256_fmadd_ps(a0,b0,t0_2);
}
{__m256 b0=_mm256_loadu_ps(b+(size_t)z*bs+24);
t0_3=_mm256_fmadd_ps(a0,b0,t0_3);
}
}
_mm256_storeu_ps(c+(size_t)0*cs+0,t0_0);
_mm256_storeu_ps(c+(size_t)0*cs+8,t0_1);
_mm256_storeu_ps(c+(size_t)0*cs+16,t0_2);
_mm256_storeu_ps(c+(size_t)0*cs+24,t0_3);
}
static inline __attribute__((always_inline)) void rp1_24(const float *a,const float *b,float *c,int as,int bs,int cs,int k,int add){
__m256 t0_0=add?_mm256_loadu_ps(c+(size_t)0*cs+0):_mm256_setzero_ps();
__m256 t0_1=add?_mm256_loadu_ps(c+(size_t)0*cs+8):_mm256_setzero_ps();
__m256 t0_2=add?_mm256_loadu_ps(c+(size_t)0*cs+16):_mm256_setzero_ps();
#pragma GCC unroll 2
for(int z=0;z<k;z++){
__m256 a0=_mm256_broadcast_ss(a+(size_t)0*as+z);
{__m256 b0=_mm256_loadu_ps(b+(size_t)z*bs+0);
t0_0=_mm256_fmadd_ps(a0,b0,t0_0);
}
{__m256 b0=_mm256_loadu_ps(b+(size_t)z*bs+8);
t0_1=_mm256_fmadd_ps(a0,b0,t0_1);
}
{__m256 b0=_mm256_loadu_ps(b+(size_t)z*bs+16);
t0_2=_mm256_fmadd_ps(a0,b0,t0_2);
}
}
_mm256_storeu_ps(c+(size_t)0*cs+0,t0_0);
_mm256_storeu_ps(c+(size_t)0*cs+8,t0_1);
_mm256_storeu_ps(c+(size_t)0*cs+16,t0_2);
}
static inline __attribute__((always_inline)) void rp1_16(const float *a,const float *b,float *c,int as,int bs,int cs,int k,int add){
__m256 t0_0=add?_mm256_loadu_ps(c+(size_t)0*cs+0):_mm256_setzero_ps();
__m256 t0_1=add?_mm256_loadu_ps(c+(size_t)0*cs+8):_mm256_setzero_ps();
#pragma GCC unroll 2
for(int z=0;z<k;z++){
__m256 a0=_mm256_broadcast_ss(a+(size_t)0*as+z);
{__m256 b0=_mm256_loadu_ps(b+(size_t)z*bs+0);
t0_0=_mm256_fmadd_ps(a0,b0,t0_0);
}
{__m256 b0=_mm256_loadu_ps(b+(size_t)z*bs+8);
t0_1=_mm256_fmadd_ps(a0,b0,t0_1);
}
}
_mm256_storeu_ps(c+(size_t)0*cs+0,t0_0);
_mm256_storeu_ps(c+(size_t)0*cs+8,t0_1);
}
static inline void rp_tail(const float *a,const float *b,float *c,int m,int n,int k,int as,int bs,int cs){
 __m256i mask=_mm256_cmpgt_epi32(_mm256_set1_epi32(n),_mm256_setr_epi32(0,1,2,3,4,5,6,7));
 int i=0;
 for(;i+4<=m;i+=4){
  __m256 t0=_mm256_setzero_ps(),t1=t0,t2=t0,t3=t0;
  for(int z=0;z<k;z++){
   __m256 v=_mm256_maskload_ps(b+(size_t)z*bs,mask);
   t0=_mm256_fmadd_ps(_mm256_broadcast_ss(a+(size_t)i*as+z),v,t0);
   t1=_mm256_fmadd_ps(_mm256_broadcast_ss(a+(size_t)(i+1)*as+z),v,t1);
   t2=_mm256_fmadd_ps(_mm256_broadcast_ss(a+(size_t)(i+2)*as+z),v,t2);
   t3=_mm256_fmadd_ps(_mm256_broadcast_ss(a+(size_t)(i+3)*as+z),v,t3);
  }
  _mm256_maskstore_ps(c+(size_t)i*cs,mask,t0);
  _mm256_maskstore_ps(c+(size_t)(i+1)*cs,mask,t1);
  _mm256_maskstore_ps(c+(size_t)(i+2)*cs,mask,t2);
  _mm256_maskstore_ps(c+(size_t)(i+3)*cs,mask,t3);
 }
 for(;i<m;i++){
  __m256 t=_mm256_setzero_ps();
  for(int z=0;z<k;z++)t=_mm256_fmadd_ps(_mm256_broadcast_ss(a+(size_t)i*as+z),_mm256_maskload_ps(b+(size_t)z*bs,mask),t);
  _mm256_maskstore_ps(c+(size_t)i*cs,mask,t);
 }
}
static inline void rp_panel(const float *a,const float *b,float *c,int m,int w,int k,int as,int bs,int cs,int add){
 int i=0;
#define RUN(R,F) for(;i+(R)<=m;i+=(R))F(a+(size_t)i*as,b,c+(size_t)i*cs,as,bs,cs,k,add)
 if(w==32){RUN(3,rp3_32);RUN(1,rp1_32);}
 else if(w==24){RUN(4,rp4_24);RUN(1,rp1_24);}
 else if(w==16){RUN(6,uk6_16);RUN(4,uk4_16);RUN(1,rp1_16);}
 else {RUN(8,uk8_8);RUN(1,uk1_8);}
#undef RUN
}
static int rect_portfolio(const float *a,const float *b,float *c,int m,int n,int k){
 if(m==n&&n==k)return 0;
 if(n<=8 && phase_rect(a,b,c,m,n,k))return 1;
 if(k<=0)return 0;
 if(n<8){rp_tail(a,b,c,m,n,k,k,n,n);return 1;}
 int pack=RECT_PORTFOLIO==2||(RECT_PORTFOLIO==3&&k>=96&&m>=24&&n>=24);
 _Alignas(64) float bp[KC*32];
 int j=0;
 for(;j+8<=n;){
  int rem=n-j,w=rem>=32?32:rem>=24?24:rem>=16?16:8;
  if(!pack)rp_panel(a,b+j,c+j,m,w,k,k,n,n,0);
  else for(int kk=0;kk<k;kk+=KC){
   int nk=mn(KC,k-kk);
   for(int z=0;z<nk;z++)memcpy(bp+(size_t)z*w,b+(size_t)(kk+z)*n+j,(size_t)w*sizeof(float));
   rp_panel(a+kk,bp,c+j,m,w,nk,k,w,n,kk!=0);
  }
  j+=w;
 }
 if(j<n)rp_tail(a,b+j,c+j,m,n-j,k,k,n,n);
 return 1;
}

#ifndef RETAIN8
#define RETAIN8 0
#endif
#if RETAIN8
#include "retain8_generated.h"
#endif
#ifndef STITCH64
#define STITCH64 0
#endif
#if STITCH64
#include "stitch64_generated.h"
#endif

#ifndef RANK48
#define RANK48 0
#endif
#if RANK48
/* Mathematical coefficients of published rank-48 identities:
   Dumas et al., arXiv:2609.12027, accurate_261, PLinOpt d327daa9454dbfb103cd9de816c9d9cca3808442.
   Independent C evaluator of the tensor, not upstream source code. */
static const short r48_u[48][16]={{1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0},
{0,0,0,0,0,0,0,0,0,0,0,0,2,2,0,0},
{1,0,-1,0,-1,0,1,0,-1,0,1,0,1,0,-1,0},
{0,0,0,0,0,0,0,0,2,0,2,0,0,0,0,0},
{0,0,0,0,2,2,0,0,0,0,0,0,0,0,0,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,2},
{0,0,2,-2,0,0,0,0,0,0,0,0,0,0,0,0},
{0,0,0,0,2,0,2,0,0,0,0,0,0,0,0,0},
{2,0,-2,0,0,0,0,0,0,0,0,0,0,0,0,0},
{1,-1,0,0,1,-1,0,0,-1,1,0,0,-1,1,0,0},
{0,0,2,2,0,0,0,0,0,0,0,0,0,0,0,0},
{0,0,0,0,0,0,0,0,2,-2,0,0,0,0,0,0},
{0,0,0,0,2,-2,0,0,0,0,0,0,0,0,0,0},
{1,0,1,0,-1,0,-1,0,1,0,1,0,-1,0,-1,0},
{0,0,0,0,0,0,0,0,2,0,-2,0,0,0,0,0},
{1,0,-1,0,1,0,-1,0,1,0,-1,0,1,0,-1,0},
{0,0,1,-1,0,0,-1,1,0,0,1,-1,0,0,-1,1},
{0,1,0,-1,0,-1,0,1,0,-1,0,1,0,1,0,-1},
{1,1,0,0,1,1,0,0,1,1,0,0,1,1,0,0},
{0,1,0,-1,0,1,0,-1,0,-1,0,1,0,-1,0,1},
{0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1},
{1,1,0,0,-1,-1,0,0,-1,-1,0,0,1,1,0,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,2,0,-2},
{0,0,0,0,0,0,0,0,0,0,2,-2,0,0,0,0},
{0,0,0,0,0,2,0,2,0,0,0,0,0,0,0,0},
{0,2,0,-2,0,0,0,0,0,0,0,0,0,0,0,0},
{0,0,1,1,0,0,-1,-1,0,0,1,1,0,0,-1,-1},
{0,0,0,0,0,0,0,0,0,0,0,0,0,2,0,2},
{0,1,0,1,0,1,0,1,0,-1,0,-1,0,-1,0,-1},
{0,0,1,-1,0,0,1,-1,0,0,-1,1,0,0,-1,1},
{1,-1,0,0,-1,1,0,0,-1,1,0,0,1,-1,0,0},
{0,1,0,-1,-1,1,0,0,1,-1,0,0,0,-1,0,1},
{1,0,-1,0,1,1,0,0,1,0,-1,0,1,1,0,0},
{0,1,-1,-2,0,0,0,0,0,-1,-1,0,0,0,0,0},
{1,0,0,-1,0,0,0,0,0,0,0,0,1,2,0,1},
{0,1,0,-1,1,-1,0,0,1,-1,0,0,0,1,0,-1},
{0,1,1,0,0,0,0,0,2,-1,1,0,0,0,0,0},
{0,0,0,0,0,1,1,0,0,0,0,0,0,-1,1,2},
{1,0,-1,0,-1,-1,0,0,-1,0,1,0,1,1,0,0},
{0,0,1,-1,0,1,0,1,0,0,1,-1,0,1,0,1},
{0,0,0,0,2,-1,1,0,0,0,0,0,0,1,1,0},
{0,0,1,1,-1,0,-1,0,1,0,1,0,0,0,-1,-1},
{0,0,1,-1,0,-1,0,-1,0,0,-1,1,0,1,0,1},
{0,0,0,0,1,0,0,-1,1,0,-2,1,0,0,0,0},
{0,0,1,1,1,0,1,0,1,0,1,0,0,0,1,1},
{1,0,-2,1,0,0,0,0,0,0,0,0,1,0,0,-1},
{0,0,0,0,1,2,0,1,1,0,0,-1,0,0,0,0},
{0,1,0,1,0,-1,0,-1,0,1,0,1,0,-1,0,-1}};
static const short r48_v[48][16]={{0,0,0,2,0,0,0,-2,0,0,0,2,0,0,0,-2},
{2,-2,-2,-2,0,0,0,0,0,0,0,0,0,0,0,0},
{0,0,0,0,0,0,0,0,4,0,0,0,0,0,0,0},
{1,-1,1,1,1,-1,1,1,1,-1,1,1,1,-1,1,1},
{1,1,1,-1,1,1,1,-1,-1,-1,-1,1,-1,-1,-1,1},
{0,0,0,0,0,0,0,0,2,-2,-2,-2,0,0,0,0},
{1,1,-1,1,-1,-1,1,-1,1,1,-1,1,-1,-1,1,-1},
{0,0,0,0,0,0,0,0,2,2,2,-2,0,0,0,0},
{2,2,-2,2,0,0,0,0,0,0,0,0,0,0,0,0},
{0,0,4,0,0,0,0,0,0,0,0,0,0,0,0,0},
{1,1,-1,1,1,1,-1,1,1,1,-1,1,1,1,-1,1},
{0,0,0,0,2,-2,2,2,0,0,0,0,0,0,0,0},
{1,1,1,-1,-1,-1,-1,1,-1,-1,-1,1,1,1,1,-1},
{0,4,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
{1,-1,1,1,1,-1,1,1,-1,1,-1,-1,-1,1,-1,-1},
{0,0,0,2,0,0,0,-2,0,0,0,-2,0,0,0,2},
{0,2,0,0,0,-2,0,0,0,-2,0,0,0,2,0,0},
{0,0,0,0,0,0,0,0,0,0,0,0,4,0,0,0},
{0,0,0,0,0,0,0,4,0,0,0,0,0,0,0,0},
{0,0,2,0,0,0,2,0,0,0,-2,0,0,0,-2,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,4},
{2,0,0,0,2,0,0,0,2,0,0,0,2,0,0,0},
{1,-1,-1,-1,-1,1,1,1,-1,1,1,1,1,-1,-1,-1},
{0,0,0,0,0,0,0,0,0,0,0,0,2,-2,2,2},
{0,0,0,0,0,0,0,0,0,0,0,0,2,2,2,-2},
{0,0,0,0,2,2,-2,2,0,0,0,0,0,0,0,0},
{0,2,0,0,0,2,0,0,0,-2,0,0,0,-2,0,0},
{1,-1,-1,-1,-1,1,1,1,1,-1,-1,-1,-1,1,1,1},
{0,0,2,0,0,0,2,0,0,0,2,0,0,0,2,0},
{0,0,0,0,0,0,0,0,0,0,4,0,0,0,0,0},
{2,0,0,0,-2,0,0,0,2,0,0,0,-2,0,0,0},
{1,0,-3,0,-1,0,-1,0,1,0,1,0,1,0,1,0},
{1,0,0,-1,1,0,0,3,-1,0,0,1,1,0,0,-1},
{1,0,-1,0,1,2,-1,2,1,0,-1,0,1,0,-1,0},
{1,-2,-2,-1,-1,0,0,1,1,0,0,-1,-1,0,0,1},
{1,0,-1,0,-1,0,1,0,1,0,-1,0,-3,0,-1,0},
{1,0,1,0,1,-2,1,2,1,0,1,0,1,0,1,0},
{0,1,0,1,0,-1,0,-1,2,-1,-2,-1,0,1,0,1},
{1,0,0,1,1,0,0,1,3,0,0,-1,1,0,0,1},
{0,1,1,0,0,-3,1,0,0,-1,-1,0,0,1,1,0},
{0,1,0,-1,0,-1,0,1,-2,-1,-2,1,0,1,0,-1},
{0,3,0,1,0,1,0,-1,0,-1,0,1,0,-1,0,1},
{0,1,-1,0,0,1,-1,0,0,-1,-3,0,0,1,-1,0},
{0,1,-1,0,0,1,-1,0,0,-1,1,0,2,-1,1,2},
{0,1,0,1,0,-1,0,-1,0,1,0,1,0,1,0,-3},
{1,2,-2,1,-1,0,0,-1,1,0,0,1,-1,0,0,-1},
{0,1,1,0,0,1,1,0,0,-1,-1,0,-2,-1,-1,2},
{0,0,0,0,0,4,0,0,0,0,0,0,0,0,0,0}};
static const short r48_w[16][48]={{0,-1,0,0,0,0,0,0,1,1,0,-1,0,0,0,0,0,0,-1,0,0,1,0,0,0,1,0,0,0,0,1,-1,1,-1,1,1,1,0,-1,0,0,0,0,0,0,-1,0,0},
{-1,0,0,1,0,0,1,0,0,0,1,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,0,0,0,0,1,-1,0,-1,0,0,-1,0,-1,-1,0,1,1,0,1},
{0,0,0,0,0,0,-1,0,0,1,0,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,-1,0,1,1,0,1,-1,0,1,-1,1,1,0,0,-1,0,0,-1,0,0,-1,0,1},
{1,1,0,-1,0,0,0,0,1,0,1,0,0,-1,0,0,0,0,1,0,0,-1,0,0,0,0,0,0,0,0,0,0,-1,1,-1,0,1,0,1,0,0,1,0,0,-1,-1,0,0},
{0,0,1,0,1,0,0,0,0,0,0,0,1,0,-1,1,0,1,0,-1,0,0,-1,0,0,0,0,0,0,0,0,-1,1,0,0,1,0,1,-1,0,-1,0,0,-1,0,0,-1,0},
{0,0,0,0,0,1,0,1,0,0,0,0,0,0,0,0,1,0,0,0,1,0,0,1,1,0,1,0,0,-1,0,0,0,0,0,0,0,-1,0,-1,1,-1,-1,1,1,0,1,0},
{0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,-1,-1,0,1,0,0,1,-1,1,0,0,0,0,1,0,1,0,0,0,-1,0,-1,0,1,-1,0,1,-1,0,0,1,0},
{0,0,1,0,-1,1,0,-1,0,0,0,0,0,0,-1,1,0,0,0,0,1,0,0,0,0,0,1,0,0,0,0,0,1,0,0,0,0,-1,-1,0,-1,-1,0,-1,1,0,1,0},
{0,0,0,0,-1,0,0,0,0,0,0,-1,0,0,1,0,0,1,-1,1,0,-1,0,0,0,1,0,0,0,0,0,1,1,-1,0,1,1,0,1,0,0,0,0,1,0,0,1,0},
{0,0,0,-1,0,0,0,0,0,0,-1,0,0,0,0,0,0,0,0,0,1,0,0,1,1,0,-1,0,-1,0,0,0,0,-1,0,0,1,0,0,-1,0,1,1,1,1,0,1,1},
{0,0,0,0,0,0,0,0,0,0,0,-1,0,0,0,0,0,-1,0,-1,0,0,0,-1,1,-1,0,0,-1,0,0,-1,0,1,0,-1,1,0,0,-1,0,0,1,-1,0,0,1,1},
{0,0,0,1,1,0,0,0,0,0,-1,0,0,0,1,0,0,0,1,0,1,1,0,0,0,0,-1,0,0,0,0,0,-1,-1,0,0,-1,0,-1,0,0,1,0,1,1,0,-1,0},
{0,1,-1,0,0,0,0,0,-1,-1,0,0,1,0,0,1,0,0,0,0,0,0,-1,0,0,0,0,0,0,0,1,1,1,0,-1,1,0,1,1,0,-1,0,0,0,0,1,0,0},
{-1,0,0,0,0,-1,1,-1,0,0,0,0,0,-1,0,0,1,0,0,0,0,0,0,0,0,0,0,1,0,1,0,0,0,0,-1,0,0,1,0,-1,-1,1,1,0,1,1,0,0},
{0,0,0,0,0,0,-1,0,0,-1,0,0,1,0,0,0,-1,0,0,0,0,0,1,0,0,0,0,1,0,-1,1,1,0,0,-1,1,0,-1,0,1,-1,0,-1,0,0,-1,0,0},
{1,-1,-1,0,0,-1,0,1,-1,0,0,0,0,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,1,0,0,1,1,0,1,-1,0,0,-1,1,0,0}};
#define R48_US 2
#define R48_VS 4
#define R48_WS 1
#ifndef RANK48_GROUP
#define RANK48_GROUP 0
#endif
#if RANK48_GROUP
#include "rank48_group_generated.h"
#endif
static void r48_form(float *x,const float *a,int n,int h,const short *u,int scale){
 const float *ptr[16];float v[16];int t=0;
 for(int p=0;p<16;p++)if(u[p]){
  ptr[t]=a+(size_t)(p/4)*h*n+(p%4)*h;v[t]=(float)u[p]/scale;t++;
 }
 for(int i=0;i<h;i++)for(int j=0;j<h;j+=8){
  __m256 sum=_mm256_setzero_ps();
  for(int p=0;p<t;p++)sum=_mm256_fmadd_ps(_mm256_set1_ps(v[p]),_mm256_loadu_ps(ptr[p]+(size_t)i*n+j),sum);
  _mm256_storeu_ps(x+(size_t)i*h+j,sum);
 }
}
static int r48_gemm(const float *a,const float *b,float *c,int n){
 if(n<256||n>8192||n%32||DEPTH<2)return 0;
 int h=n/4;size_t q=(size_t)h*h;int stream=RANK48==2;
 int group=RANK48_GROUP?RANK48_GROUP:1;
 float *mem=malloc(((2*group+(stream?1:48))*q+4*q/3+32)*sizeof(float));
 if(!mem)return 0;
 float *x=mem,*y=x+(size_t)group*q,*p=y+(size_t)group*q,*work=p+(stream?1:48)*q;
 if(stream)memset(c,0,(size_t)n*n*sizeof(float));
 for(int k=0;k<48;k++){
  #if RANK48_GROUP
  if(k%group==0){group_u(x,a,n,h,k);group_v(y,b,n,h,k);}
  #else
  r48_form(x,a,n,h,r48_u[k],R48_US);r48_form(y,b,n,h,r48_v[k],R48_VS);
  #endif
  float *z=p+(stream?0:(size_t)k*q);
  rec(x+(size_t)(k%group)*q,y+(size_t)(k%group)*q,z,h,h,h,h,DEPTH-2,work,NULL,1u,0u);
  if(stream)for(int j=0;j<16;j++)if(r48_w[j][k]){
   float *d=c+(size_t)(j/4)*h*n+(j%4)*h;__m256 m=_mm256_set1_ps((float)r48_w[j][k]/R48_WS);
   for(int i=0;i<h;i++)for(int t=0;t<h;t+=8){
    float *e=d+(size_t)i*n+t;
    _mm256_storeu_ps(e,_mm256_fmadd_ps(m,_mm256_loadu_ps(z+(size_t)i*h+t),_mm256_loadu_ps(e)));
   }
  }
 }
 if(!stream)for(int j=0;j<16;j++){
  float *d=c+(size_t)(j/4)*h*n+(j%4)*h;int ids[48],nt=0;float v[48];
  for(int k=0;k<48;k++)if(r48_w[j][k]){ids[nt]=k;v[nt++]=(float)r48_w[j][k]/R48_WS;}
  for(int i=0;i<h;i++)for(int t=0;t<h;t+=8){
   size_t off=(size_t)i*h+t;__m256 z=_mm256_setzero_ps();
   for(int k=0;k<nt;k++)z=_mm256_fmadd_ps(_mm256_set1_ps(v[k]),_mm256_loadu_ps(p+(size_t)ids[k]*q+off),z);
   _mm256_storeu_ps(d+(size_t)i*n+t,z);
  }
 }
 free(mem);return 1;
}
#endif

#ifndef MATCH_ASM
#define MATCH_ASM 0
#endif
#if MATCH_ASM
#include "match_asm_generated.h"
#endif
#ifndef TURN8
#define TURN8 0
#endif
#if TURN8
#include "turn8_generated.h"
#endif
#ifndef PAIR_TAIL
#define PAIR_TAIL 0
#endif
/* For N=8q+1..4, combine final four columns of two rows in one
   vector. Last four columns may overlap the preceding full vector;
   each lane follows identical zero-init and increasing-K FMA order. */
static int pair_tail(const float*a,const float*b,float*c,int m,int n,int k){
 if(k<=0||n<9||n>36||n%8<1||n%8>4)return 0;
 int q=n/8,i=0;
 for(;i+2<=m;i+=2){
  __m256 x[4],y[4],tail=_mm256_setzero_ps();
  for(int j=0;j<q;j++)x[j]=y[j]=_mm256_setzero_ps();
  for(int z=0;z<k;z++){
   __m256 aa=_mm256_broadcast_ss(a+(size_t)i*k+z),ab=_mm256_broadcast_ss(a+(size_t)(i+1)*k+z);
   const float*bb=b+(size_t)z*n;
   for(int j=0;j<q;j++){
    __m256 v=_mm256_loadu_ps(bb+8*j);
    x[j]=_mm256_fmadd_ps(aa,v,x[j]);y[j]=_mm256_fmadd_ps(ab,v,y[j]);
   }
   __m128 v=_mm_loadu_ps(bb+n-4);
   __m256 vv=_mm256_insertf128_ps(_mm256_castps128_ps256(v),v,1);
   __m256 av=_mm256_blend_ps(aa,ab,0xf0);
   tail=_mm256_fmadd_ps(av,vv,tail);
  }
  for(int j=0;j<q;j++){_mm256_storeu_ps(c+(size_t)i*n+8*j,x[j]);_mm256_storeu_ps(c+(size_t)(i+1)*n+8*j,y[j]);}
  _mm_storeu_ps(c+(size_t)i*n+n-4,_mm256_castps256_ps128(tail));
  _mm_storeu_ps(c+(size_t)(i+1)*n+n-4,_mm256_extractf128_ps(tail,1));
 }
 if(i<m)for(int j=0;j<n;j++){float z=0;for(int t=0;t<k;t++)z+=a[(size_t)i*k+t]*b[(size_t)t*n+j];c[(size_t)i*n+j]=z;}
 return 1;
}


#ifndef STABLE_TREE
#define STABLE_TREE 0
#endif
#if STABLE_TREE
/* Signed-coordinate orbit representative, exact rank 7, E=12.
   Mixed root depth profile 4,4,4,3,3,3,4. E is an absolute-form
   amplification bound, not a floating-point forward-error certificate. */
static inline void stable_update(float*d,const float*s,int h,int ds,int ss,int mode){
 for(int i=0;i<h;i++)for(int j=0;j<h;j++){
  float v=s[(size_t)i*ss+j];float *z=d+(size_t)i*ds+j;
  if(mode==1)*z+=v;else if(mode==-1)*z-=v;else if(mode==2)*z=v;else *z=-v;
 }
}
/* Hybrid: upper stable signed rank-seven layers, two lower Winograd
   layers. Orientation bits 2=row flip, 1=column flip. */
static void hybrid_win(const float*a,const float*b,float*c,int n,int as,int bs,int cs,int d,unsigned flip,float*w){
 if(!d){base(a,b,c,n,n,n,as,bs,cs);return;}
 int h=n/2;size_t q=(size_t)h*h;int r=(flip>>1)&1,t=flip&1;
 const float *a11=a+(size_t)r*h*as,*a12=a11+h,*a21=a+(size_t)(1-r)*h*as,*a22=a21+h;
 const float *b11=b+t*h,*b12=b+(1-t)*h,*b21=b11+(size_t)h*bs,*b22=b12+(size_t)h*bs;
 float *c11=c+(size_t)r*h*cs+t*h,*c12=c+(size_t)r*h*cs+(1-t)*h,*c21=c+(size_t)(1-r)*h*cs+t*h,*c22=c+(size_t)(1-r)*h*cs+(1-t)*h;
 float *x=w,*y=x+q,*z=y+q,*p=z+q,*next=p+q;
 #define HW(P,A,B,C,AS,BS,CS) hybrid_win(A,B,C,h,AS,BS,CS,d-1,(1667u>>(2*((P)-1)))&3u,next)
 HW(1,a11,b11,c11,as,bs,cs);
 lin(x,a21,a22,h,as,as,1);lin(y,b12,b11,h,bs,bs,-1);
 HW(5,x,y,c22,h,h,cs);
 lin(x,x,a11,h,h,as,-1);lin(y,b22,y,h,bs,h,-1);
 HW(6,x,y,c12,h,h,cs);
 lin(x,a12,x,h,as,h,-1);HW(3,x,b22,p,h,bs,h);
 lin(x,a11,a21,h,as,as,-1);lin(z,b22,b12,h,bs,bs,-1);
 HW(7,x,z,c21,h,h,cs);
 for(int i=0;i<h;i++)for(int j=0;j<h;j++){
  size_t f=(size_t)i*cs+j,e=(size_t)i*h+j;
  float u2=c11[f]+c12[f],u3=u2+c21[f],u4=u2+c22[f];
  c12[f]=u4+p[e];c21[f]=u3;c22[f]=u3+c22[f];
 }
 lin(y,y,b21,h,h,bs,-1);HW(4,a22,y,p,as,h,h);put(c21,p,h,cs,-1);
 HW(2,a12,b21,p,as,bs,h);put(c11,p,h,cs,1);
 #undef HW
}
static inline unsigned hybrid_flip(int depth,int product){
 unsigned mask=depth==3?1199u:680u;
 return (mask>>(2*product))&3u;
}
static void stable_rec(const float*a,const float*b,float*c,int n,int as,int bs,int cs,int depth,int root,int flip,float*work){
 if(STABLE_TREE>=10&&depth<=2){hybrid_win(a,b,c,n,as,bs,cs,depth,(unsigned)flip,work);return;}
 if(!depth||n<2||(n&1)){base(a,b,c,n,n,n,as,bs,cs);return;}
 int h=n/2;size_t q=(size_t)h*h;
 float *x=work,*y=x+q,*p=y+q,*next=p+q;
 const float *aa[4]={a,a+h,a+(size_t)h*as,a+(size_t)h*as+h};
 const float *bb[4]={b,b+h,b+(size_t)h*bs,b+(size_t)h*bs+h};
 float *cc[4]={c,c+h,c+(size_t)h*cs,c+(size_t)h*cs+h};
 if(STABLE_TREE>=10&&(flip&1)){const float *tb;float *tc;
  tb=bb[0];bb[0]=bb[1];bb[1]=tb;tb=bb[2];bb[2]=bb[3];bb[3]=tb;
  tc=cc[0];cc[0]=cc[1];cc[1]=tc;tc=cc[2];cc[2]=cc[3];cc[3]=tc;
 }
 if(STABLE_TREE>=10?(flip&2):flip){const float *ta;float *tc;
  ta=aa[0];aa[0]=aa[2];aa[2]=ta;ta=aa[1];aa[1]=aa[3];aa[3]=ta;
  tc=cc[0];cc[0]=cc[2];cc[2]=tc;tc=cc[1];cc[1]=cc[3];cc[3]=tc;
 }
 if(STABLE_TREE>=7){
 {
 for(int i=0;i<h;i++)for(int j=0;j<h;j++)x[(size_t)i*h+j]=aa[1][(size_t)i*as+j]-aa[3][(size_t)i*as+j];
 const float *ap=x;int as0=h;
 for(int i=0;i<h;i++)for(int j=0;j<h;j++)y[(size_t)i*h+j]=bb[2][(size_t)i*bs+j]-bb[3][(size_t)i*bs+j];
 const float *bp=y;int bs0=h;
 stable_rec(ap,bp,cc[2],h,as0,bs0,cs,depth-1,0,STABLE_TREE>=10?hybrid_flip(depth,3):(30u>>3)&1u,next);
 }
 {
 for(int i=0;i<h;i++)for(int j=0;j<h;j++)x[(size_t)i*h+j]=aa[0][(size_t)i*as+j]-aa[2][(size_t)i*as+j];
 const float *ap=x;int as0=h;
 for(int i=0;i<h;i++)for(int j=0;j<h;j++)y[(size_t)i*h+j]=bb[0][(size_t)i*bs+j]-bb[1][(size_t)i*bs+j];
 const float *bp=y;int bs0=h;
 stable_rec(ap,bp,cc[1],h,as0,bs0,cs,depth-1,0,STABLE_TREE>=10?hybrid_flip(depth,4):(30u>>4)&1u,next);
 }
 {
 const float *ap=aa[1];int as0=as;
 for(int i=0;i<h;i++)for(int j=0;j<h;j++)y[(size_t)i*h+j]=bb[0][(size_t)i*bs+j]-bb[2][(size_t)i*bs+j];
 const float *bp=y;int bs0=h;
 stable_rec(ap,bp,cc[0],h,as0,bs0,cs,depth-1,0,STABLE_TREE>=10?hybrid_flip(depth,1):(30u>>1)&1u,next);
 for(int i=0;i<h;i++)for(int j=0;j<h;j++){
  float z=cc[0][(size_t)i*cs+j];
  cc[2][(size_t)i*cs+j]+=z;
 }
 }
 {
 const float *ap=aa[2];int as0=as;
 for(int i=0;i<h;i++)for(int j=0;j<h;j++)y[(size_t)i*h+j]=bb[1][(size_t)i*bs+j]-bb[3][(size_t)i*bs+j];
 const float *bp=y;int bs0=h;
 stable_rec(ap,bp,cc[3],h,as0,bs0,cs,depth-1,0,STABLE_TREE>=10?hybrid_flip(depth,2):(30u>>2)&1u,next);
 for(int i=0;i<h;i++)for(int j=0;j<h;j++){
  float z=cc[3][(size_t)i*cs+j];
  cc[1][(size_t)i*cs+j]-=z;
 }
 }
 {
 for(int i=0;i<h;i++)for(int j=0;j<h;j++)x[(size_t)i*h+j]=aa[1][(size_t)i*as+j]+aa[2][(size_t)i*as+j];
 const float *ap=x;int as0=h;
 for(int i=0;i<h;i++)for(int j=0;j<h;j++)y[(size_t)i*h+j]=bb[0][(size_t)i*bs+j]-bb[3][(size_t)i*bs+j];
 const float *bp=y;int bs0=h;
 stable_rec(ap,bp,p,h,as0,bs0,h,depth-1,0,STABLE_TREE>=10?hybrid_flip(depth,5):(30u>>5)&1u,next);
 for(int i=0;i<h;i++)for(int j=0;j<h;j++){
  float z=p[(size_t)i*h+j];
  cc[1][(size_t)i*cs+j]+=z;
  cc[2][(size_t)i*cs+j]-=z;
 }
 }
 {
 for(int i=0;i<h;i++)for(int j=0;j<h;j++)x[(size_t)i*h+j]=aa[0][(size_t)i*as+j]+aa[1][(size_t)i*as+j];
 const float *ap=x;int as0=h;
 const float *bp=bb[0];int bs0=bs;
 stable_rec(ap,bp,p,h,as0,bs0,h,depth-1,0,STABLE_TREE>=10?hybrid_flip(depth,0):(30u>>0)&1u,next);
 for(int i=0;i<h;i++)for(int j=0;j<h;j++){
  float z=p[(size_t)i*h+j];
  cc[0][(size_t)i*cs+j]=z-cc[0][(size_t)i*cs+j];
  cc[1][(size_t)i*cs+j]=z-cc[1][(size_t)i*cs+j];
 }
 }
 {
 for(int i=0;i<h;i++)for(int j=0;j<h;j++)x[(size_t)i*h+j]=aa[2][(size_t)i*as+j]+aa[3][(size_t)i*as+j];
 const float *ap=x;int as0=h;
 const float *bp=bb[3];int bs0=bs;
 stable_rec(ap,bp,p,h,as0,bs0,h,depth-1,0,STABLE_TREE>=10?hybrid_flip(depth,6):(30u>>6)&1u,next);
 for(int i=0;i<h;i++)for(int j=0;j<h;j++){
  float z=p[(size_t)i*h+j];
  cc[2][(size_t)i*cs+j]=z-cc[2][(size_t)i*cs+j];
  cc[3][(size_t)i*cs+j]+=z;
 }
 }
 return;
 }
 {
 for(int i=0;i<h;i++)for(int j=0;j<h;j++)x[(size_t)i*h+j]=aa[0][(size_t)i*as+j]-aa[2][(size_t)i*as+j];
 const float *ap=x;int as0=h;
 for(int i=0;i<h;i++)for(int j=0;j<h;j++)y[(size_t)i*h+j]=bb[0][(size_t)i*bs+j]-bb[1][(size_t)i*bs+j];
 const float *bp=y;int bs0=h;
 stable_rec(ap,bp,cc[1],h,as0,bs0,cs,depth-1-((STABLE_TREE==2&&root&&!(71u&(1u<<4)))?1:0),0,(STABLE_TREE>=4 && ((30u>>4)&1u)),next);
 stable_update(cc[1],cc[1],h,cs,cs,-2);
 }
 {
 for(int i=0;i<h;i++)for(int j=0;j<h;j++)x[(size_t)i*h+j]=aa[1][(size_t)i*as+j]-aa[3][(size_t)i*as+j];
 const float *ap=x;int as0=h;
 for(int i=0;i<h;i++)for(int j=0;j<h;j++)y[(size_t)i*h+j]=bb[2][(size_t)i*bs+j]-bb[3][(size_t)i*bs+j];
 const float *bp=y;int bs0=h;
 stable_rec(ap,bp,cc[2],h,as0,bs0,cs,depth-1-((STABLE_TREE==2&&root&&!(71u&(1u<<3)))?1:0),0,(STABLE_TREE>=4 && ((30u>>3)&1u)),next);
 stable_update(cc[2],cc[2],h,cs,cs,-2);
 }
 {
 const float *ap=aa[1];int as0=as;
 for(int i=0;i<h;i++)for(int j=0;j<h;j++)y[(size_t)i*h+j]=bb[0][(size_t)i*bs+j]-bb[2][(size_t)i*bs+j];
 const float *bp=y;int bs0=h;
 stable_rec(ap,bp,cc[0],h,as0,bs0,cs,depth-1-((STABLE_TREE==2&&root&&!(71u&(1u<<1)))?1:0),0,(STABLE_TREE>=4 && ((30u>>1)&1u)),next);
 stable_update(cc[2],cc[0],h,cs,cs,-1);
 stable_update(cc[0],cc[0],h,cs,cs,-2);
 }
 {
 const float *ap=aa[2];int as0=as;
 for(int i=0;i<h;i++)for(int j=0;j<h;j++)y[(size_t)i*h+j]=bb[1][(size_t)i*bs+j]-bb[3][(size_t)i*bs+j];
 const float *bp=y;int bs0=h;
 stable_rec(ap,bp,cc[3],h,as0,bs0,cs,depth-1-((STABLE_TREE==2&&root&&!(71u&(1u<<2)))?1:0),0,(STABLE_TREE>=4 && ((30u>>2)&1u)),next);
 stable_update(cc[1],cc[3],h,cs,cs,1);
 }
 {
 for(int i=0;i<h;i++)for(int j=0;j<h;j++)x[(size_t)i*h+j]=aa[0][(size_t)i*as+j]+aa[1][(size_t)i*as+j];
 const float *ap=x;int as0=h;
 const float *bp=bb[0];int bs0=bs;
 stable_rec(ap,bp,p,h,as0,bs0,h,depth-1-((STABLE_TREE==2&&root&&!(71u&(1u<<0)))?1:0),0,(STABLE_TREE>=4 && ((30u>>0)&1u)),next);
 stable_update(cc[0],p,h,cs,h,1);
 stable_update(cc[1],p,h,cs,h,1);
 }
 {
 for(int i=0;i<h;i++)for(int j=0;j<h;j++)x[(size_t)i*h+j]=aa[1][(size_t)i*as+j]+aa[2][(size_t)i*as+j];
 const float *ap=x;int as0=h;
 for(int i=0;i<h;i++)for(int j=0;j<h;j++)y[(size_t)i*h+j]=bb[0][(size_t)i*bs+j]-bb[3][(size_t)i*bs+j];
 const float *bp=y;int bs0=h;
 stable_rec(ap,bp,p,h,as0,bs0,h,depth-1-((STABLE_TREE==2&&root&&!(71u&(1u<<5)))?1:0),0,(STABLE_TREE>=4 && ((30u>>5)&1u)),next);
 stable_update(cc[1],p,h,cs,h,-1);
 stable_update(cc[2],p,h,cs,h,1);
 }
 {
 for(int i=0;i<h;i++)for(int j=0;j<h;j++)x[(size_t)i*h+j]=aa[2][(size_t)i*as+j]+aa[3][(size_t)i*as+j];
 const float *ap=x;int as0=h;
 const float *bp=bb[3];int bs0=bs;
 stable_rec(ap,bp,p,h,as0,bs0,h,depth-1-((STABLE_TREE==2&&root&&!(71u&(1u<<6)))?1:0),0,(STABLE_TREE>=4 && ((30u>>6)&1u)),next);
 stable_update(cc[2],p,h,cs,h,1);
 stable_update(cc[3],p,h,cs,h,1);
 }
}
static int stable_gemm(const float*a,const float*b,float*c,int n){
 if(n<512||n%64)return 0;
 float *w=malloc(((size_t)n*n*(STABLE_TREE>=10?4:3)/3+32)*sizeof(float));if(!w)return 0;
 stable_rec(a,b,c,n,n,n,n,(STABLE_TREE==1||STABLE_TREE==6||STABLE_TREE==7||STABLE_TREE==11)?4:(STABLE_TREE==5||STABLE_TREE==9)?6:5,1,0,w);free(w);return 1;
}
#endif

void challenge_gemm(const float *A,const float *B,float *C,int M,int N,int K){
 if(M<=0||N<=0)return;
#if STABLE_TREE
 if(M==N&&N==K&&stable_gemm(A,B,C,N))return;
#endif
 if(PAIR_TAIL && pair_tail(A,B,C,M,N,K))return;
#if TURN8
 if(turn8(A,B,C,M,N,K))return;
#endif
#if MATCH_ASM
 if(M==8&&N==8&&K==8){match_asm(A,B,C);return;}
#endif
#if RANK48
 if(M==N&&N==K&&r48_gemm(A,B,C,N))return;
#endif
#if STITCH64
 if(M==64&&N==64&&K==64){stitch64(A,B,C);return;}
#endif
#if RETAIN8
 if(M==8&&N==8&&K==8){retain8(A,B,C);return;}
#endif
 if(RECT_PORTFOLIO && rect_portfolio(A,B,C,M,N,K))return;
 if(PHASE_RECT && phase_rect(A,B,C,M,N,K))return;
 if(DIAG_TILE && diag_rect(A,B,C,M,N,K))return;
 if(MATCH8 && M==8 && N==8 && K==8){match8(A,B,C);return;}
#if COVER_DP
 if(M==N&&N==K){switch(N){case 64:cover64(A,B,C);return;case 128:cover128(A,B,C);return;case 256:cover256(A,B,C);return;}}
#endif
 if(MIXED64 && M==64 && N==64 && K==64){mixed64(A,B,C);return;}
 if(CACHE_PAD && M==N && N==K && padgemm(A,B,C,N))return;
 if(TINY_RANK7 && M==N && N==K && tiny_rank7(A,B,C,N))return;
#if FIXED16
 if(M==16&&N==16&&K==16){fixed16(A,B,C);return;}
#endif
 if(SMALL_SCHEDULE && M==N && N==K && small_gemm(A,B,C,N))return;
 if(MORTON_LAYOUT && M==N && N==K && mo_gemm(A,B,C,N))return;
 if(ALT_BASIS && M==N && N==K && ab_gemm(A,B,C,N))return;
 if(DEPTH>0&&M==N&&N==K&&N>=LEAF&&!(N&1)){
  size_t q=(size_t)N*N,normal=q*4/3+16;
  size_t h=HYBRID_CUTOFF ? (size_t)mn(N,HYBRID_CUTOFF):0, extra=h?(h*h*4+h*h/3+32):0;
  float *w=malloc((normal+extra)*sizeof(float));
  if(w){rec(A,B,C,N,K,N,N,DEPTH,w,extra?w+normal:NULL,1u,0u);free(w);return;}
 }
 base(A,B,C,M,N,K,K,N,N);
}
