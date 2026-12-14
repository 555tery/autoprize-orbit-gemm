from pathlib import Path
import sys
s=Path('challenge_gemm.c').read_text()
block=s[s.index('#ifndef MATCH8\n'):s.index('#ifndef DIAG_TILE\n')]
src='''/* SPDX-License-Identifier: MIT */
#include <immintrin.h>
#include <stddef.h>
#define MATCH8 4
'''+block+'''
void challenge_gemm(const float *a,const float *b,float *c,int m,int n,int k){
 if(m==8&&n==8&&k==8){match8(a,b,c);return;}
 for(int i=0;i<m;i++){
  int j=0;
  for(;j+8<=n;j+=8){
   __m256 t=_mm256_setzero_ps();
   for(int z=0;z<k;z++)t=_mm256_fmadd_ps(_mm256_broadcast_ss(a+(size_t)i*k+z),_mm256_loadu_ps(b+(size_t)z*n+j),t);
   _mm256_storeu_ps(c+(size_t)i*n+j,t);
  }
  for(;j<n;j++){float t=0;for(int z=0;z<k;z++)t+=a[(size_t)i*k+z]*b[(size_t)z*n+j];c[(size_t)i*n+j]=t;}
 }
}
'''
Path(sys.argv[1]).write_text(src)
print('Compact MATCH8 source bytes:',len(src.encode()))
