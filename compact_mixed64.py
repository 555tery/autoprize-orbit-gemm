"""Extract the tested mixed64 kernel, with a general direct SIMD fallback."""
from pathlib import Path
import sys
src=Path('challenge_gemm.c').read_text()
assert src.count('#ifndef MIXED64\n')==1
a=src.index('#ifndef MIXED64\n')
b=src.index('#ifndef COVER_DP\n',a)
block=src[a:b]
# Keep only the mixed tile definitions, not later experimental kernels.
end=block.index('#undef MX\n')+len('#undef MX\n')
end=block.index('}',end)+1
block=block[:end]
out='''/* SPDX-License-Identifier: MIT */
#include <immintrin.h>
#include <stddef.h>
#define MIXED64 4
'''+block+'''
void challenge_gemm(const float *a,const float *b,float *c,int m,int n,int k){
 if(m==64&&n==64&&k==64){mixed64(a,b,c);return;}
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
Path(sys.argv[1]).write_text(out)
print('Compact mixed64 source bytes:',len(out.encode()))
