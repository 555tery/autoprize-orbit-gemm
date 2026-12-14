"""Produce a standalone, target-specific fixed16 candidate.
Only the chosen generated branch is included; other shapes get a valid
single-thread scalar fallback. No assumptions about pointer alignment."""
from pathlib import Path
import sys,subprocess
v=int(sys.argv[1])
subprocess.run(['python3','generate_fixed16.py'],check=True)
src=Path('fixed16_generated.h').read_text()
marker=f'#if FIXED16 == {v}\n'
assert src.count(marker)==1
body=src.split(marker,1)[1].split('#endif',1)[0]
source='''/* SPDX-License-Identifier: MIT */
#include <immintrin.h>
#include <stddef.h>
'''+body+'''
void challenge_gemm(const float *a,const float *b,float *c,int m,int n,int k){
 if(m==16&&n==16&&k==16){fixed16(a,b,c);return;}
 for(int i=0;i<m;i++)for(int j=0;j<n;j++){
  float x=0;for(int z=0;z<k;z++)x+=a[(size_t)i*k+z]*b[(size_t)z*n+j];
  c[(size_t)i*n+j]=x;
 }
}
'''
Path(sys.argv[2]).write_text(source)
