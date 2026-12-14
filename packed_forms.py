# Iteration 044: conjugate B linear forms by the packing permutation.
# Build a standalone candidate from the checked-out control, without
# changing the submission defaults. Reproduce with python3 packed_forms.py.
from pathlib import Path
src=Path('challenge_gemm.c').read_text()
start=src.index(' rec(a11,b11,c11,h,as,bs,cs,depth-1,next,hy,weight*1u,1u);',src.index('static void rec('))
end=src.index('\n}',start)
body=src[start:end]
edits=[
('lin(y,b12,b11,h,bs,bs,-1);','form16(y,b12,b11,h,bs,0);'),
('lin(y,b22,y,h,bs,h,-1);','form16(y,b22,y,h,bs,1);'),
('lin(z,b22,b12,h,bs,bs,-1);','form16(z,b22,b12,h,bs,0);'),
('lin(y,y,b21,h,h,bs,-1);','form16(y,b21,y,h,bs,2);')]
for a,b in edits:
    assert body.count(a)==1
    body=body.replace(a,b)
import re
body,n=re.subn(r'rec\((x|a22),([yz]),(c22|c12|c21|p),h,(h|as),h,(cs|h),depth-1,next,hy,weight\*\du,[4567]u\);',r'packed16(\1,\2,\3,h,\4,\5);',body)
assert n==4
helpers=r"""
static inline void form16(float *dst,const float *a,const float *b,int h,int bs,int mode){
 for(int j=0;j<h;j+=16)for(int i=0;i<h;i++)for(int t=0;t<16;t++){
  size_t d=(size_t)j*h+16*i+t,s=(size_t)i*bs+j+t;
  float u=a[s],v=b[mode?d:s];
  dst[d]=mode==2?v-u:u-v;
 }
}
static void packed16(const float *a,const float *bp,float *c,int h,int as,int cs){
 for(int j=0;j<h;j+=16){
  const float *b=bp+(size_t)j*h;
  int i=0;
  for(;i+6<=h;i+=6)op6(a+(size_t)i*as,b,c+(size_t)i*cs+j,as,16,cs,h,0);
  for(;i<h;i+=2)op2(a+(size_t)i*as,b,c+(size_t)i*cs+j,as,16,cs,h,0);
 }
}
"""
guard=' if(ONE_PACK==2 && h>=32 && h<=256 && h%16==0 && (depth==1 || h<LEAF)){\n'
src=src[:start]+guard+body+'\n return;\n }\n'+src[start:]
src=src.replace('static void rec(',helpers+'\nstatic void rec(',1)
Path('packed_candidate.c').write_text(src)
for h in range(32,257,16):
    assert sorted((j//16)*h*16+i*16+j%16 for i in range(h) for j in range(h))==list(range(h*h))
print('PASS panel bijections')
