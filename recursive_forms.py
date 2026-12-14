# Iteration 045: conjugate B linear forms by the packing permutation.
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
body,n=re.subn(r'rec\((x|a22),([yz]),(c22|c12|c21|p),h,(h|as),h,',r'rec(\1,\2,\3,h,\4,-h,',body)
assert n==4
helpers=r"""
static inline void form16(float *dst,const float *a,const float *b,int h,int bs,int mode){
 for(int j=0;j<h;j+=16)for(int i=0;i<h;i++)for(int t=0;t<16;t++){
  size_t d=(size_t)j*h+16*i+t,s=(size_t)i*bs+j+t;
  size_t k=bs<0?(size_t)j*(-bs)+16*i+t:s;
  float u=a[k],v=b[mode?d:k];
  dst[d]=mode==2?v-u:u-v;
 }
}
static void packed16(const float *a,const float *bp,float *c,int h,int as,int cs,int pitch){
 for(int j=0;j<h;j+=16){
  const float *b=bp+(size_t)j*pitch;
  int i=0;
  for(;i+6<=h;i+=6)op6(a+(size_t)i*as,b,c+(size_t)i*cs+j,as,16,cs,h,0);
  for(;i<h;i+=2)op2(a+(size_t)i*as,b,c+(size_t)i*cs+j,as,16,cs,h,0);
 }
}
"""
guard=' if(ONE_PACK==2 && h>=32 && h<=256 && h%16==0 && (h==64 || h==128 || h==256) && LEAF==128 && !BRANCH_WEIGHT){\n'
src=src[:start]+guard+body+'\n return;\n }\n'+src[start:]
src=src.replace('static void rec(',helpers+'\nstatic void rec(',1)
anchor=' if((BRANCH_WEIGHT && depth==1'
assert src.count(anchor)==1
src=src.replace(anchor,' if(bs<0 && (!depth||n<LEAF)){packed16(a,b,c,n,as,cs,-bs);return;}\n'+anchor)
pos=src.index(' const float *b11=',src.index('static void rec('))
stop=src.index(' float *c11=',pos)
src=src[:pos]+''' size_t dr=bs<0?16:bs,dc=bs<0?-bs:1;
 const float *b11=b+k*h*dr+t*h*dc,*b12=b+k*h*dr+(1-t)*h*dc;
 const float *b21=b+(1-k)*h*dr+t*h*dc,*b22=b+(1-k)*h*dr+(1-t)*h*dc;
'''+src[stop:]
Path('recursive_candidate.c').write_text(src)
for h in range(32,257,16):
    assert sorted((j//16)*h*16+i*16+j%16 for i in range(h) for j in range(h))==list(range(h*h))
print('PASS panel bijections')
