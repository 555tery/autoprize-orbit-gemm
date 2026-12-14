"""Independent fused B-packing for three exact Winograd bases."""
from pathlib import Path
U=[[1,0,0,0],[0,1,0,0],[1,1,-1,-1],[0,0,0,1],[0,0,1,1],[-1,0,1,1],[1,0,-1,0]]
V=[[1,0,0,0],[0,0,1,0],[0,0,0,1],[1,-1,-1,1],[-1,1,0,0],[1,-1,0,1],[0,-1,0,1]]
W=[[1,1,0,0,0,0,0],[1,0,1,0,1,1,0],[1,0,0,-1,0,1,1],[1,0,0,0,1,1,1]]
FORMS=[[[[1,0,0,0],[0,1,0,0],[1,1,-1,-1],[0,0,0,1],[0,0,1,1],[-1,0,1,1],[1,0,-1,0]],[[1,0,0,0],[0,0,1,0],[0,0,0,1],[1,-1,-1,1],[-1,1,0,0],[1,-1,0,1],[0,-1,0,1]]],[[[1,0,0,0],[-1,1,0,0],[0,1,0,-1],[0,0,-1,1],[0,0,0,1],[-1,0,0,1],[1,0,-1,0]],[[1,0,1,0],[0,0,1,0],[0,0,0,1],[1,-1,0,0],[-1,1,-1,1],[1,-1,1,0],[0,-1,0,0]]],[[[1,-1,0,0],[0,1,0,0],[1,0,-1,0],[0,0,0,1],[0,0,1,0],[-1,1,1,0],[1,-1,-1,1]],[[1,0,0,0],[1,0,1,0],[0,1,0,1],[0,0,-1,1],[-1,1,0,0],[1,0,0,1],[0,0,0,1]]]]
def verify():
    for z,(u,v) in enumerate(FORMS):
        for i in range(4):
            for j in range(4):
                for k in range(4):
                    assert sum(u[p][i]*v[p][j]*W[k][p] for p in range(7))==int(i//2==k//2 and j%2==k%2 and i%2==j//2)
        print('PASS basis',z,'64 exact tensor coefficients','A/B supports',sum(x!=0 for row in u for x in row),sum(x!=0 for row in v for x in row))
def expr(row,terms,vec=False):
    v=None
    for c,t in zip(row,terms):
        if not c:continue
        assert abs(c)==1
        if v is None:
            v=t if c==1 else f'_mm256_sub_ps(_mm256_setzero_ps(),{t})' if vec else '-'+t
        elif vec:v=f'_mm256_{"add" if c==1 else "sub"}_ps({v},{t})'
        else:v=f'({v}{"+" if c==1 else "-"}{t})'
    return v
def emit():
    verify()
    out=['/* SPDX-License-Identifier: MIT */']
    for z,(u,v) in enumerate(FORMS,1):
        out.append(f'#if ASYM_FUSE == {z}')
        for p in range(7):
            out.append(f'static inline void af{p+1}(const float **a,const float **b,float *c,int h,int as,int bs,int cs,float *ap,float *bp){{')
            direct=[i for i,x in enumerate(u[p]) if x]
            if len(direct)==1 and u[p][direct[0]]==1:
                out.append(f'const float *aa=a[{direct[0]}];int sa=as;')
            else:
                ex=expr(u[p],[f'a[{i}][(size_t)r*as+k]' for i in range(4)])
                out.append(f'for(int r=0;r<h;r++)for(int k=0;k<h;k++)ap[(size_t)r*h+k]={ex};')
                out.append('const float *aa=ap;int sa=h;')
            out.append('for(int j=0;j<h;j+=16){for(int k=0;k<h;k++)for(int t=0;t<16;t+=8){')
            ex=expr(v[p],[f'_mm256_loadu_ps(b[{i}]+(size_t)k*bs+j+t)' for i in range(4)],True)
            out.append(f'_mm256_store_ps(bp+16*k+t,{ex});')
            out.append('}int r=0;for(;r+6<=h;r+=6)op6(aa+(size_t)r*sa,bp,c+(size_t)r*cs+j,sa,16,cs,h,0);for(;r<h;r+=2)op2(aa+(size_t)r*sa,bp,c+(size_t)r*cs+j,sa,16,cs,h,0);}}')
        out.append('#endif')
    out.append('''static void asym_node(const float *a11,const float *a12,const float *a21,const float *a22,const float *b11,const float *b12,const float *b21,const float *b22,float *c11,float *c12,float *c21,float *c22,int h,int as,int bs,int cs,float *p){
 const float *a[4]={a11,a12,a21,a22},*b[4]={b11,b12,b21,b22};
 _Alignas(64) float ap[128*128],bp[128*16];
 #define AF(P,C,S) af##P(a,b,C,h,as,bs,S,ap,bp)
 AF(1,c11,cs);AF(5,c22,cs);AF(6,c12,cs);AF(3,p,h);AF(7,c21,cs);
 for(int i=0;i<h;i++)for(int j=0;j<h;j++){
  size_t d=(size_t)i*cs+j,e=(size_t)i*h+j;
  float u2=c11[d]+c12[d],u3=u2+c21[d],u4=u2+c22[d];
  c12[d]=u4+p[e];c21[d]=u3;c22[d]=u3+c22[d];
 }
 AF(4,p,h);put(c21,p,h,cs,-1);AF(2,p,h);put(c11,p,h,cs,1);
 #undef AF
}''')
    Path('asym_fuse_generated.h').write_text('\n'.join(out)+'\n')
if __name__=='__main__':emit()
