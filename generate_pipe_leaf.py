"""Exact 2-row software-pipelined AVX2 packed-B leaves (MIT)."""
from pathlib import Path
def schedule(v,mode):
    assert v in (2,4)
    out=[]
    def e(op,*args):out.append(op+' '+', '.join(args))
    def y(i):
        assert 0<=i<16
        return f'%%ymm{i}'
    a0=2*v;b0=a0+2;nxt=b0+v
    def A(k,d):
        for i in range(2):e('vbroadcastss',f'{4*k}(%[a{i}])',y(d+i))
    def B(k,j):e('vmovaps',f'{32*(k*v+j)}(%[b])',y(b0+j))
    def F(j,d):
        for i in range(2):e('vfmadd231ps',y(d+i),y(b0+j),y(i*v+j))
    for i in range(2*v):e('vxorps',y(i),y(i),y(i))
    out.append('1:')
    A(0,a0)
    for j in range(v):B(0,j)
    if mode==1:
        for j in range(v):F(j,a0)
        A(1,a0)
        for j in range(v):B(1,j)
        for j in range(v):F(j,a0)
    else:
        for j in range(v):
            F(j,a0)
            B(1,j)
            if j==0:A(1,nxt)
        for j in range(v):F(j,nxt)
    out+=['addq $8, %[a0]','addq $8, %[a1]',f'addq ${64*v}, %[b]','decl %k[count]','jnz 1b']
    for i in range(2):
        for j in range(v):e('vmovups',y(i*v+j),f'{32*j}(%[c{i}])')
    return out
def emit():
    out=['/* Independently generated exact software pipeline. */']
    for mode in (1,2):
        out.append(f'#if PIPE_LEAF == {mode}')
        for v in (2,4):
            out.append(f'static inline __attribute__((always_inline)) void pl{v}(const float *a,const float *b,float *c,int as,int cs,int n){{const float *a0=a,*a1=a+as;float *c0=c,*c1=c+cs;int count=n/2;')
            out.append('__asm__ volatile(')
            out.extend('    "'+line+'\\n\\t"' for line in schedule(v,mode))
            out.append(' : [a0] "+&r"(a0), [a1] "+&r"(a1), [b] "+&r"(b), [count] "+&r"(count) : [c0] "r"(c0), [c1] "r"(c1) : "cc", "memory", '+', '.join(f'"ymm{k}"' for k in range(16))+');}')
        out.append('#endif')
    out.extend(['static int pipe_leaf(const float *a,const float *b,float *c,int n,int as,int bs,int cs){','if(n<32||n>256||n%16)return 0;','_Alignas(64) float bp[256*32];','int j=0;','for(;j+32<=n;j+=32){','for(int k=0;k<n;k++)memcpy(bp+32*k,b+(size_t)k*bs+j,32*sizeof(float));','for(int i=0;i<n;i+=2)pl4(a+(size_t)i*as,bp,c+(size_t)i*cs+j,as,cs,n);','}','if(j<n){','for(int k=0;k<n;k++)memcpy(bp+16*k,b+(size_t)k*bs+j,16*sizeof(float));','for(int i=0;i<n;i+=2)pl2(a+(size_t)i*as,bp,c+(size_t)i*cs+j,as,cs,n);','}return 1;}'])
    Path('pipe_leaf_generated.h').write_text('\n'.join(out)+'\n')
if __name__=='__main__':emit()
