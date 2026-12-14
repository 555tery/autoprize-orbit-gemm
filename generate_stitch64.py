"""Explicit SIMD schedules for stitched 13x16 pairs; MIT."""
from pathlib import Path
def coords(kind):
    if kind=='left':return [(r,j) for r in range(6) for j in range(2)]+[(6,0)]
    if kind=='right':return [(0,1)]+[(r,j) for r in range(1,7) for j in range(2)]
    return [(r,j) for r in range(int(kind)) for j in range(2)]
def kernel(kind):
    p=coords(kind);ac=len(p)
    assert ac<=14
    body=[f'vxorps %%ymm{i}, %%ymm{i}, %%ymm{i}' for i in range(ac)]+['1:']
    if ac<=13:
        for j in range(2):body.append(f'vmovups {32*j}(%[b]), %%ymm{ac+j}')
        for r in sorted(set(r for r,j in p)):
            body.append(f'vbroadcastss {256*r}(%[a]), %%ymm{ac+2}')
            for t,(x,j) in enumerate(p):
                if x==r:body.append(f'vfmadd231ps %%ymm{ac+2}, %%ymm{ac+j}, %%ymm{t}')
    else:
        for j in range(2):
            body.append(f'vmovups {32*j}(%[b]), %%ymm14')
            for t,(r,y) in enumerate(p):
                if y==j:
                    body.append(f'vbroadcastss {256*r}(%[a]), %%ymm15')
                    body.append(f'vfmadd231ps %%ymm15, %%ymm14, %%ymm{t}')
    body+=['addq $4, %[a]','addq $256, %[b]','decl %k[count]','jnz 1b']
    body += [f'vmovups %%ymm{t}, {256*r+32*j}(%[c])' for t,(r,j) in enumerate(p)]
    return body
def plan(mode):
    if mode==1:return [(i,'6') for i in range(0,60,6)]+[(60,'4')]
    if mode==2:return [(13*p+q,k) for p in range(4) for q,k in ((0,'left'),(6,'right'))]+[(52,'6'),(58,'6')]
    if mode==3:return [(i,'7') for i in range(0,63,7)]+[(63,'1')]
    # Same cover as mode 2 with ordinary fringe at the start.
    return [(0,'6'),(6,'6')]+[(12+13*p+q,k) for p in range(4) for q,k in ((0,'left'),(6,'right'))]
def emit():
    out=['/* SPDX-License-Identifier: MIT */']
    for k in ('left','right','1','4','6','7'):
        out.append(f'static inline __attribute__((always_inline)) void stitch_{k}(const float *a,const float *b,float *c){{int count=64;')
        out.append('__asm__ volatile(')
        out.extend('    "'+line+'\\n\\t"' for line in kernel(k))
        out.append(' : [a] "+&r"(a), [b] "+&r"(b), [count] "+&r"(count) : [c] "r"(c) : "cc", "memory", '+', '.join(f'"ymm{k}"' for k in range(16))+');}')
    for mode in range(1,5):
        out.extend([f'#if STITCH64 == {mode}','static void stitch64(const float *a,const float *b,float *c){','for(int j=0;j<64;j+=16){'])
        for i,k in plan(mode):out.append(f'stitch_{k}(a+{64*i},b+j,c+{64*i}+j);')
        out.extend(['}}','#endif'])
    Path('stitch64_generated.h').write_text('\n'.join(out)+'\n')
if __name__=='__main__':emit()
